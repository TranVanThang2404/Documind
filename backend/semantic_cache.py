import os
import re
import math
import json
import hashlib
import logging
from typing import List, Dict, Any, Optional, Tuple
from langchain_google_genai import GoogleGenerativeAIEmbeddings

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.95"))
SEMANTIC_CACHE_MAX_ITEMS = int(os.getenv("SEMANTIC_CACHE_MAX_ITEMS", "20"))
RAG_CACHE_TTL_SECONDS = int(os.getenv("RAG_CACHE_TTL_SECONDS", "86400"))  # 24 giờ

_query_embeddings = None


def _get_embedder() -> Optional[GoogleGenerativeAIEmbeddings]:
    global _query_embeddings
    if _query_embeddings is not None:
        return _query_embeddings
    if not GEMINI_API_KEY:
        return None
    try:
        _query_embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=GEMINI_API_KEY,
            task_type="retrieval_query",
            output_dimensionality=1024,
        )
    except Exception as e:
        logger.warning(f"[SemanticCache] Failed to init embedder: {e}")
        return None
    return _query_embeddings


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _docs_signature(doc_ids: List[int]) -> str:
    sorted_docs = ",".join(str(d) for d in sorted(set(doc_ids)))
    return hashlib.sha256(sorted_docs.encode("utf-8")).hexdigest()[:12]


def build_exact_cache_key(user_id: int, doc_ids: List[int], query: str) -> str:
    normalized_q = re.sub(r"\s+", " ", query.strip().lower())
    sorted_docs = ",".join(str(d) for d in sorted(set(doc_ids)))
    raw_sig = f"u:{user_id}|docs:{sorted_docs}|q:{normalized_q}"
    digest = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:24]
    return f"rag_cache:u:{user_id}:{digest}"


def build_semantic_list_key(user_id: int, doc_ids: List[int]) -> str:
    """Dùng chung prefix rag_cache:u:{user_id}: để tự động bị xóa khi user xóa tài liệu."""
    return f"rag_cache:u:{user_id}:sem:{_docs_signature(doc_ids)}"


def embed_query_safe(query: str) -> Optional[List[float]]:
    embedder = _get_embedder()
    if not embedder:
        return None
    try:
        return embedder.embed_query(query.strip())
    except Exception as e:
        logger.warning(f"[SemanticCache] Embedding error: {e}")
        return None


async def lookup_semantic_cache(
    redis_pool,
    user_id: int,
    doc_ids: List[int],
    query: str,
    threshold: float = SEMANTIC_CACHE_THRESHOLD,
) -> Tuple[Optional[Dict[str, Any]], str, Optional[List[float]]]:
    """
    Tìm trong Redis theo thứ tự:
    1. Exact match (nhanh nhất, không tốn gọi embedding)
    2. Semantic match (cosine similarity >= threshold)
    Trả về: (cached_payload, hit_type, query_embedding)
    """
    exact_key = build_exact_cache_key(user_id, doc_ids, query)

    # 1. Exact Cache Check
    try:
        cached_raw = await redis_pool.get(exact_key)
        if cached_raw:
            payload = json.loads(
                cached_raw.decode("utf-8") if isinstance(cached_raw, bytes) else cached_raw
            )
            if payload.get("answer", "").strip():
                return payload, "exact", None
    except Exception as e:
        logger.warning(f"[SemanticCache] Exact lookup error: {e}")

    # 2. Semantic Cache Check
    query_vec = embed_query_safe(query)
    if not query_vec:
        return None, "miss", None

    sem_key = build_semantic_list_key(user_id, doc_ids)
    try:
        raw_items = await redis_pool.lrange(sem_key, 0, SEMANTIC_CACHE_MAX_ITEMS - 1)
        best_score = -1.0
        best_payload = None

        for raw in raw_items or []:
            item = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
            vec = item.get("embedding")
            if not vec:
                continue
            sim = _cosine_similarity(query_vec, vec)
            if sim > best_score:
                best_score = sim
                best_payload = item

        if best_payload and best_score >= threshold and best_payload.get("answer", "").strip():
            logger.info(
                f"[SemanticCache HIT] score={best_score:.4f} | "
                f"orig='{best_payload.get('query', '')[:40]}' | new='{query[:40]}'"
            )
            best_payload["similarity"] = round(best_score, 4)
            return best_payload, "semantic", query_vec
        else:
            logger.info(
                f"[SemanticCache MISS] items={len(raw_items or [])} | "
                f"best_score={best_score:.4f} < threshold={threshold} | new='{query[:40]}'"
            )
    except Exception as e:
        logger.warning(f"[SemanticCache] Semantic lookup error: {e}")

    return None, "miss", query_vec


async def store_semantic_cache(
    redis_pool,
    user_id: int,
    doc_ids: List[int],
    query: str,
    answer: str,
    citations: List[Dict[str, Any]],
    suggestions: List[str],
    query_vec: Optional[List[float]] = None,
    ttl_seconds: int = RAG_CACHE_TTL_SECONDS,
):
    """Lưu đồng thời vào Exact Cache và Semantic Cache list (giới hạn N item gần nhất)."""
    if not answer.strip():
        return

    exact_key = build_exact_cache_key(user_id, doc_ids, query)
    exact_payload = {
        "answer": answer,
        "citations": citations,
        "suggestions": suggestions,
    }
    try:
        await redis_pool.set(
            exact_key,
            json.dumps(exact_payload, ensure_ascii=False),
            ex=ttl_seconds,
        )
    except Exception as e:
        logger.warning(f"[SemanticCache] Exact store error: {e}")

    if query_vec is None:
        query_vec = embed_query_safe(query)
    if not query_vec:
        return

    sem_key = build_semantic_list_key(user_id, doc_ids)
    sem_entry = {
        "query": query.strip(),
        "embedding": query_vec,
        "answer": answer,
        "citations": citations,
        "suggestions": suggestions,
    }
    try:
        await redis_pool.lpush(sem_key, json.dumps(sem_entry, ensure_ascii=False))
        await redis_pool.ltrim(sem_key, 0, SEMANTIC_CACHE_MAX_ITEMS - 1)
        await redis_pool.expire(sem_key, ttl_seconds)
    except Exception as e:
        logger.warning(f"[SemanticCache] Semantic store error: {e}")