import os
import json
import logging
from typing import List, Dict, Any
from sqlalchemy import text
from sqlalchemy.orm import Session
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-2.5-flash")

_embeddings_model = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=GEMINI_API_KEY,
    task_type="retrieval_query",
    output_dimensionality=1024,
)

_primary_reranker = ChatGoogleGenerativeAI(
    model=RERANKER_MODEL,
    google_api_key=GEMINI_API_KEY,
    temperature=0.0,
    max_retries=1,
)

_fallback_reranker = ChatGoogleGenerativeAI(
    model=FALLBACK_MODEL,
    google_api_key=GEMINI_API_KEY,
    temperature=0.0,
    max_retries=1,
)

_reranker_llm = _primary_reranker.with_fallbacks([_fallback_reranker])


def _extract_text(content: Any) -> str:
    """Chuẩn hóa response.content (str hoặc list block của Gemini 3) thành str thuần."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content) if content is not None else ""


def rerank_candidates_batch(query: str, rows: list) -> List[float]:
    """Chấm điểm mức độ liên quan của toàn bộ candidate chunks trong 1 lần gọi Gemini API."""
    if not rows:
        return []

    candidates_text = "\n\n".join(
        [f"[{idx}] {r.content[:450]}" for idx, r in enumerate(rows)]
    )
    prompt = (
        "Bạn là hệ thống Reranker đánh giá mức độ liên quan giữa Câu hỏi và từng Đoạn văn bản.\n"
        f"Hãy chấm điểm mỗi đoạn từ 0.0 (hoàn toàn không liên quan) đến 1.0 (trả lời trực tiếp câu hỏi).\n"
        f"Chỉ trả về đúng một mảng JSON gồm {len(rows)} số thực theo đúng thứ tự [0..{len(rows)-1}], "
        "không giải thích, không markdown. Ví dụ: [0.95, 0.1, 0.8]\n\n"
        f"Câu hỏi: {query}\n\n"
        f"Danh sách đoạn văn bản:\n{candidates_text}"
    )

    try:
        res = _reranker_llm.invoke([HumanMessage(content=prompt)])
        raw = _extract_text(res.content).strip().replace("```json", "").replace("```", "").strip()
        scores = json.loads(raw)
        if isinstance(scores, list) and len(scores) == len(rows):
            return [max(0.0, min(1.0, float(s))) for s in scores]
    except Exception as e:
        logger.warning(f"Gemini Reranker fallback do lỗi parse: {e}")

    return [0.5] * len(rows)


def hybrid_search_and_rerank(
    db: Session, document_id: int, query: str, candidate_k: int = 8, final_k: int = 5
) -> List[Dict[str, Any]]:
    query_vec = _embeddings_model.embed_query(query)
    vec_str = "[" + ",".join(str(x) for x in query_vec) + "]"

    sql = text("""
        WITH vector_search AS (
            SELECT id, content, page_number, bbox,
                   ROW_NUMBER() OVER (ORDER BY embedding <=> CAST(:qvec AS vector)) AS rank_v
            FROM document_chunks
            WHERE document_id = :doc_id
            ORDER BY embedding <=> CAST(:qvec AS vector)
            LIMIT :cand_k
        ),
        keyword_search AS (
            SELECT id, content, page_number, bbox,
                   ROW_NUMBER() OVER (
                       ORDER BY ts_rank_cd(to_tsvector('simple', content), plainto_tsquery('simple', :qtext)) DESC
                   ) AS rank_k
            FROM document_chunks
            WHERE document_id = :doc_id
              AND to_tsvector('simple', content) @@ plainto_tsquery('simple', :qtext)
            LIMIT :cand_k
        ),
        rrf AS (
            SELECT
                COALESCE(v.id, k.id) AS id,
                COALESCE(v.content, k.content) AS content,
                COALESCE(v.page_number, k.page_number) AS page_number,
                COALESCE(v.bbox, k.bbox) AS bbox,
                (COALESCE(1.0 / (60 + v.rank_v), 0.0) + COALESCE(1.0 / (60 + k.rank_k), 0.0)) AS rrf_score
            FROM vector_search v
            FULL OUTER JOIN keyword_search k ON v.id = k.id
        )
        SELECT id, content, page_number, bbox, rrf_score
        FROM rrf
        ORDER BY rrf_score DESC
        LIMIT :cand_k;
    """)

    rows = db.execute(
        sql,
        {
            "doc_id": document_id,
            "qvec": vec_str,
            "qtext": query,
            "cand_k": candidate_k,
        },
    ).fetchall()

    if not rows:
        return []

    scores = rerank_candidates_batch(query, rows)

    reranked = []
    for r, rel_score in zip(rows, scores):
        combined_score = rel_score * 10.0 + float(r.rrf_score)
        reranked.append(
            {
                "chunk_id": r.id,
                "content": r.content,
                "page_number": r.page_number,
                "bbox": r.bbox or {},
                "score": combined_score,
                "is_relevant": rel_score >= 0.5,
            }
        )

    reranked.sort(key=lambda x: x["score"], reverse=True)
    top_chunks = reranked[:final_k]
    top_chunks.sort(key=lambda x: (x["page_number"], x["chunk_id"]))
    return top_chunks


def get_all_chunks_ordered(db: Session, document_id: int) -> List[Dict[str, Any]]:
    sql = text("""
        SELECT id, content, page_number, bbox
        FROM document_chunks
        WHERE document_id = :doc_id
        ORDER BY page_number ASC, id ASC;
    """)
    rows = db.execute(sql, {"doc_id": document_id}).fetchall()
    return [
        {
            "chunk_id": r.id,
            "content": r.content,
            "page_number": r.page_number,
            "bbox": r.bbox or {},
        }
        for r in rows
    ]