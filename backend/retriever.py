import os
import re
import json
import logging
from typing import List, Dict, Any, Optional
from sqlalchemy import text
from sqlalchemy.orm import Session
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-3.5-flash")

_embeddings_model = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=GEMINI_API_KEY,
    task_type="retrieval_query",
    output_dimensionality=1024,
)

_primary_reranker = ChatGoogleGenerativeAI(
    model=RERANKER_MODEL,
    api_key=GEMINI_API_KEY,
    temperature=0.0,
    max_retries=4,
)

_fallback_reranker = ChatGoogleGenerativeAI(
    model=FALLBACK_MODEL,
    api_key=GEMINI_API_KEY,
    temperature=0.0,
    max_retries=3,
)


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content)


def _invoke_reranker_with_fallback(prompt: str) -> str:
    try:
        res = _primary_reranker.invoke([HumanMessage(content=prompt)])
        return _extract_text(res.content)
    except Exception as e:
        logger.warning(f"Primary reranker ({RERANKER_MODEL}) failed: {e}. Switching to {FALLBACK_MODEL}...")
        res = _fallback_reranker.invoke([HumanMessage(content=prompt)])
        return _extract_text(res.content)


def _extract_target_page(query: str) -> Optional[int]:
    """Phát hiện nếu người dùng hỏi đích danh một số trang cụ thể (ví dụ: 'trang 2', 'page 5')."""
    match = re.search(r"(?:trang|page)\s*(\d+)", query.lower())
    if match:
        return int(match.group(1))
    return None


def _normalize_doc_ids(document_id: Optional[int] = None, document_ids: Optional[List[int]] = None) -> List[int]:
    ids = []
    if document_ids:
        ids.extend(int(d) for d in document_ids if d is not None)
    if document_id is not None and int(document_id) not in ids:
        ids.append(int(document_id))
    return ids


def hybrid_search_and_rerank(
    db: Session,
    document_id: Optional[int] = None,
    query: str = "",
    candidate_k: int = 10,
    final_k: int = 6,
    rrf_k: int = 60,
    document_ids: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Multi-Document Hybrid Search + Metadata Page-Filtering + Listwise LLM Reranker:
    - Truy vấn song song trên 1 hoặc nhiều tài liệu qua `document_id = ANY(:doc_ids)`.
    - Trả về kèm `document_id` và `document_title` để LLM trích dẫn rõ nguồn từng file.
    """
    doc_ids = _normalize_doc_ids(document_id, document_ids)
    if not doc_ids:
        return []

    target_page = _extract_target_page(query)
    if target_page is not None:
        page_rows = db.execute(
            text("""
                SELECT
                    dc.id AS chunk_id,
                    dc.document_id,
                    d.filename AS document_title,
                    dc.content,
                    dc.page_number
                FROM document_chunks dc
                JOIN documents d ON d.id = dc.document_id
                WHERE dc.document_id = ANY(:doc_ids)
                  AND dc.page_number = :page_num
                ORDER BY dc.document_id ASC, dc.id ASC
                LIMIT :limit_k;
            """),
            {"doc_ids": doc_ids, "page_num": target_page, "limit_k": final_k},
        ).fetchall()

        if page_rows:
            return [
                {
                    "chunk_id": r.chunk_id,
                    "document_id": r.document_id,
                    "document_title": r.document_title,
                    "content": r.content,
                    "page_number": r.page_number,
                    "rrf_score": 1.0,
                    "score": 10.0,
                }
                for r in page_rows
            ]

    query_vec = _embeddings_model.embed_query(query)
    vec_str = "[" + ",".join(str(x) for x in query_vec) + "]"

    # Tự động mở rộng candidate_k nếu tìm kiếm trên nhiều tài liệu cùng lúc
    effective_cand_k = max(candidate_k, len(doc_ids) * 4)
    effective_final_k = max(final_k, min(10, len(doc_ids) * 3))

    sql = text("""
        WITH dense_search AS (
            SELECT
                dc.id AS chunk_id,
                dc.document_id,
                d.filename AS document_title,
                dc.content,
                dc.page_number,
                ROW_NUMBER() OVER (ORDER BY dc.embedding <=> CAST(:qvec AS vector)) AS rank_dense
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id
            WHERE dc.document_id = ANY(:doc_ids)
            ORDER BY dc.embedding <=> CAST(:qvec AS vector)
            LIMIT :cand_limit
        ),
        sparse_search AS (
            SELECT
                dc.id AS chunk_id,
                dc.document_id,
                d.filename AS document_title,
                dc.content,
                dc.page_number,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(to_tsvector('simple', dc.content), plainto_tsquery('simple', :qtext)) DESC
                ) AS rank_sparse
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id
            WHERE dc.document_id = ANY(:doc_ids)
              AND to_tsvector('simple', dc.content) @@ plainto_tsquery('simple', :qtext)
            LIMIT :cand_limit
        ),
        combined AS (
            SELECT
                COALESCE(d.chunk_id, s.chunk_id) AS chunk_id,
                COALESCE(d.document_id, s.document_id) AS document_id,
                COALESCE(d.document_title, s.document_title) AS document_title,
                COALESCE(d.content, s.content) AS content,
                COALESCE(d.page_number, s.page_number) AS page_number,
                (
                    COALESCE(1.0 / (:rrf_k + d.rank_dense), 0.0) +
                    COALESCE(1.0 / (:rrf_k + s.rank_sparse), 0.0)
                ) AS rrf_score
            FROM dense_search d
            FULL OUTER JOIN sparse_search s ON d.chunk_id = s.chunk_id
        )
        SELECT chunk_id, document_id, document_title, content, page_number, rrf_score
        FROM combined
        ORDER BY rrf_score DESC
        LIMIT :candidate_k;
    """)

    rows = db.execute(
        sql,
        {
            "doc_ids": doc_ids,
            "qvec": vec_str,
            "qtext": query,
            "cand_limit": effective_cand_k * 2,
            "rrf_k": rrf_k,
            "candidate_k": effective_cand_k,
        },
    ).fetchall()

    if not rows:
        return []

    candidates = [
        {
            "chunk_id": r.chunk_id,
            "document_id": r.document_id,
            "document_title": r.document_title,
            "content": r.content,
            "page_number": r.page_number,
            "rrf_score": float(r.rrf_score),
            "score": float(r.rrf_score),
        }
        for r in rows
    ]

    if len(candidates) == 1:
        return candidates

    candidates_text = "\n".join(
        [
            f"[{i}] (Tài liệu: {c['document_title']} | Trang {c['page_number']}): {c['content'][:420]}"
            for i, c in enumerate(candidates)
        ]
    )
    rerank_prompt = (
        f"Chấm điểm mức độ liên quan (0-10) của từng đoạn văn bản sau với câu hỏi: '{query}'.\n"
        "Chỉ trả về mảng JSON điểm số theo đúng thứ tự index, ví dụ: [9, 2, 7, 1]. Không giải thích.\n\n"
        f"{candidates_text}"
    )

    try:
        raw_scores = _invoke_reranker_with_fallback(rerank_prompt)
        cleaned = raw_scores.strip().replace("```json", "").replace("```", "").strip()
        scores = json.loads(cleaned)
        for i, c in enumerate(candidates):
            c["score"] = float(scores[i]) if i < len(scores) else 0.0
    except Exception as e:
        logger.warning(f"Reranker fallback to RRF score: {e}")
        for c in candidates:
            c["score"] = c["rrf_score"]

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:effective_final_k]


def get_document_overview_chunks(
    db: Session,
    document_id: Optional[int] = None,
    max_chunks: int = 12,
    document_ids: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """Lấy các đoạn rải đều trên 1 hoặc nhiều tài liệu phục vụ tóm tắt & so sánh tổng quan."""
    doc_ids = _normalize_doc_ids(document_id, document_ids)
    if not doc_ids:
        return []

    per_doc_limit = max(4, max_chunks // len(doc_ids))
    sql = text("""
        WITH bucketed AS (
            SELECT
                dc.id AS chunk_id,
                dc.document_id,
                d.filename AS document_title,
                dc.content,
                dc.page_number,
                NTILE(:per_doc_limit) OVER (
                    PARTITION BY dc.document_id
                    ORDER BY dc.page_number ASC, dc.id ASC
                ) AS bucket
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id
            WHERE dc.document_id = ANY(:doc_ids)
        ),
        numbered AS (
            SELECT
                chunk_id,
                document_id,
                document_title,
                content,
                page_number,
                ROW_NUMBER() OVER (
                    PARTITION BY document_id, bucket
                    ORDER BY chunk_id ASC
                ) AS rn
            FROM bucketed
        )
        SELECT chunk_id, document_id, document_title, content, page_number
        FROM numbered
        WHERE rn = 1
        ORDER BY document_id ASC, page_number ASC, chunk_id ASC;
    """)
    rows = db.execute(sql, {"doc_ids": doc_ids, "per_doc_limit": per_doc_limit}).fetchall()
    return [
        {
            "chunk_id": r.chunk_id,
            "document_id": r.document_id,
            "document_title": r.document_title,
            "content": r.content,
            "page_number": r.page_number,
            "score": 1.0,
        }
        for r in rows
    ]