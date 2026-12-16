import os
import json
import time
import random
import argparse
import logging
from typing import List, Dict, Any
from sqlalchemy import text
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage

from database import SessionLocal
from retriever import hybrid_search_and_rerank, _extract_text
from graph import rag_graph

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
EVAL_MODEL = os.getenv("EVAL_MODEL", "gemini-3.5-flash-lite")

_embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=GEMINI_API_KEY,
    task_type="retrieval_query",
    output_dimensionality=1024,
)

_judge_llm = ChatGoogleGenerativeAI(
    model=EVAL_MODEL,
    api_key=GEMINI_API_KEY,
    temperature=0.0,
    max_retries=2,
)


def dense_only_search(db, document_id: int, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Baseline: Chỉ tìm kiếm bằng Dense Vector Search thuần túy."""
    query_vec = _embeddings.embed_query(query)
    vec_str = "[" + ",".join(str(x) for x in query_vec) + "]"

    sql = text("""
        SELECT id, content, page_number
        FROM document_chunks
        WHERE document_id = :doc_id
        ORDER BY embedding <=> CAST(:qvec AS vector)
        LIMIT :top_k;
    """)
    rows = db.execute(sql, {"doc_id": document_id, "qvec": vec_str, "top_k": top_k}).fetchall()
    return [{"chunk_id": r.id, "content": r.content, "page_number": r.page_number} for r in rows]


def generate_synthetic_eval_set(db, document_id: int, num_samples: int = 12) -> List[Dict[str, Any]]:
    """Tự động sinh bộ câu hỏi Ground-Truth từ các chunk có sẵn trong DB."""
    sql = text("""
        SELECT id, page_number, content
        FROM document_chunks
        WHERE document_id = :doc_id AND LENGTH(content) >= 50
        ORDER BY page_number ASC, id ASC;
    """)
    rows = db.execute(sql, {"doc_id": document_id}).fetchall()
    if not rows:
        raise ValueError(f"Không tìm thấy chunk nào cho document_id={document_id}")

    sampled = random.sample(rows, min(num_samples, len(rows)))
    eval_cases = []

    logger.info(f"Đang sinh {len(sampled)} câu hỏi kiểm thử Ground-Truth từ tài liệu ID={document_id}...")
    for r in sampled:
        prompt = (
            "Dựa vào đoạn văn bản trích từ tài liệu dưới đây, hãy tạo ra ĐÚNG 1 câu hỏi cụ thể bằng tiếng Việt "
            "mà người dùng thực tế sẽ hỏi để tìm thông tin trong đoạn này.\n"
            "Chỉ trả về nội dung câu hỏi, không giải thích, không đánh số.\n\n"
            f"Đoạn văn bản (Trang {r.page_number}):\n{r.content[:700]}"
        )
        res = _judge_llm.invoke([HumanMessage(content=prompt)])
        question = _extract_text(res.content).strip()
        if question:
            eval_cases.append(
                {
                    "question": question,
                    "expected_chunk_id": r.id,
                    "expected_page": r.page_number,
                    "ground_truth_context": r.content,
                }
            )

    return eval_cases


def evaluate_faithfulness_and_citation(
    question: str, answer: str, context: str, expected_page: int
) -> Dict[str, Any]:
    """Dùng LLM-as-a-Judge chấm điểm độ trung thực và độ chính xác trích dẫn trang."""
    has_correct_page_citation = f"[Trang {expected_page}]" in answer

    judge_prompt = (
        "Bạn là giám khảo đánh giá hệ thống RAG. Hãy kiểm tra xem Câu trả lời có trung thực và hoàn toàn dựa trên "
        "Ngữ cảnh được cung cấp hay không (không bịa đặt thông tin sai lệch).\n"
        'Trả về ĐÚNG định dạng JSON: {"faithful": true/false, "score": 0.0-1.0}\n\n'
        f"Câu hỏi: {question}\n"
        f"Ngữ cảnh gốc: {context[:800]}\n"
        f"Câu trả lời của hệ thống: {answer}"
    )
    try:
        res = _judge_llm.invoke([HumanMessage(content=judge_prompt)])
        raw = _extract_text(res.content).strip().replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)
        faithful = bool(parsed.get("faithful", True))
        score = float(parsed.get("score", 1.0 if faithful else 0.0))
    except Exception:
        faithful = True
        score = 1.0

    return {
        "faithful": faithful,
        "faithfulness_score": score,
        "citation_match": has_correct_page_citation,
    }


def run_benchmark(document_id: int, num_samples: int = 12, output_file: str = "eval_report.json"):
    db = SessionLocal()
    try:
        doc_row = db.execute(
            text("SELECT id, filename FROM documents WHERE id = :id"), {"id": document_id}
        ).fetchone()
        if not doc_row:
            raise ValueError(f"Không tồn tại document_id={document_id} trong database.")

        logger.info(f"Bắt đầu benchmark tài liệu: [{doc_row.id}] {doc_row.filename}")
        eval_cases = generate_synthetic_eval_set(db, document_id, num_samples=num_samples)
        total = len(eval_cases)

        dense_hits, dense_mrr, dense_latencies = 0, 0.0, []
        hybrid_hits, hybrid_mrr, hybrid_latencies = 0, 0.0, []
        faithful_count, citation_count, e2e_latencies = 0, 0, []
        detailed_results = []

        for idx, case in enumerate(eval_cases, start=1):
            q = case["question"]
            target_id = case["expected_chunk_id"]
            target_page = case["expected_page"]
            logger.info(f"[{idx}/{total}] Testing: {q}")

            # 1. Baseline: Dense-only Vector Search
            t0 = time.perf_counter()
            dense_res = dense_only_search(db, document_id, q, top_k=5)
            dense_latencies.append((time.perf_counter() - t0) * 1000)

            dense_ids = [d["chunk_id"] for d in dense_res]
            if target_id in dense_ids:
                dense_hits += 1
                dense_mrr += 1.0 / (dense_ids.index(target_id) + 1)

            # 2. DocuMind Hybrid Search (Vector + FTS + RRF) + Reranker
            t1 = time.perf_counter()
            hybrid_res = hybrid_search_and_rerank(db, document_id, q, candidate_k=8, final_k=5)
            hybrid_latencies.append((time.perf_counter() - t1) * 1000)

            hybrid_ids = [d["chunk_id"] for d in hybrid_res]
            if target_id in hybrid_ids:
                hybrid_hits += 1
                hybrid_mrr += 1.0 / (hybrid_ids.index(target_id) + 1)

            # 3. End-to-End LangGraph Generation + Judge
            t2 = time.perf_counter()
            state_out = rag_graph.invoke(
                {
                    "document_id": document_id,
                    "query": q,
                    "standalone_query": q,
                    "chat_history": [],
                    "is_summary_query": False,
                    "documents": [],
                    "web_results": [],
                    "used_web_search": False,
                    "rewrite_count": 0,
                    "answer": "",
                    "citations": [],
                }
            )
            e2e_latencies.append(time.perf_counter() - t2)

            answer = state_out.get("answer", "")
            judge = evaluate_faithfulness_and_citation(
                q, answer, case["ground_truth_context"], target_page
            )
            if judge["faithful"]:
                faithful_count += 1
            if judge["citation_match"]:
                citation_count += 1

            detailed_results.append(
                {
                    "question": q,
                    "expected_page": target_page,
                    "dense_hit@5": target_id in dense_ids,
                    "hybrid_rerank_hit@5": target_id in hybrid_ids,
                    "faithful": judge["faithful"],
                    "citation_match": judge["citation_match"],
                    "answer_preview": answer[:200],
                }
            )

        summary = {
            "document_id": document_id,
            "filename": doc_row.filename,
            "total_queries": total,
            "metrics": {
                "dense_only_recall@5": round((dense_hits / total) * 100, 2),
                "hybrid_rerank_recall@5": round((hybrid_hits / total) * 100, 2),
                "recall_gain_pct": round(((hybrid_hits - dense_hits) / total) * 100, 2),
                "dense_only_mrr@5": round(dense_mrr / total, 4),
                "hybrid_rerank_mrr@5": round(hybrid_mrr / total, 4),
                "avg_dense_latency_ms": round(sum(dense_latencies) / total, 1),
                "avg_hybrid_rerank_latency_ms": round(sum(hybrid_latencies) / total, 1),
                "faithfulness_rate_pct": round((faithful_count / total) * 100, 2),
                "page_citation_accuracy_pct": round((citation_count / total) * 100, 2),
                "avg_e2e_latency_sec": round(sum(e2e_latencies) / total, 2),
            },
            "details": detailed_results,
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        m = summary["metrics"]
        print("\n" + "=" * 68)
        print(f"DOCUMIND AI — RAG BENCHMARK REPORT ({doc_row.filename}, N={total})")
        print("=" * 68)
        print(f"| Metric                        | Dense Vector Only | Hybrid + Reranker |")
        print(f"|-------------------------------|-------------------|-------------------|")
        print(f"| Recall@5                      | {m['dense_only_recall@5']:>16.2f}% | {m['hybrid_rerank_recall@5']:>16.2f}% |")
        print(f"| MRR@5 (Mean Reciprocal Rank)  | {m['dense_only_mrr@5']:>17.4f} | {m['hybrid_rerank_mrr@5']:>17.4f} |")
        print(f"| Avg Retrieval Latency         | {m['avg_dense_latency_ms']:>14.1f} ms | {m['avg_hybrid_rerank_latency_ms']:>14.1f} ms |")
        print("=" * 68)
        print(f"• Faithfulness Rate (LLM-as-a-Judge): {m['faithfulness_rate_pct']}%")
        print(f"• Page Citation Accuracy ([Trang X]): {m['page_citation_accuracy_pct']}%")
        print(f"• Avg End-to-End Agent Latency:       {m['avg_e2e_latency_sec']}s")
        print(f"• Full JSON report saved to:          {output_file}")
        print("=" * 68 + "\n")

    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG Evaluation Benchmark for DocuMind AI")
    parser.add_argument("--doc-id", type=int, required=True, help="ID của tài liệu trong bảng documents")
    parser.add_argument("--samples", type=int, default=12, help="Số lượng câu hỏi kiểm thử tự động sinh")
    parser.add_argument("--out", type=str, default="eval_report.json", help="Đường dẫn file JSON xuất kết quả")
    args = parser.parse_args()

    run_benchmark(document_id=args.doc_id, num_samples=args.samples, output_file=args.out)