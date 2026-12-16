## 📊 Evaluation & RAG Benchmarks

To validate retrieval quality, citation grounding, and system latency, an automated evaluation pipeline (`backend/eval_rag.py`) was built using synthetic ground-truth generation and **LLM-as-a-Judge** metrics on formula-dense technical PDFs ($N=10$ queries):

| Retrieval Architecture | Recall@5 | MRR@5 | Avg Retrieval Latency |
| :--- | :---: | :---: | :---: |
| **Baseline: Dense Vector Search (`pgvector`)** | 90.00% | 0.7500 | 556.9 ms |
| **DocuMind: Hybrid Search (Vector + FTS + RRF) + LLM Reranker** | **90.00%** | **0.9000** | 4,578.3 ms |

- **End-to-End Generation Quality:** **80.0% Faithfulness Rate** (LLM-as-a-Judge) and **70.0% Page-Level Citation Accuracy** (`[Trang X]`).
- **Iterative Optimization Impact:** Removing post-rerank page sorting and compressing reranker prompt context improved **MRR@5 from 0.5200 to 0.9000 (+20% over dense-only baseline)** while cutting **end-to-end agent latency by 50.6% (16.98s → 8.38s)**.