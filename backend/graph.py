import os
import re
import logging
from typing import List, Dict, Any, TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.tools import DuckDuckGoSearchResults
from langgraph.graph import StateGraph, END

from database import SessionLocal
from retriever import hybrid_search_and_rerank, get_document_overview_chunks, _extract_text

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MAIN_MODEL = os.getenv("MAIN_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-3.5-flash")

_primary_llm = ChatGoogleGenerativeAI(
    model=MAIN_MODEL,
    api_key=GEMINI_API_KEY,
    temperature=0.1,
    max_retries=4,
)

_fallback_llm = ChatGoogleGenerativeAI(
    model=FALLBACK_MODEL,
    api_key=GEMINI_API_KEY,
    temperature=0.1,
    max_retries=3,
)

_web_search_tool = DuckDuckGoSearchResults(num_results=4)


def _invoke_llm_with_fallback(messages: List[Any]) -> str:
    """Gọi LLM chính, tự động chuyển sang Fallback model nếu gặp lỗi quá tải 429/503."""
    try:
        res = _primary_llm.invoke(messages)
        return _extract_text(res.content)
    except Exception as e:
        logger.warning(f"Primary LLM ({MAIN_MODEL}) failed: {e}. Switching to {FALLBACK_MODEL}...")
        res = _fallback_llm.invoke(messages)
        return _extract_text(res.content)


class AgentState(TypedDict):
    document_id: int
    query: str
    standalone_query: str
    chat_history: List[Dict[str, str]]
    is_summary_query: bool
    documents: List[Dict[str, Any]]
    web_results: List[Dict[str, Any]]
    used_web_search: bool
    rewrite_count: int
    answer: str
    citations: List[Dict[str, Any]]


def rewrite_query(state: AgentState) -> Dict[str, Any]:
    """Viết lại câu hỏi độc lập dựa trên lịch sử hội thoại và nhận diện câu hỏi tóm tắt / định vị trang."""
    query = state["query"]
    history = state.get("chat_history", [])
    rewrite_count = state.get("rewrite_count", 0)

    # Nếu người dùng hỏi đích danh số trang ('trang 2', 'page 5'), giữ nguyên query để retriever lọc theo metadata
    if re.search(r"(?:trang|page)\s*\d+", query.lower()):
        return {"standalone_query": query, "is_summary_query": False}

    summary_keywords = ["tóm tắt", "tổng quan", "nội dung chính", "toàn bộ tài liệu", "mục lục", "summary", "overview"]
    is_summary = any(kw in query.lower() for kw in summary_keywords)

    if not history and rewrite_count == 0:
        return {"standalone_query": query, "is_summary_query": is_summary}

    history_str = "\n".join([f"{m['role']}: {m['content']}" for m in history[-4:]])
    prompt = (
        "Dựa vào lịch sử hội thoại dưới đây, hãy viết lại câu hỏi mới nhất thành một câu hỏi tìm kiếm độc lập, "
        "rõ nghĩa và đầy đủ từ khóa chuyên môn để truy xuất tài liệu. Chỉ trả về câu hỏi đã viết lại.\n\n"
        f"Lịch sử hội thoại:\n{history_str}\n\n"
        f"Câu hỏi gốc: {query}"
    )
    standalone = _invoke_llm_with_fallback([HumanMessage(content=prompt)]).strip()
    return {
        "standalone_query": standalone or query,
        "is_summary_query": is_summary,
    }


def retrieve(state: AgentState) -> Dict[str, Any]:
    """Truy xuất ngữ cảnh từ PostgreSQL + pgvector + Reranker."""
    db = SessionLocal()
    try:
        doc_id = state["document_id"]
        if state.get("is_summary_query"):
            docs = get_document_overview_chunks(db, doc_id, max_chunks=12)
        else:
            docs = hybrid_search_and_rerank(db, doc_id, state["standalone_query"], candidate_k=8, final_k=5)
        return {"documents": docs}
    finally:
        db.close()


def grade_documents(state: AgentState) -> str:
    """Đánh giá chất lượng tài liệu truy xuất để quyết định Generate, Rewrite hay Web Search."""
    docs = state.get("documents", [])
    if state.get("is_summary_query") and docs:
        return "generate"

    if not docs:
        return "web_search" if state.get("rewrite_count", 0) >= 1 else "transform_query"

    top_score = max(d.get("score", 0.0) for d in docs)
    # Điểm reranker >= 4.0 (hoặc RRF score > 0 nếu fallback) là đủ thông tin trả lời
    if top_score >= 4.0 or (0 < top_score < 1.0):
        return "generate"

    if state.get("rewrite_count", 0) < 1:
        return "transform_query"
    return "web_search"


def transform_query(state: AgentState) -> Dict[str, Any]:
    """Mở rộng từ khóa tìm kiếm nếu lần truy xuất đầu chưa đạt ngưỡng liên quan."""
    q = state["standalone_query"]
    prompt = (
        "Câu truy vấn sau chưa tìm được đoạn văn bản khớp chính xác trong tài liệu. "
        "Hãy viết lại câu truy vấn bằng cách giữ nguyên các ký hiệu toán học/thuật ngữ và bổ sung từ đồng nghĩa liên quan. "
        "Chỉ trả về câu truy vấn mới:\n"
        f"{q}"
    )
    new_q = _invoke_llm_with_fallback([HumanMessage(content=prompt)]).strip()
    return {
        "standalone_query": new_q or q,
        "rewrite_count": state.get("rewrite_count", 0) + 1,
    }


def web_search(state: AgentState) -> Dict[str, Any]:
    """Fallback tìm kiếm ngoài Internet khi tài liệu không chứa thông tin."""
    try:
        raw = _web_search_tool.invoke(state["standalone_query"])
        return {
            "web_results": [{"content": str(raw), "source": "Web Search"}],
            "used_web_search": True,
        }
    except Exception as e:
        logger.warning(f"Web search fallback failed: {e}")
        return {"web_results": [], "used_web_search": False}


def generate(state: AgentState) -> Dict[str, Any]:
    """Tổng hợp câu trả lời bám sát ngữ cảnh, bắt buộc gắn trích dẫn [Trang X] chính xác."""
    docs = state.get("documents", [])
    web_results = state.get("web_results", [])
    query = state["query"]

    context_blocks = []
    for d in docs:
        context_blocks.append(f"--- NGUỒN [Trang {d['page_number']}] ---\n{d['content']}")

    for w in web_results:
        context_blocks.append(f"--- NGUỒN [Web Search] ---\n{w['content']}")

    full_context = "\n\n".join(context_blocks) if context_blocks else "Không có ngữ cảnh."

    system_prompt = (
        "Bạn là trợ lý phân tích tài liệu chính xác cao của DocuMind AI.\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. Chỉ sử dụng dữ kiện, số liệu, công thức và đề bài có trong NGỮ CẢNH được cung cấp. Tuyệt đối không bịa đặt thông tin ngoài tài liệu.\n"
        "2. BẮT BUỘC gắn trích dẫn nguồn theo đúng định dạng `[Trang X]` ngay cuối mỗi ý chính, mỗi bước trích xuất dữ liệu hoặc kết luận (ví dụ: `... [Trang 3].`).\n"
        "3. Với bài toán hoặc câu hỏi tính toán: trích dẫn nguyên văn đề bài/dữ kiện từ ngữ cảnh kèm `[Trang X]`, sau đó trình bày các bước tính toán ngắn gọn, chính xác và chốt đáp án cuối cùng kèm `[Trang X]`.\n"
        "4. Nếu ngữ cảnh không chứa thông tin để trả lời, hãy nói rõ tài liệu không đề cập."
    )

    user_prompt = (
        f"NGỮ CẢNH TÀI LIỆU:\n{full_context}\n\n"
        f"CÂU HỎI CỦA NGƯỜI DÙNG: {query}\n\n"
        "Hãy trả lời rõ ràng, chính xác bằng tiếng Việt và đảm bảo mọi thông tin trích từ tài liệu đều có gắn `[Trang X]`:"
    )

    answer = _invoke_llm_with_fallback(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )

    # Trích xuất danh sách citations phục vụ PDF Highlighter trên Frontend
    cited_pages = set(int(p) for p in re.findall(r"\[Trang\s*(\d+)\]", answer))
    citations = []
    for d in docs:
        if not cited_pages or d["page_number"] in cited_pages:
            citations.append(
                {
                    "chunk_id": d["chunk_id"],
                    "page_number": d["page_number"],
                    "snippet": d["content"][:220],
                    "score": round(float(d.get("score", 0.0)), 3),
                }
            )

    return {
        "answer": answer,
        "citations": citations[:5],
    }


def build_rag_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("transform_query", transform_query)
    workflow.add_node("web_search", web_search)
    workflow.add_node("generate", generate)

    workflow.set_entry_point("rewrite_query")
    workflow.add_edge("rewrite_query", "retrieve")

    workflow.add_conditional_edges(
        "retrieve",
        grade_documents,
        {
            "generate": "generate",
            "transform_query": "transform_query",
            "web_search": "web_search",
        },
    )

    workflow.add_edge("transform_query", "retrieve")
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


rag_graph = build_rag_graph()