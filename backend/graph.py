import os
import logging
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from ddgs import DDGS

from retriever import hybrid_search_and_rerank, get_all_chunks_ordered
from database import SessionLocal

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MAIN_MODEL = os.getenv("MAIN_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-2.5-flash")

_primary_llm = ChatGoogleGenerativeAI(
    model=MAIN_MODEL,
    google_api_key=GEMINI_API_KEY,
    temperature=0.1,
    max_retries=2,
)

_fallback_llm = ChatGoogleGenerativeAI(
    model=FALLBACK_MODEL,
    google_api_key=GEMINI_API_KEY,
    temperature=0.1,
    max_retries=2,
)

# Tự động retry khi gặp 503/429 và chuyển sang FALLBACK_MODEL nếu model chính quá tải
llm = _primary_llm.with_fallbacks([_fallback_llm])


def _extract_text(content: Any) -> str:
    """Chuẩn hóa response.content (có thể là str hoặc list block của Gemini 3) thành str thuần."""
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


def _is_document_positional_query(query: str) -> bool:
    """Kiểm tra xem câu hỏi có đang trỏ tới số câu, bài, phần, trang cụ thể trong tài liệu hay không."""
    q_lower = query.lower()
    doc_ref_keywords = [
        "câu ",
        "bài ",
        "phần ",
        "trang ",
        "mục ",
        "chương ",
        "đáp án",
        "tài liệu",
        "đề ",
    ]
    return any(kw in q_lower for kw in doc_ref_keywords)


class GraphState(TypedDict):
    document_id: int
    query: str
    standalone_query: str
    chat_history: List[Dict[str, str]]
    is_summary_query: bool
    documents: List[Dict[str, Any]]
    web_results: List[Dict[str, str]]
    used_web_search: bool
    rewrite_count: int
    answer: str
    citations: List[Dict[str, Any]]


def contextualize_node(state: GraphState) -> Dict[str, Any]:
    query = state["query"].strip()
    history = state.get("chat_history", [])

    summary_keywords = [
        "tóm tắt",
        "tổng quan",
        "nội dung chính",
        "toàn bộ tài liệu",
        "summarize",
        "overview",
        "summary",
    ]
    is_summary = any(kw in query.lower() for kw in summary_keywords)

    if not history or is_summary:
        return {
            "standalone_query": query,
            "is_summary_query": is_summary,
        }

    history_text = "\n".join(
        [f"{m['role']}: {str(m['content'])[:300]}" for m in history[-4:]]
    )
    prompt = (
        "Dựa vào lịch sử hội thoại sau, hãy viết lại câu hỏi mới nhất thành một câu hỏi độc lập, "
        "rõ nghĩa để tìm kiếm thông tin. Chỉ trả về câu hỏi đã viết lại, không giải thích.\n\n"
        f"Lịch sử:\n{history_text}\n\nCâu hỏi mới: {query}"
    )
    try:
        res = llm.invoke([HumanMessage(content=prompt)])
        rewritten = _extract_text(res.content).strip() or query
    except Exception:
        rewritten = query

    return {
        "standalone_query": rewritten,
        "is_summary_query": is_summary,
    }


def retrieve_and_rerank_node(state: GraphState) -> Dict[str, Any]:
    db = SessionLocal()
    is_positional = _is_document_positional_query(
        state["standalone_query"]
    ) or _is_document_positional_query(state["query"])

    try:
        try:
            docs = hybrid_search_and_rerank(
                db=db,
                document_id=state["document_id"],
                query=state["standalone_query"],
                candidate_k=12,
                final_k=6,
            )
        except TypeError:
            docs = hybrid_search_and_rerank(
                document_id=state["document_id"],
                query=state["standalone_query"],
            )

        top_docs = docs[:6]

        # Nếu hỏi theo vị trí ("câu 2 phần 1", "bài 3"...) -> bổ sung thêm các chunk đầu tài liệu để không bỏ sót
        if is_positional:
            ordered_chunks = get_all_chunks_ordered(
                db=db, document_id=state["document_id"]
            )
            existing_ids = {d["chunk_id"] for d in top_docs}
            for c in ordered_chunks[:10]:
                if c["chunk_id"] not in existing_ids:
                    top_docs.append(
                        {
                            "chunk_id": c["chunk_id"],
                            "page_number": c["page_number"],
                            "content": c["content"],
                            "bbox": c.get("bbox") or {},
                            "score": 0.8,
                        }
                    )
            top_docs.sort(key=lambda x: (x["page_number"], x["chunk_id"]))
            return {
                "documents": top_docs[:12],
                "used_web_search": False,
                "web_results": [],
            }
    finally:
        db.close()

    if not top_docs:
        return {"documents": [], "used_web_search": False, "web_results": []}

    preview = "\n---\n".join(
        [f"[Trang {d['page_number']}]: {d['content'][:400]}" for d in top_docs]
    )
    grade_prompt = (
        "Bạn là bộ lọc kiểm tra độ liên quan. Hãy xem các đoạn trích từ tài liệu dưới đây có chứa thông tin "
        "để trả lời trực tiếp hoặc liên quan đến câu hỏi của người dùng hay không.\n"
        "Chỉ trả lời đúng 1 từ: YES hoặc NO.\n\n"
        f"Câu hỏi: {state['standalone_query']}\n\n"
        f"Đoạn trích tài liệu:\n{preview}"
    )
    try:
        grade_res = llm.invoke([HumanMessage(content=grade_prompt)])
        is_relevant = "YES" in _extract_text(grade_res.content).strip().upper()
    except Exception:
        is_relevant = True

    return {
        "documents": top_docs if is_relevant else [],
        "used_web_search": False,
        "web_results": [],
    }


def rewrite_query_node(state: GraphState) -> Dict[str, Any]:
    count = state.get("rewrite_count", 0) + 1
    prompt = (
        "Câu hỏi tìm kiếm trong tài liệu chưa trả về kết quả tốt. "
        "Hãy trích xuất các từ khóa cốt lõi và viết lại câu hỏi ngắn gọn, sát nghĩa hơn. "
        "Chỉ trả về câu hỏi mới.\n\n"
        f"Câu hỏi gốc: {state['standalone_query']}"
    )
    try:
        res = llm.invoke([HumanMessage(content=prompt)])
        new_q = _extract_text(res.content).strip() or state["standalone_query"]
    except Exception:
        new_q = state["standalone_query"]

    return {
        "standalone_query": new_q,
        "rewrite_count": count,
    }


def web_search_node(state: GraphState) -> Dict[str, Any]:
    """Tự động tìm kiếm trên Internet (DuckDuckGo) khi tài liệu không có thông tin."""
    query = state["standalone_query"]
    logger.info(f"Document lacked context. Triggering Web Search for: {query}")
    results = []
    try:
        raw_hits = list(DDGS().text(query, max_results=4))
        for idx, item in enumerate(raw_hits, start=1):
            results.append(
                {
                    "index": idx,
                    "title": item.get("title", "Nguồn Internet"),
                    "url": item.get("href", ""),
                    "snippet": item.get("body", ""),
                }
            )
    except Exception as e:
        logger.error(f"Web search failed: {str(e)}")

    return {
        "web_results": results,
        "used_web_search": True,
    }


def summarize_map_reduce_node(state: GraphState) -> Dict[str, Any]:
    db = SessionLocal()
    try:
        chunks = get_all_chunks_ordered(db=db, document_id=state["document_id"])
        docs = [
            {
                "chunk_id": c.get("chunk_id") or c.get("id"),
                "page_number": c.get("page_number", 1),
                "content": c.get("content", ""),
                "bbox": c.get("bbox") or {},
                "score": 1.0,
            }
            for c in chunks[:24]
        ]
        return {"documents": docs}
    finally:
        db.close()


def generate_node(state: GraphState) -> Dict[str, Any]:
    docs = state.get("documents", [])
    web_results = state.get("web_results", [])
    used_web = state.get("used_web_search", False)

    citations = []

    if docs and not used_web:
        context_blocks = []
        for d in docs:
            page_num = d["page_number"]
            context_blocks.append(f"[Trang {page_num}]: {d['content']}")
            citations.append(
                {
                    "chunk_id": d["chunk_id"],
                    "page_number": page_num,
                    "bbox": d.get("bbox", {}),
                    "text_snippet": d["content"][:220],
                    "source_type": "document",
                }
            )

        context_str = "\n\n".join(context_blocks)
        system_prompt = (
            "Bạn là trợ lý phân tích tài liệu DocuMind AI. Hãy trả lời câu hỏi dựa trên ngữ cảnh tài liệu được cung cấp.\n"
            "Quy tắc bắt buộc:\n"
            "1. Trả lời bằng tiếng Việt rõ ràng, mạch lạc, định dạng Markdown dễ đọc (dùng LaTeX $...$ cho công thức toán nếu có).\n"
            "2. Nếu người dùng hỏi đáp án hoặc lời giải cho một câu hỏi trắc nghiệm/tự luận trong tài liệu, hãy trích lại ngắn gọn đề bài của câu đó, giải thích từng bước và chốt đáp án chính xác.\n"
            "3. Mọi thông tin lấy từ tài liệu PHẢI gắn trích dẫn ngay cuối câu theo đúng cú pháp [Trang X] (ví dụ: [Trang 1]).\n"
            "4. Không tự ý bịa đặt thông tin không có trong ngữ cảnh."
        )
        user_prompt = f"Ngữ cảnh tài liệu:\n{context_str}\n\nCâu hỏi: {state['query']}"

    elif web_results:
        web_blocks = []
        for w in web_results:
            web_blocks.append(
                f"[Web {w['index']} - {w['title']}]({w['url']}): {w['snippet']}"
            )
            citations.append(
                {
                    "chunk_id": 900000 + w["index"],
                    "page_number": 0,
                    "bbox": {},
                    "text_snippet": f"{w['title']} — {w['snippet'][:180]}",
                    "source_type": "web",
                    "url": w["url"],
                    "title": w["title"],
                }
            )

        web_str = "\n\n".join(web_blocks)
        system_prompt = (
            "Tài liệu người dùng tải lên không chứa thông tin cho câu hỏi này, nên hệ thống đã tự động tìm kiếm bổ sung từ Internet.\n"
            "Quy tắc trả lời:\n"
            "1. Mở đầu bằng một dòng thông báo ngắn: _Thông tin này không có trong tài liệu của bạn, dưới đây là kết quả tổng hợp từ Internet:_\n"
            "2. Trả lời chính xác, súc tích bằng tiếng Việt dựa trên các kết quả tìm kiếm bên dưới.\n"
            "3. Gắn trích dẫn dạng [Web 1], [Web 2]... tương ứng với nguồn đã dùng."
        )
        user_prompt = f"Kết quả tìm kiếm Internet:\n{web_str}\n\nCâu hỏi: {state['query']}"

    else:
        system_prompt = "Bạn là trợ lý DocuMind AI."
        user_prompt = (
            f"Hãy thông báo lịch sự bằng tiếng Việt rằng không tìm thấy nội dung tương ứng với câu hỏi '{state['query']}' "
            "trong tài liệu hiện tại (có thể do tài liệu chưa được trích xuất văn bản hoặc câu hỏi nằm ngoài phạm vi tài liệu)."
        )

    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )

    return {
        "answer": _extract_text(response.content),
        "citations": citations,
    }


def route_after_contextualize(state: GraphState) -> str:
    if state.get("is_summary_query"):
        return "summarize_map_reduce"
    return "retrieve_and_rerank"


def route_after_retrieve(state: GraphState) -> str:
    docs = state.get("documents", [])
    if len(docs) > 0:
        return "generate"
    if state.get("rewrite_count", 0) < 1:
        return "rewrite_query"
    if _is_document_positional_query(state["query"]):
        return "generate"
    return "web_search"


workflow = StateGraph(GraphState)

workflow.add_node("contextualize", contextualize_node)
workflow.add_node("retrieve_and_rerank", retrieve_and_rerank_node)
workflow.add_node("rewrite_query", rewrite_query_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("summarize_map_reduce", summarize_map_reduce_node)
workflow.add_node("generate", generate_node)

workflow.set_entry_point("contextualize")

workflow.add_conditional_edges(
    "contextualize",
    route_after_contextualize,
    {
        "summarize_map_reduce": "summarize_map_reduce",
        "retrieve_and_rerank": "retrieve_and_rerank",
    },
)

workflow.add_conditional_edges(
    "retrieve_and_rerank",
    route_after_retrieve,
    {
        "generate": "generate",
        "rewrite_query": "rewrite_query",
        "web_search": "web_search",
    },
)

workflow.add_edge("rewrite_query", "retrieve_and_rerank")
workflow.add_edge("web_search", "generate")
workflow.add_edge("summarize_map_reduce", "generate")
workflow.add_edge("generate", END)

rag_graph = workflow.compile()