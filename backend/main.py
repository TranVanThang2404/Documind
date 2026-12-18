import os
import re
import json
import uuid
import hashlib
import logging
from typing import Optional, List
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session
from arq import create_pool
from urllib.parse import quote
from arq.connections import RedisSettings
from sse_starlette.sse import EventSourceResponse
import jwt

from graph import rag_graph, _extract_text
try:
    from graph import generate_follow_up_questions
except ImportError:
    generate_follow_up_questions = None

from database import SessionLocal, engine
from models import Document, DocumentStatus, User, Conversation, Message, Base
from auth import (
    get_db,
    hash_password,
    verify_password,
    create_access_token,
    get_current_user,
    JWT_SECRET_KEY,
    JWT_ALGORITHM,
)
from storage import (
    ensure_bucket_exists,
    upload_pdf_bytes,
    get_pdf_stream,
    delete_pdf_object,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_FILE_SIZE_MB = 20
MAX_DOCS_PER_USER = 10
ALLOWED_EXTENSIONS = (".pdf", ".docx")
RAG_CACHE_TTL_SECONDS = int(os.getenv("RAG_CACHE_TTL_SECONDS", "86400"))  # 24 giờ


def _build_rag_cache_key(user_id: int, doc_ids: List[int], query: str) -> str:
    """Chuẩn hóa câu hỏi + danh sách tài liệu đã sắp xếp để tạo khóa cache nhất quán."""
    normalized_q = re.sub(r"\s+", " ", query.strip().lower())
    sorted_docs = ",".join(str(d) for d in sorted(set(doc_ids)))
    raw_sig = f"u:{user_id}|docs:{sorted_docs}|q:{normalized_q}"
    digest = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:24]
    return f"rag_cache:u:{user_id}:{digest}"


async def _invalidate_user_rag_cache(redis_pool, user_id: int):
    """Dọn dẹp toàn bộ cache RAG của user khi danh sách tài liệu thay đổi."""
    try:
        cursor = b"0"
        pattern = f"rag_cache:u:{user_id}:*"
        while True:
            cursor, keys = await redis_pool.scan(cursor, match=pattern, count=100)
            if keys:
                await redis_pool.delete(*keys)
            if cursor == 0 or cursor == b"0":
                break
    except Exception as e:
        logger.warning(f"Failed to invalidate RAG cache for user {user_id}: {e}")


def _recover_stuck_documents():
    """Tự động khôi phục các tài liệu bị kẹt PROCESSING nếu Render container bị restart ngang chừng."""
    db = SessionLocal()
    try:
        stuck_docs = (
            db.query(Document)
            .filter(Document.status.in_([DocumentStatus.PENDING, DocumentStatus.PROCESSING]))
            .all()
        )
        if stuck_docs:
            for d in stuck_docs:
                d.status = DocumentStatus.FAILED
                d.error_message = "Tiến trình xử lý bị gián đoạn do server khởi động lại. Vui lòng xóa và tải lên lại tài liệu."
            db.commit()
            logger.info(f"[Startup Recovery] Reset {len(stuck_docs)} interrupted documents to FAILED.")
    except Exception as e:
        logger.error(f"[Startup Recovery] Error: {e}")
        db.rollback()
    finally:
        db.close()


def _safe_generate_suggestions(query: str, answer: str, citations: list) -> List[str]:
    """Gọi hàm sinh 3 câu hỏi gợi ý đào sâu nếu có sẵn trong graph.py."""
    if not generate_follow_up_questions or not answer.strip():
        return []
    try:
        snippets = "\n".join(
            [str(c.get("content", ""))[:250] for c in (citations or [])[:3] if isinstance(c, dict)]
        )
        result = generate_follow_up_questions(
            query=query,
            answer=answer,
            context_snippets=snippets,
        )
        if isinstance(result, list):
            return [str(q).strip() for q in result if str(q).strip()][:3]
    except Exception as e:
        logger.warning(f"[Follow-up Suggestions] Failed: {e}")
    return []


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    _recover_stuck_documents()
    ensure_bucket_exists()
    redis_url = os.getenv("REDIS_URL", "redis://redis:6379")
    app.state.redis_pool = await create_pool(RedisSettings.from_dsn(redis_url))
    yield
    await app.state.redis_pool.close()


app = FastAPI(title="DocuMind AI Production API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- SCHEMAS ---
class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(..., min_length=2, max_length=100)
    password: str = Field(..., min_length=6, max_length=100)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class ChatRequest(BaseModel):
    document_id: int
    document_ids: Optional[List[int]] = None
    query: str = Field(..., min_length=1, max_length=2000)
    conversation_id: Optional[int] = None


# --- AUTH ENDPOINTS ---
@app.post("/api/auth/register")
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == payload.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="Email đã được đăng ký")

    new_user = User(
        email=payload.email,
        full_name=payload.full_name.strip(),
        hashed_password=hash_password(payload.password),
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    token = create_access_token(new_user.id, new_user.email)
    return {
        "access_token": token,
        "user": {
            "id": new_user.id,
            "email": new_user.email,
            "full_name": new_user.full_name,
        },
    }


@app.post("/api/auth/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Sai email hoặc mật khẩu")

    token = create_access_token(user.id, user.email)
    return {
        "access_token": token,
        "user": {
            "id": user.id,
            "email": user.email,
            "full_name": user.full_name,
        },
    }


@app.get("/api/auth/me")
def get_me(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "email": current_user.email,
        "full_name": current_user.full_name,
    }


# --- DOCUMENT ENDPOINTS ---
@app.get("/api/documents")
def list_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    docs = (
        db.query(Document)
        .filter(Document.user_id == current_user.id)
        .order_by(Document.created_at.desc())
        .all()
    )
    return [
        {
            "id": d.id,
            "filename": d.filename,
            "status": d.status.value,
            "error_message": d.error_message,
            "created_at": d.created_at.isoformat() if d.created_at else None,
        }
        for d in docs
    ]


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not file.filename or not file.filename.lower().endswith(ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail="Hệ thống chỉ hỗ trợ định dạng file .PDF và .DOCX",
        )

    doc_count = db.query(Document).filter(Document.user_id == current_user.id).count()
    if doc_count >= MAX_DOCS_PER_USER:
        raise HTTPException(
            status_code=400,
            detail=f"Mỗi tài khoản chỉ được lưu tối đa {MAX_DOCS_PER_USER} tài liệu. Vui lòng xóa bớt tài liệu cũ.",
        )

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="File bị rỗng")
    if len(file_bytes) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"Dung lượng file vượt quá giới hạn {MAX_FILE_SIZE_MB}MB",
        )

    try:
        safe_ext = os.path.splitext(file.filename)[1].lower()
        s3_key = f"users/{current_user.id}/{uuid.uuid4()}{safe_ext}"
        upload_pdf_bytes(s3_key, file_bytes)

        new_doc = Document(
            user_id=current_user.id,
            filename=file.filename,
            s3_key=s3_key,
            status=DocumentStatus.PENDING,
        )
        db.add(new_doc)
        db.commit()
        db.refresh(new_doc)

        await app.state.redis_pool.enqueue_job(
            "process_upload_job", new_doc.id, s3_key
        )

        return {"message": "File uploaded successfully", "doc_id": new_doc.id}
    except Exception as e:
        logger.error(f"Error uploading file: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Lỗi tải lên hệ thống: {str(e)}")


@app.get("/api/documents/{document_id}/file")
def get_document_file(
    document_id: int,
    token: str = Query(...),
    db: Session = Depends(get_db),
):
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        user_id = int(payload.get("sub"))
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token")

    doc = (
        db.query(Document)
        .filter(Document.id == document_id, Document.user_id == user_id)
        .first()
    )
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    try:
        minio_obj = get_pdf_stream(doc.s3_key)
        display_name = os.path.splitext(doc.filename)[0] + ".pdf"
        encoded_name = quote(display_name)
        return StreamingResponse(
            minio_obj.stream(32 * 1024),
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"inline; filename*=UTF-8''{encoded_name}"
            },
        )
    except Exception as e:
        logger.error(f"Error streaming PDF from Storage (s3_key={doc.s3_key}): {str(e)}")
        raise HTTPException(status_code=404, detail=f"PDF not found in storage: {str(e)}")


@app.delete("/api/documents/{document_id}")
async def delete_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    doc = (
        db.query(Document)
        .filter(Document.id == document_id, Document.user_id == current_user.id)
        .first()
    )
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    delete_pdf_object(doc.s3_key)
    db.delete(doc)
    db.commit()
    await _invalidate_user_rag_cache(app.state.redis_pool, current_user.id)
    return {"message": "Deleted"}


# --- CONVERSATION & HISTORY ENDPOINTS ---
@app.get("/api/documents/{document_id}/conversations")
def list_conversations(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    convs = (
        db.query(Conversation)
        .filter(
            Conversation.document_id == document_id,
            Conversation.user_id == current_user.id,
        )
        .order_by(Conversation.created_at.desc())
        .all()
    )
    return [
        {
            "id": c.id,
            "title": c.title,
            "created_at": c.created_at.isoformat() if c.created_at else None,
        }
        for c in convs
    ]


@app.get("/api/conversations/{conversation_id}/messages")
def get_conversation_messages(
    conversation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.user_id == current_user.id,
        )
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return [
        {
            "id": str(m.id),
            "role": m.role,
            "content": m.content,
            "citations": m.citations or [],
        }
        for m in conv.messages
    ]


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.user_id == current_user.id,
        )
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    db.delete(conv)
    db.commit()
    return {"message": "Conversation deleted"}


# --- SSE CHAT STREAM + REDIS RAG CACHE (< 50ms) + SMART FOLLOW-UP + ANTI-SPAM LOCK ---
@app.post("/api/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống")

    lock_key = f"chat_lock:user:{current_user.id}"
    acquired = await app.state.redis_pool.set(lock_key, "1", ex=60, nx=True)
    if not acquired:
        raise HTTPException(
            status_code=429,
            detail="Hệ thống đang xử lý câu hỏi trước của bạn. Vui lòng đợi hoàn tất rồi gửi tiếp.",
        )

    try:
        target_doc_ids = [payload.document_id]
        if payload.document_ids:
            for did in payload.document_ids:
                if did not in target_doc_ids:
                    target_doc_ids.append(did)

        docs = (
            db.query(Document)
            .filter(
                Document.id.in_(target_doc_ids),
                Document.user_id == current_user.id,
            )
            .all()
        )
        if len(docs) != len(target_doc_ids):
            await app.state.redis_pool.delete(lock_key)
            raise HTTPException(status_code=404, detail="Một hoặc nhiều tài liệu không tồn tại")

        unready_docs = [d.filename for d in docs if d.status != DocumentStatus.READY]
        if unready_docs:
            await app.state.redis_pool.delete(lock_key)
            raise HTTPException(
                status_code=400,
                detail=f"Tài liệu chưa sẵn sàng để truy vấn: {', '.join(unready_docs)}",
            )

        primary_doc = next(d for d in docs if d.id == payload.document_id)

        if payload.conversation_id:
            conv = (
                db.query(Conversation)
                .filter(
                    Conversation.id == payload.conversation_id,
                    Conversation.user_id == current_user.id,
                )
                .first()
            )
            if not conv:
                await app.state.redis_pool.delete(lock_key)
                raise HTTPException(status_code=404, detail="Không tìm thấy hội thoại")
        else:
            prefix = f"[+{len(target_doc_ids) - 1} tài liệu] " if len(target_doc_ids) > 1 else ""
            title = (prefix + payload.query.strip())[:60]
            conv = Conversation(
                user_id=current_user.id,
                document_id=primary_doc.id,
                title=title,
            )
            db.add(conv)
            db.commit()
            db.refresh(conv)

        user_msg = Message(
            conversation_id=conv.id,
            role="user",
            content=payload.query.strip(),
        )
        db.add(user_msg)
        db.commit()

        past_messages = (
            db.query(Message)
            .filter(Message.conversation_id == conv.id, Message.id != user_msg.id)
            .order_by(Message.created_at.desc())
            .limit(4)
            .all()
        )
        chat_history = [
            {"role": m.role, "content": m.content} for m in reversed(past_messages)
        ]

        conv_id = conv.id
        user_id = current_user.id
        cache_key = _build_rag_cache_key(user_id, target_doc_ids, payload.query)
    except HTTPException:
        raise
    except Exception as e:
        await app.state.redis_pool.delete(lock_key)
        raise HTTPException(status_code=500, detail=str(e))

    async def generate_events():
        try:
            yield {
                "event": "conversation",
                "data": json.dumps({"conversation_id": conv_id}),
            }

            # 1. Kiểm tra Redis RAG Cache (< 50ms)
            cached_raw = await app.state.redis_pool.get(cache_key)
            if cached_raw:
                try:
                    cached_payload = json.loads(
                        cached_raw.decode("utf-8") if isinstance(cached_raw, bytes) else cached_raw
                    )
                    cached_answer = cached_payload.get("answer", "")
                    cached_citations = cached_payload.get("citations", [])
                    cached_suggestions = cached_payload.get("suggestions", [])

                    if cached_answer.strip():
                        logger.info(f"[RAG Cache HIT] key={cache_key}")
                        yield {
                            "event": "status",
                            "data": json.dumps(
                                {"message": "⚡ Truy xuất tức thì từ bộ nhớ đệm Redis (< 50ms)..."},
                                ensure_ascii=False,
                            ),
                        }
                        yield {
                            "event": "token",
                            "data": json.dumps({"content": cached_answer}, ensure_ascii=False),
                        }

                        save_db = SessionLocal()
                        try:
                            ai_msg = Message(
                                conversation_id=conv_id,
                                role="assistant",
                                content=cached_answer,
                                citations=cached_citations,
                            )
                            save_db.add(ai_msg)
                            save_db.commit()
                        finally:
                            save_db.close()

                        yield {
                            "event": "citations",
                            "data": json.dumps({"citations": cached_citations}, ensure_ascii=False),
                        }
                        if cached_suggestions:
                            yield {
                                "event": "suggestions",
                                "data": json.dumps(
                                    {"suggestions": cached_suggestions}, ensure_ascii=False
                                ),
                            }
                        yield {"event": "done", "data": "{}"}
                        return
                except Exception as cache_err:
                    logger.warning(f"[RAG Cache] Parse error, falling back to full pipeline: {cache_err}")

            # 2. Cache MISS -> Chạy đầy đủ LangGraph Agentic RAG
            initial_state = {
                "document_id": payload.document_id,
                "document_ids": target_doc_ids,
                "query": payload.query,
                "standalone_query": payload.query,
                "chat_history": chat_history,
                "is_summary_query": False,
                "documents": [],
                "web_results": [],
                "used_web_search": False,
                "rewrite_count": 0,
                "answer": "",
                "citations": [],
            }

            status_map = {
                "rewrite_query": "Đang phân tích ngữ cảnh câu hỏi...",
                "retrieve": (
                    f"Đang truy xuất & đối chiếu chéo {len(target_doc_ids)} tài liệu..."
                    if len(target_doc_ids) > 1
                    else "Đang truy xuất Hybrid SQL & chấm điểm Reranker..."
                ),
                "transform_query": "Tài liệu chưa khớp, đang mở rộng từ khóa...",
                "web_search": "Không thấy trong tài liệu, đang tìm kiếm trên Internet...",
                "generate": "Đang biên soạn câu trả lời chính xác...",
            }

            final_citations = []
            full_answer = ""
            streamed_any_token = False

            async for event in rag_graph.astream_events(initial_state, version="v2"):
                kind = event["event"]
                node_name = event.get("metadata", {}).get("langgraph_node", "")

                if kind == "on_chain_start" and event.get("name") in status_map:
                    yield {
                        "event": "status",
                        "data": json.dumps(
                            {"message": status_map[event["name"]]}, ensure_ascii=False
                        ),
                    }

                elif kind == "on_chat_model_stream" and node_name == "generate":
                    chunk = event["data"].get("chunk")
                    if chunk:
                        token_text = _extract_text(getattr(chunk, "content", ""))
                        if token_text:
                            streamed_any_token = True
                            full_answer += token_text
                            yield {
                                "event": "token",
                                "data": json.dumps(
                                    {"content": token_text}, ensure_ascii=False
                                ),
                            }

                elif kind == "on_chain_end" and event.get("name") == "generate":
                    output = event["data"].get("output") or {}
                    final_citations = output.get("citations", [])
                    if not streamed_any_token and output.get("answer"):
                        full_answer = _extract_text(output["answer"])
                        yield {
                            "event": "token",
                            "data": json.dumps(
                                {"content": full_answer}, ensure_ascii=False
                            ),
                        }

            suggestions: List[str] = []
            if full_answer.strip():
                save_db = SessionLocal()
                try:
                    ai_msg = Message(
                        conversation_id=conv_id,
                        role="assistant",
                        content=full_answer,
                        citations=final_citations,
                    )
                    save_db.add(ai_msg)
                    save_db.commit()
                finally:
                    save_db.close()

                # Gửi citations ngay để UX không bị chậm
                yield {
                    "event": "citations",
                    "data": json.dumps({"citations": final_citations}, ensure_ascii=False),
                }

                # Sinh 3 câu hỏi gợi ý đào sâu
                suggestions = _safe_generate_suggestions(
                    query=payload.query,
                    answer=full_answer,
                    citations=final_citations,
                )
                if suggestions:
                    yield {
                        "event": "suggestions",
                        "data": json.dumps({"suggestions": suggestions}, ensure_ascii=False),
                    }

                # Lưu kết quả kèm suggestions vào Redis Cache (TTL 24h)
                try:
                    await app.state.redis_pool.set(
                        cache_key,
                        json.dumps(
                            {
                                "answer": full_answer,
                                "citations": final_citations,
                                "suggestions": suggestions,
                            },
                            ensure_ascii=False,
                        ),
                        ex=RAG_CACHE_TTL_SECONDS,
                    )
                except Exception as save_cache_err:
                    logger.warning(f"[RAG Cache] Save error: {save_cache_err}")
            else:
                yield {
                    "event": "citations",
                    "data": json.dumps({"citations": final_citations}, ensure_ascii=False),
                }

            yield {"event": "done", "data": "{}"}

        except Exception as e:
            logger.error(f"Error in chat stream: {str(e)}")
            yield {
                "event": "error",
                "data": json.dumps({"detail": str(e)}, ensure_ascii=False),
            }
        finally:
            await app.state.redis_pool.delete(f"chat_lock:user:{user_id}")

    return EventSourceResponse(generate_events())