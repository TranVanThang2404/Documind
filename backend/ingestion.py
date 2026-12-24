import os
import re
import time
import tempfile
import logging
from typing import List, Dict, Any
import pymupdf4llm
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sqlalchemy.orm import Session
from models import Document, DocumentChunk, DocumentStatus
from database import engine, Base
from storage import download_pdf_to_temp

Base.metadata.create_all(bind=engine)

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "15"))
EMBED_SLEEP_SEC = float(os.getenv("EMBED_SLEEP_SEC", "12.0"))


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += chunk_size - overlap
    return chunks


def extract_pdf_pages(file_path: str) -> List[Dict[str, Any]]:
    pages_data = pymupdf4llm.to_markdown(file_path, page_chunks=True)
    extracted = []
    for idx, page in enumerate(pages_data):
        meta = page.get("metadata", {})
        page_num = meta.get("page", idx) + 1
        page_text = page.get("text", "")
        for chunk in split_text(page_text):
            extracted.append(
                {
                    "content": chunk,
                    "page_number": page_num,
                    "bbox": {
                        "page_width": meta.get("page_width"),
                        "page_height": meta.get("page_height"),
                    },
                }
            )
    return extracted


def _embed_batch_with_retry(
    embeddings_model: GoogleGenerativeAIEmbeddings,
    texts: List[str],
    max_retries: int = 5,
) -> List[List[float]]:
    """Gọi Gemini Embedding theo batch, đọc đúng retryDelay từ lỗi 429 và tự chờ."""
    for attempt in range(max_retries):
        try:
            return embeddings_model.embed_documents(texts)
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                match = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str)
                wait_sec = int(float(match.group(1))) + 3 if match else 30 * (attempt + 1)
                logger.warning(
                    f"Chạm rate limit Gemini Embedding (429). Chờ {wait_sec}s rồi thử lại ({attempt + 1}/{max_retries})..."
                )
                time.sleep(wait_sec)
            else:
                raise
    raise RuntimeError("Vượt quá số lần thử lại khi gọi Gemini Embedding API.")


def run_ingestion_pipeline(db: Session, doc_id: int, s3_key: str):
    """Pipeline Multi-user: Kéo PDF -> Parse -> Batch Embed (Gemini + Retry 429) -> Lưu pgvector -> Xóa file tạm."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        logger.error(f"Document {doc_id} not found")
        return

    tmp_path = None
    try:
        doc.status = DocumentStatus.PROCESSING
        db.commit()

        # 1. Tải file từ storage về file tạm
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_path = tmp_file.name
        download_pdf_to_temp(s3_key, tmp_path)

        # 2. Trích xuất Markdown & số trang
        chunk_items = extract_pdf_pages(tmp_path)
        if not chunk_items:
            raise ValueError("Không trích xuất được nội dung văn bản từ file PDF.")

        # 3. Khởi tạo Gemini Embeddings (1024-dim khớp với pgvector)
        embeddings_model = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=GEMINI_API_KEY,
            output_dimensionality=1024,
        )

        total_batches = (len(chunk_items) + EMBED_BATCH_SIZE - 1) // EMBED_BATCH_SIZE

        # 4. Batch Embedding & Save kèm giãn nhịp tránh 429
        for i in range(0, len(chunk_items), EMBED_BATCH_SIZE):
            batch_items = chunk_items[i : i + EMBED_BATCH_SIZE]
            batch_texts = [item["content"] for item in batch_items]

            embeddings = _embed_batch_with_retry(embeddings_model, batch_texts)

            for idx, item in enumerate(batch_items):
                new_chunk = DocumentChunk(
                    document_id=doc_id,
                    content=item["content"],
                    page_number=item["page_number"],
                    bbox=item["bbox"],
                    embedding=embeddings[idx],
                )
                db.add(new_chunk)

            db.commit()
            logger.info(f"Doc {doc_id}: Processed batch {i // EMBED_BATCH_SIZE + 1}/{total_batches}")

            # Nghỉ giãn nhịp giữa các batch để giữ tốc độ <= 75 chunks/phút
            if i + EMBED_BATCH_SIZE < len(chunk_items):
                time.sleep(EMBED_SLEEP_SEC)

        doc.status = DocumentStatus.READY
        db.commit()
        logger.info(f"Doc {doc_id}: Ingestion READY ({len(chunk_items)} chunks)")

    except Exception as e:
        logger.error(f"Error during ingestion for doc {doc_id}: {str(e)}")
        db.rollback()
        doc.status = DocumentStatus.FAILED
        doc.error_message = str(e)
        db.commit()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)