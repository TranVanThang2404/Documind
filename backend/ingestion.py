import os
import tempfile
import logging
from typing import List, Dict, Any
import pymupdf4llm
from langchain_ollama import OllamaEmbeddings
from sqlalchemy.orm import Session
from models import Document, DocumentChunk, DocumentStatus
from database import engine, Base
from storage import download_pdf_to_temp

Base.metadata.create_all(bind=engine)

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")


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


def run_ingestion_pipeline(db: Session, doc_id: int, s3_key: str):
    """Pipeline Multi-user: Kéo PDF từ MinIO -> Parse -> Batch Embed -> Lưu pgvector -> Xóa file tạm."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        logger.error(f"Document {doc_id} not found")
        return

    tmp_path = None
    try:
        doc.status = DocumentStatus.PROCESSING
        db.commit()

        # 1. Tải file từ MinIO về file tạm
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_path = tmp_file.name
        download_pdf_to_temp(s3_key, tmp_path)

        # 2. Trích xuất Markdown & số trang
        chunk_items = extract_pdf_pages(tmp_path)
        if not chunk_items:
            raise ValueError("Không trích xuất được nội dung văn bản từ file PDF.")

        # 3. Khởi tạo OllamaEmbeddings
        embeddings_model = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
        )

        # 4. Batch Embedding & Save
        for i in range(0, len(chunk_items), 16):
            batch_items = chunk_items[i : i + 16]
            batch_texts = [item["content"] for item in batch_items]
            embeddings = embeddings_model.embed_documents(batch_texts)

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
            logger.info(f"Doc {doc_id}: Processed batch {i // 16 + 1}")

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