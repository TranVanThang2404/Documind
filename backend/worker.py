import os
import logging
import pymupdf4llm
from sqlalchemy import text
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from database import SessionLocal
from models import Document, DocumentChunk

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")

_doc_embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=GEMINI_API_KEY,
    task_type="retrieval_document",
    output_dimensionality=1024,
)

_text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
)


def process_document_pipeline(document_id: int, file_path: str):
    """
    Pipeline xử lý tài liệu bất đồng bộ:
    1. Trích xuất cấu trúc Markdown theo từng trang bằng PyMuPDF4LLM (giữ bảng biểu & công thức).
    2. Chia đoạn thông minh theo ranh giới cấu trúc Markdown (RecursiveCharacterTextSplitter).
    3. Sinh vector embedding 1024 chiều (gemini-embedding-001) theo batch.
    4. Lưu vào PostgreSQL + pgvector và tạo chỉ mục GIN cho Full-Text Search.
    """
    db = SessionLocal()
    try:
        doc_record = db.query(Document).filter(Document.id == document_id).first()
        if not doc_record:
            logger.error(f"Document ID {document_id} not found.")
            return

        doc_record.status = "PROCESSING"
        db.commit()

        # Trích xuất PDF sang Markdown theo từng trang (giữ nguyên bảng biểu & phân cấp tiêu đề)
        md_pages = pymupdf4llm.to_markdown(file_path, page_chunks=True)
        doc_record.page_count = len(md_pages)

        chunk_records = []
        for page_data in md_pages:
            page_num = page_data["metadata"]["page"] + 1
            raw_md = page_data.get("text", "").strip()
            if not raw_md:
                continue

            splits = _text_splitter.split_text(raw_md)
            for idx, chunk_text in enumerate(splits):
                cleaned_chunk = chunk_text.strip()
                if len(cleaned_chunk) < 20:
                    continue
                chunk_records.append(
                    {
                        "page_number": page_num,
                        "chunk_index": idx,
                        "content": cleaned_chunk,
                    }
                )

        if not chunk_records:
            raise ValueError("Không trích xuất được nội dung văn bản nào từ tài liệu PDF.")

        # Embed theo batch (25 chunks/lần) để tối ưu tốc độ và tránh vượt rate limit
        batch_size = 25
        all_vectors = []
        for i in range(0, len(chunk_records), batch_size):
            batch_texts = [c["content"] for c in chunk_records[i : i + batch_size]]
            vectors = _doc_embeddings.embed_documents(batch_texts)
            all_vectors.extend(vectors)

        # Xóa chunk cũ (nếu re-index) và lưu chunk mới
        db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).delete()

        for item, vec in zip(chunk_records, all_vectors):
            db_chunk = DocumentChunk(
                document_id=document_id,
                page_number=item["page_number"],
                chunk_index=item["chunk_index"],
                content=item["content"],
                embedding=vec,
            )
            db.add(db_chunk)

        doc_record.status = "READY"
        db.commit()
        logger.info(f"Document {document_id} processed successfully: {len(chunk_records)} chunks.")

    except Exception as e:
        db.rollback()
        logger.error(f"Error processing document {document_id}: {e}", exc_info=True)
        doc_record = db.query(Document).filter(Document.id == document_id).first()
        if doc_record:
            doc_record.status = "FAILED"
            db.commit()
    finally:
        db.close()