import os
import asyncio
import subprocess
import tempfile
import logging
import fitz  # PyMuPDF
from arq.connections import RedisSettings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from database import SessionLocal
from models import Document, DocumentChunk, DocumentStatus
from storage import get_pdf_stream, upload_pdf_bytes

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")


def convert_docx_to_pdf(docx_path: str, output_dir: str) -> str:
    """Chuyển đổi file .docx sang .pdf bằng LibreOffice headless."""
    cmd = [
        "libreoffice",
        "--headless",
        "--convert-to",
        "pdf",
        "--outdir",
        output_dir,
        docx_path,
    ]
    subprocess.run(
        cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90
    )
    base_name = os.path.splitext(os.path.basename(docx_path))[0]
    return os.path.join(output_dir, f"{base_name}.pdf")


def _extract_chunks_from_pdf(pdf_path: str) -> list:
    """Chạy tách trang, chunking và tìm tọa độ bbox trong thread riêng để không block event loop."""
    pdf_doc = fitz.open(pdf_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks_to_embed = []
    for page_idx in range(len(pdf_doc)):
        page = pdf_doc[page_idx]
        page_num = page_idx + 1
        page_text = page.get_text("text").replace("\x00", "").strip()
        if not page_text:
            continue

        crop = page.cropbox
        page_w = crop.width if crop.width > 0 else page.rect.width
        page_h = crop.height if crop.height > 0 else page.rect.height
        offset_x = crop.x0
        offset_y = crop.y0

        split_texts = splitter.split_text(page_text)
        for text_piece in split_texts:
            clean_piece = text_piece.replace("\x00", "").strip()
            if not clean_piece:
                continue

            lines = [
                ln.strip()
                for ln in clean_piece.splitlines()
                if len(ln.strip()) >= 6
            ]
            matched_rects = []
            for ln in lines[:8]:
                found = page.search_for(ln[:80])
                if found:
                    matched_rects.extend(found)

            if not matched_rects and len(clean_piece) >= 6:
                matched_rects = page.search_for(clean_piece[:60])

            bbox = {}
            if matched_rects:
                x0 = min(r.x0 for r in matched_rects) - offset_x
                y0 = min(r.y0 for r in matched_rects) - offset_y
                x1 = max(r.x1 for r in matched_rects) - offset_x
                y1 = max(r.y1 for r in matched_rects) - offset_y

                bbox = {
                    "x0": round(max(0.0, x0), 2),
                    "y0": round(max(0.0, y0), 2),
                    "x1": round(min(page_w, x1), 2),
                    "y1": round(min(page_h, y1), 2),
                    "width": round(page_w, 2),
                    "height": round(page_h, 2),
                }

            chunks_to_embed.append(
                {
                    "page_number": page_num,
                    "content": clean_piece,
                    "bbox": bbox,
                }
            )

    pdf_doc.close()
    return chunks_to_embed


def _embed_all_chunks(texts: list) -> list:
    """Gọi Gemini Embedding theo batch trong thread riêng với timeout rõ ràng."""
    embeddings_model = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=GEMINI_API_KEY,
        task_type="retrieval_document",
        output_dimensionality=1024,
    )
    batch_size = 25
    all_vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        all_vectors.extend(embeddings_model.embed_documents(batch))
    return all_vectors


async def process_upload_job(ctx, doc_id: int, s3_key: str):
    logger.info(f"[Worker] Start processing doc_id={doc_id}, s3_key={s3_key}")
    db = SessionLocal()
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        logger.warning(f"[Worker] doc_id={doc_id} not found in DB.")
        db.close()
        return

    try:
        doc.status = DocumentStatus.PROCESSING
        db.commit()

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = os.path.join(tmpdir, os.path.basename(s3_key))
            logger.info(f"[Worker] Step 1: Reading file from storage for doc_id={doc_id}...")
            minio_obj = get_pdf_stream(s3_key)
            with open(raw_path, "wb") as f:
                for chunk in minio_obj.stream(32 * 1024):
                    f.write(chunk)

            if raw_path.lower().endswith(".docx"):
                logger.info(f"[Worker] Converting DOCX to PDF for doc_id={doc_id}...")
                pdf_path = await asyncio.to_thread(convert_docx_to_pdf, raw_path, tmpdir)
                pdf_s3_key = os.path.splitext(s3_key)[0] + ".pdf"
                with open(pdf_path, "rb") as pf:
                    upload_pdf_bytes(pdf_s3_key, pf.read())
                doc.s3_key = pdf_s3_key
                db.commit()
            else:
                pdf_path = raw_path

            logger.info(f"[Worker] Step 2: Extracting text & bbox for doc_id={doc_id}...")
            chunks_to_embed = await asyncio.to_thread(_extract_chunks_from_pdf, pdf_path)

            if not chunks_to_embed:
                raise ValueError(
                    "Không trích xuất được văn bản từ tài liệu (file có thể là ảnh scan chưa OCR)."
                )

            logger.info(f"[Worker] Step 3: Embedding {len(chunks_to_embed)} chunks for doc_id={doc_id}...")
            texts = [c["content"] for c in chunks_to_embed]
            vectors = await asyncio.wait_for(
                asyncio.to_thread(_embed_all_chunks, texts),
                timeout=60.0,
            )

            logger.info(f"[Worker] Step 4: Saving chunks to PostgreSQL for doc_id={doc_id}...")
            for item, vec in zip(chunks_to_embed, vectors):
                db_chunk = DocumentChunk(
                    document_id=doc.id,
                    page_number=item["page_number"],
                    content=item["content"],
                    bbox=item["bbox"],
                    embedding=vec,
                )
                db.add(db_chunk)

            doc.status = DocumentStatus.READY
            doc.error_message = None
            db.commit()
            logger.info(
                f"[Worker] SUCCESS: Document {doc_id} is READY ({len(chunks_to_embed)} chunks)."
            )

    except Exception as e:
        logger.error(f"[Worker] FAILED doc_id={doc_id}: {str(e)}", exc_info=True)
        db.rollback()
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if doc:
            doc.status = DocumentStatus.FAILED
            doc.error_message = str(e)[:500]
            db.commit()
    finally:
        db.close()


class WorkerSettings:
    functions = [process_upload_job]
    redis_settings = RedisSettings.from_dsn(REDIS_URL)
    job_timeout = 90
    allow_abort_jobs = True