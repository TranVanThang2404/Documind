import os
import re
import subprocess
import tempfile
import logging
import fitz  # PyMuPDF
import pymupdf4llm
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


def _clean_markdown_for_bbox(line: str) -> str:
    """Loại bỏ ký tự định dạng Markdown (#, *, |) để khớp chính xác tọa độ gốc trên trang PDF."""
    cleaned = re.sub(r"^[#>*\-\s|]+", "", line)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "").strip()
    return cleaned


async def process_upload_job(ctx, doc_id: int, s3_key: str):
    db = SessionLocal()
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        db.close()
        return

    try:
        doc.status = DocumentStatus.PROCESSING
        db.commit()

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = os.path.join(tmpdir, os.path.basename(s3_key))
            minio_obj = get_pdf_stream(s3_key)
            with open(raw_path, "wb") as f:
                for chunk in minio_obj.stream(32 * 1024):
                    f.write(chunk)

            # Nếu là file .docx -> convert sang .pdf và đẩy bản PDF lên Storage
            if raw_path.lower().endswith(".docx"):
                logger.info(f"Converting DOCX to PDF for doc_id={doc_id}...")
                pdf_path = convert_docx_to_pdf(raw_path, tmpdir)
                pdf_s3_key = os.path.splitext(s3_key)[0] + ".pdf"
                with open(pdf_path, "rb") as pf:
                    upload_pdf_bytes(pdf_s3_key, pf.read())
                doc.s3_key = pdf_s3_key
                db.commit()
            else:
                pdf_path = raw_path

            # Trích xuất Markdown giữ cấu trúc bảng biểu & công thức toán bằng PyMuPDF4LLM
            md_pages = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
            pdf_doc = fitz.open(pdf_path)

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=150,
                separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
            )

            chunks_to_embed = []
            for p_data in md_pages:
                page_idx = p_data["metadata"]["page"]
                page_num = page_idx + 1
                if page_idx >= len(pdf_doc):
                    continue

                page = pdf_doc[page_idx]
                page_text = p_data.get("text", "").replace("\x00", "").strip()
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
                        _clean_markdown_for_bbox(ln)
                        for ln in clean_piece.splitlines()
                        if len(_clean_markdown_for_bbox(ln)) >= 6
                    ]
                    matched_rects = []
                    for ln in lines[:10]:
                        found = page.search_for(ln[:80])
                        if found:
                            matched_rects.extend(found)

                    if not matched_rects and len(clean_piece) >= 6:
                        fallback_str = _clean_markdown_for_bbox(clean_piece)[:60]
                        if len(fallback_str) >= 6:
                            matched_rects = page.search_for(fallback_str)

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

            if not chunks_to_embed:
                raise ValueError(
                    "Không trích xuất được văn bản từ tài liệu (file có thể là ảnh scan chưa OCR)."
                )

            embeddings_model = GoogleGenerativeAIEmbeddings(
                model=EMBEDDING_MODEL,
                google_api_key=GEMINI_API_KEY,
                task_type="retrieval_document",
                output_dimensionality=1024,
            )

            # Embed theo batch 25 chunks để tránh nghẽn hoặc vượt giới hạn request
            batch_size = 25
            all_vectors = []
            for i in range(0, len(chunks_to_embed), batch_size):
                batch_texts = [c["content"] for c in chunks_to_embed[i : i + batch_size]]
                all_vectors.extend(embeddings_model.embed_documents(batch_texts))

            for item, vec in zip(chunks_to_embed, all_vectors):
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
                f"Document {doc_id} processed successfully ({len(chunks_to_embed)} chunks)."
            )

    except Exception as e:
        logger.error(f"Failed to process document {doc_id}: {str(e)}")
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