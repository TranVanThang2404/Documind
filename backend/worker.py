import os
import re
import base64
import asyncio
import subprocess
import tempfile
import logging
import pymupdf  # PyMuPDF
from arq.connections import RedisSettings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage

from database import SessionLocal
from models import Document, DocumentChunk, DocumentStatus
from storage import get_pdf_stream, upload_pdf_bytes

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
OCR_MODEL = os.getenv("MAIN_MODEL", "gemini-3.5-flash-lite")
OCR_FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-3.5-flash")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

# Giới hạn tối đa số trang chạy Vision OCR cho 1 file để bảo vệ quota & thời gian xử lý trên Free Tier
MAX_OCR_PAGES = int(os.getenv("MAX_OCR_PAGES", "15"))

_primary_ocr_llm = ChatGoogleGenerativeAI(
    model=OCR_MODEL,
    api_key=GEMINI_API_KEY,
    temperature=0.0,
    max_retries=3,
)

_fallback_ocr_llm = ChatGoogleGenerativeAI(
    model=OCR_FALLBACK_MODEL,
    api_key=GEMINI_API_KEY,
    temperature=0.0,
    max_retries=2,
)


def _extract_llm_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item["text"] if isinstance(item, dict) and "text" in item else str(item)
            for item in content
        )
    return str(content)


def _ocr_page_with_gemini_vision(page: pymupdf.Page, page_num: int) -> str:
    """
    Render trang PDF scan/ảnh sang PNG (150 DPI - tối ưu RAM) và trích xuất văn bản,
    bảng biểu, công thức toán học (LaTeX) bằng Gemini Vision Multimodal.
    """
    pix = page.get_pixmap(dpi=150, alpha=False)
    img_b64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")

    prompt = (
        "Hãy trích xuất TOÀN BỘ nội dung văn bản, bảng biểu và công thức toán học trong ảnh trang tài liệu này sang định dạng Markdown chuẩn.\n"
        "QUY TẮC:\n"
        "1. Giữ nguyên cấu trúc tiêu đề, số thứ tự câu hỏi, các phương án A, B, C, D và bảng biểu (dùng bảng Markdown `|...|`).\n"
        "2. Chuyển các công thức toán học, ký hiệu vectơ, phân số, căn thức sang ký hiệu rõ ràng, dễ đọc.\n"
        "3. Nếu trang có biểu đồ hoặc hình vẽ hình học kèm dữ kiện số/góc, hãy mô tả ngắn gọn các dữ kiện trên hình.\n"
        "4. Chỉ trả về nội dung đã trích xuất, không thêm lời bình luận hay giải thích."
    )

    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            },
        ]
    )

    try:
        res = _primary_ocr_llm.invoke([message])
        return _extract_llm_text(res.content).replace("\x00", "").strip()
    except Exception as e:
        logger.warning(f"[Worker OCR] Primary model failed on page {page_num}: {e}. Retrying with {OCR_FALLBACK_MODEL}...")
        res = _fallback_ocr_llm.invoke([message])
        return _extract_llm_text(res.content).replace("\x00", "").strip()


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


def _extract_chunks_from_pdf(pdf_path: str) -> tuple[list, int]:
    """
    Hybrid PDF Extraction:
    - Ưu tiên trích xuất native text layer + tọa độ bounding box (nhanh < 0.2s).
    - Tự động kích hoạt Gemini Vision OCR cho các trang scan/ảnh có text layer < 30 ký tự.
    """
    pdf_doc = pymupdf.open(pdf_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )

    chunks_to_embed = []
    ocr_pages_count = 0

    for page_idx in range(len(pdf_doc)):
        page = pdf_doc[page_idx]
        page_num = page_idx + 1
        native_text = page.get_text("text").replace("\x00", "").strip()
        is_scanned_page = False

        # Nếu trang không có text layer (PDF scan) hoặc quá ít chữ (< 30 ký tự) -> kích hoạt Vision OCR
        if len(native_text) < 30:
            has_images = len(page.get_images()) > 0
            if (has_images or len(native_text) == 0) and ocr_pages_count < MAX_OCR_PAGES:
                logger.info(f"[Worker OCR] Page {page_num} has low text ({len(native_text)} chars). Running Gemini Vision OCR...")
                try:
                    page_text = _ocr_page_with_gemini_vision(page, page_num)
                    is_scanned_page = True
                    ocr_pages_count += 1
                except Exception as ocr_err:
                    logger.error(f"[Worker OCR] Failed on page {page_num}: {ocr_err}")
                    page_text = native_text
            else:
                page_text = native_text
        else:
            page_text = native_text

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

            bbox = {}
            if is_scanned_page:
                # Trang scan không có text layer gốc -> highlight vùng nội dung chính của trang trên PDF Viewer
                bbox = {
                    "x0": round(page_w * 0.06, 2),
                    "y0": round(page_h * 0.08, 2),
                    "x1": round(page_w * 0.94, 2),
                    "y1": round(page_h * 0.92, 2),
                    "width": round(page_w, 2),
                    "height": round(page_h, 2),
                }
            else:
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
    return chunks_to_embed, ocr_pages_count


def _embed_all_chunks(texts: list) -> list:
    """Gọi Gemini Embedding theo batch trong thread riêng."""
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

            logger.info(f"[Worker] Step 2: Hybrid PDF parsing (Native + Vision OCR fallback) for doc_id={doc_id}...")
            chunks_to_embed, ocr_pages = await asyncio.wait_for(
                asyncio.to_thread(_extract_chunks_from_pdf, pdf_path),
                timeout=110.0,
            )

            if not chunks_to_embed:
                raise ValueError(
                    "Không trích xuất được nội dung từ tài liệu ngay cả sau khi chạy Vision OCR."
                )

            logger.info(
                f"[Worker] Step 3: Embedding {len(chunks_to_embed)} chunks (Vision OCR pages: {ocr_pages}) for doc_id={doc_id}..."
            )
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
                f"[Worker] SUCCESS: Document {doc_id} is READY ({len(chunks_to_embed)} chunks, {ocr_pages} OCR pages)."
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
    job_timeout = 180
    allow_abort_jobs = True