import io
import os
import shutil
from minio import Minio

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "").strip()
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin123")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "documind-pdfs")
LOCAL_STORAGE_DIR = os.getenv("LOCAL_STORAGE_DIR", "/app/uploads")

minio_client = None
if MINIO_ENDPOINT:
    minio_client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=False,
    )


class LocalFileStream:
    """Giả lập object trả về của MinIO với phương thức .stream() và .read()."""

    def __init__(self, file_path: str):
        self._f = open(file_path, "rb")

    def stream(self, amt: int = 32 * 1024):
        try:
            while True:
                data = self._f.read(amt)
                if not data:
                    break
                yield data
        finally:
            self._f.close()

    def read(self, amt: int = -1):
        return self._f.read(amt)

    def close(self):
        self._f.close()

    def release_conn(self):
        self._f.close()


def _get_local_path(s3_key: str) -> str:
    safe_rel = s3_key.lstrip("/").replace("..", "")
    full_path = os.path.join(LOCAL_STORAGE_DIR, safe_rel)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    return full_path


def ensure_bucket_exists():
    if minio_client:
        if not minio_client.bucket_exists(MINIO_BUCKET):
            minio_client.make_bucket(MINIO_BUCKET)
    else:
        os.makedirs(LOCAL_STORAGE_DIR, exist_ok=True)


def upload_pdf_bytes(s3_key: str, data: bytes, content_type: str = "application/pdf"):
    ensure_bucket_exists()
    if minio_client:
        minio_client.put_object(
            MINIO_BUCKET,
            s3_key,
            io.BytesIO(data),
            length=len(data),
            content_type=content_type,
        )
    else:
        path = _get_local_path(s3_key)
        with open(path, "wb") as f:
            f.write(data)


def download_pdf_to_temp(s3_key: str, local_path: str):
    ensure_bucket_exists()
    if minio_client:
        minio_client.fget_object(MINIO_BUCKET, s3_key, local_path)
    else:
        src_path = _get_local_path(s3_key)
        shutil.copyfile(src_path, local_path)


def get_pdf_stream(s3_key: str):
    ensure_bucket_exists()
    if minio_client:
        return minio_client.get_object(MINIO_BUCKET, s3_key)
    path = _get_local_path(s3_key)
    return LocalFileStream(path)


def delete_pdf_object(s3_key: str):
    try:
        if minio_client:
            minio_client.remove_object(MINIO_BUCKET, s3_key)
        else:
            path = _get_local_path(s3_key)
            if os.path.exists(path):
                os.remove(path)
    except Exception:
        pass