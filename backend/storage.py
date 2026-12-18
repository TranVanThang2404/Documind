import io
import os
import shutil
import logging
import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)

# Đọc và tự động xóa khoảng trắng thừa cho tất cả biến cấu hình
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "").strip().rstrip("/")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "").strip()
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "").strip()
MINIO_BUCKET = (
    os.getenv("MINIO_BUCKET")
    or os.getenv("MINIO_BUCKET_NAME")
    or "documind-files"
).strip()
MINIO_REGION = os.getenv("MINIO_REGION", "ap-southeast-1").strip()
LOCAL_STORAGE_DIR = os.getenv("LOCAL_STORAGE_DIR", "/app/uploads")

s3_client = None
if MINIO_ENDPOINT and MINIO_ACCESS_KEY and MINIO_SECRET_KEY:
    endpoint_url = MINIO_ENDPOINT
    if not endpoint_url.startswith(("http://", "https://")):
        secure = os.getenv("MINIO_SECURE", "true").lower() == "true"
        scheme = "https" if secure else "http"
        endpoint_url = f"{scheme}://{endpoint_url}"

    s3_client = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=MINIO_ACCESS_KEY,
        aws_secret_access_key=MINIO_SECRET_KEY,
        region_name=MINIO_REGION,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )
    logger.info(
        f"[Storage] Connected to S3 endpoint: {endpoint_url} | region: {MINIO_REGION} | bucket: {MINIO_BUCKET}"
    )
else:
    logger.warning("[Storage] S3 env vars not set. Falling back to local ephemeral storage.")


class StreamWrapper:
    """Bọc StreamingBody của boto3 hoặc file local để có cùng phương thức .stream() như MinIO cũ."""

    def __init__(self, raw_stream, is_local: bool = False):
        self._raw = raw_stream
        self._is_local = is_local

    def stream(self, amt: int = 32 * 1024):
        try:
            while True:
                data = self._raw.read(amt)
                if not data:
                    break
                yield data
        finally:
            self.close()

    def read(self, amt: int = -1):
        return self._raw.read(amt)

    def close(self):
        try:
            self._raw.close()
        except Exception:
            pass

    def release_conn(self):
        self.close()


def _get_local_path(s3_key: str) -> str:
    safe_rel = s3_key.lstrip("/").replace("..", "")
    full_path = os.path.join(LOCAL_STORAGE_DIR, safe_rel)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    return full_path


def ensure_bucket_exists():
    if s3_client:
        try:
            s3_client.head_bucket(Bucket=MINIO_BUCKET)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code in ("404", "NoSuchBucket"):
                try:
                    s3_client.create_bucket(Bucket=MINIO_BUCKET)
                except Exception as create_err:
                    logger.warning(f"[Storage] Bucket auto-create skipped: {create_err}")
    else:
        os.makedirs(LOCAL_STORAGE_DIR, exist_ok=True)


def upload_pdf_bytes(s3_key: str, data: bytes, content_type: str = "application/pdf"):
    if s3_client:
        s3_client.put_object(
            Bucket=MINIO_BUCKET,
            Key=s3_key,
            Body=data,
            ContentType=content_type,
        )
    else:
        path = _get_local_path(s3_key)
        with open(path, "wb") as f:
            f.write(data)


def download_pdf_to_temp(s3_key: str, local_path: str):
    if s3_client:
        s3_client.download_file(MINIO_BUCKET, s3_key, local_path)
    else:
        src_path = _get_local_path(s3_key)
        shutil.copyfile(src_path, local_path)


def get_pdf_stream(s3_key: str):
    if s3_client:
        obj = s3_client.get_object(Bucket=MINIO_BUCKET, Key=s3_key)
        return StreamWrapper(obj["Body"], is_local=False)
    path = _get_local_path(s3_key)
    return StreamWrapper(open(path, "rb"), is_local=True)


def delete_pdf_object(s3_key: str):
    try:
        if s3_client:
            s3_client.delete_object(Bucket=MINIO_BUCKET, Key=s3_key)
        else:
            path = _get_local_path(s3_key)
            if os.path.exists(path):
                os.remove(path)
    except Exception:
        pass