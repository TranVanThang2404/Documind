import os
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from dotenv import load_dotenv

load_dotenv()

raw_db_url = os.getenv(
    "DATABASE_URL", "postgresql://postgres:postgres@db:5432/documind"
)
# Ép dùng driver psycopg2 bất kể .env viết postgresql:// hay postgresql+psycopg://
if "://" in raw_db_url:
    _, rest = raw_db_url.split("://", 1)
    SQLALCHEMY_DATABASE_URL = f"postgresql+psycopg2://{rest}"
else:
    SQLALCHEMY_DATABASE_URL = raw_db_url

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()