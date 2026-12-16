"""Database configuration and request-scoped SQLAlchemy sessions."""

import os

from dotenv import load_dotenv
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

# Resolve the project-root .env independently of the process working directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

DATABASE_URL = os.getenv("DATABASE_URL")

# Neon and many hosted PostgreSQL providers supply the generic postgres:// or
# postgresql:// scheme. The API image installs psycopg v3, so select it explicitly.
if DATABASE_URL and DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg://", 1)
elif DATABASE_URL and DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)

engine = (
    create_engine(DATABASE_URL, pool_pre_ping=True, echo=False)
    if DATABASE_URL
    else None
)

SessionLocal = (
    sessionmaker(autocommit=False, autoflush=False, bind=engine)
    if engine is not None
    else None
)

Base = declarative_base()


def get_db():
    """Yield a database session or return a clear 503 when not configured."""
    if SessionLocal is None:
        raise HTTPException(
            status_code=503,
            detail="Database is not configured. Set DATABASE_URL to enable database-backed endpoints.",
        )

    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
