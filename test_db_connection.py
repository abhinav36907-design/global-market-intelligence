"""Optional integration check for a configured PostgreSQL database."""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv
from sqlalchemy import text

# Load the project .env before pytest evaluates the skip condition below.
load_dotenv(Path(__file__).resolve().parent / ".env")


@pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="DATABASE_URL is not configured; database integration test skipped.",
)
def test_database_connection():
    from api.database.connection import engine

    assert engine is not None
    with engine.connect() as connection:
        result = connection.execute(text("SELECT version();"))
        assert result.scalar_one()


if __name__ == "__main__":
    if not os.getenv("DATABASE_URL"):
        print("SKIPPED: Set DATABASE_URL in .env or the environment to run the PostgreSQL check.")
    else:
        test_database_connection()
        print("DATABASE CONNECTION SUCCESSFUL")
