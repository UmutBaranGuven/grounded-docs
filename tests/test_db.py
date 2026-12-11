"""Tests for app.db.

Unit tests run without Postgres; integration tests need `docker compose up -d db`.
"""

from unittest.mock import MagicMock, patch

import pytest
from pgvector import Vector

from app import db

# --- unit tests (no database) ---


def test_schema_sql_uses_configured_dim_and_is_idempotent() -> None:
    ddl = db.schema_sql(768)
    assert "vector(768)" in ddl
    assert "CREATE EXTENSION IF NOT EXISTS vector" in ddl
    assert ddl.count("CREATE TABLE IF NOT EXISTS") == 2
    assert ddl.count("CREATE INDEX IF NOT EXISTS") == 3
    assert "to_tsvector('simple', content)" in ddl


def test_schema_sql_rejects_bad_dim() -> None:
    with pytest.raises(ValueError):
        db.schema_sql(0)


def test_get_conn_commits_and_closes() -> None:
    fake = MagicMock()
    with (
        patch("app.db.psycopg.connect", return_value=fake) as connect,
        patch("app.db.register_vector") as register,
        db.get_conn("postgresql://u:p@h/d") as conn,
    ):
        assert conn is fake
    connect.assert_called_once_with("postgresql://u:p@h/d")
    register.assert_called_once_with(fake)
    fake.commit.assert_called_once()
    fake.rollback.assert_not_called()
    fake.close.assert_called_once()


def test_get_conn_rolls_back_on_error() -> None:
    fake = MagicMock()
    with (
        patch("app.db.psycopg.connect", return_value=fake),
        patch("app.db.register_vector"),
        pytest.raises(RuntimeError),
        db.get_conn("postgresql://u:p@h/d"),
    ):
        raise RuntimeError("boom")
    fake.rollback.assert_called_once()
    fake.commit.assert_not_called()
    fake.close.assert_called_once()


# --- integration tests (real Postgres) ---


def _table_names(url: str) -> set[str]:
    with db.get_conn(url) as conn:
        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        ).fetchall()
    return {r[0] for r in rows}


@pytest.mark.integration
def test_init_db_twice_is_idempotent(test_database_url: str) -> None:
    db.init_db(test_database_url, embed_dim=1024)
    db.init_db(test_database_url, embed_dim=1024)

    assert {"documents", "chunks"} <= _table_names(test_database_url)
    with db.get_conn(test_database_url) as conn:
        assert db.existing_embedding_dim(conn) == 1024


@pytest.mark.integration
def test_insert_generates_tsv_and_cascades(test_database_url: str) -> None:
    db.init_db(test_database_url, embed_dim=3)

    with db.get_conn(test_database_url) as conn:
        doc_id = conn.execute(
            "INSERT INTO documents (file_name, sha256, num_pages) VALUES (%s, %s, %s) RETURNING id",
            ("a.pdf", "abc", 1),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO chunks (document_id, page, chunk_index, content, embedding) "
            "VALUES (%s, 1, 0, %s, %s)",
            (doc_id, "Grounded answers cite pages", Vector([0.1, 0.2, 0.3])),
        )
        hit = conn.execute(
            "SELECT count(*) FROM chunks WHERE tsv @@ plainto_tsquery('simple', 'cite')"
        ).fetchone()[0]
        assert hit == 1

        conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0


@pytest.mark.integration
def test_init_db_detects_dimension_mismatch(test_database_url: str) -> None:
    db.init_db(test_database_url, embed_dim=1024)
    with pytest.raises(RuntimeError, match="EMBED_DIM"):
        db.init_db(test_database_url, embed_dim=768)
