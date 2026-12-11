"""PostgreSQL access: connections and idempotent schema setup (PLAN.md section 6)."""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_settings

# Arbitrary constant used to serialise concurrent init_db() calls (e.g. several API workers).
_INIT_LOCK_ID = 7_351_001


def schema_sql(embed_dim: int) -> str:
    """Return the schema DDL. Every statement is safe to run repeatedly."""
    if embed_dim <= 0:
        raise ValueError("embed_dim must be positive")
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
  id          SERIAL PRIMARY KEY,
  file_name   TEXT NOT NULL,
  sha256      TEXT UNIQUE NOT NULL,
  num_pages   INT NOT NULL,
  created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
  id           SERIAL PRIMARY KEY,
  document_id  INT REFERENCES documents(id) ON DELETE CASCADE,
  page         INT NOT NULL,
  chunk_index  INT NOT NULL,
  content      TEXT NOT NULL,
  embedding    vector({int(embed_dim)}) NOT NULL,
  tsv          tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
  ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id);
"""


@contextmanager
def get_conn(database_url: str | None = None) -> Iterator[psycopg.Connection]:
    """Open a connection with the pgvector type registered.

    Commits when the block exits normally, rolls back on error, and always closes.
    `init_db()` must have run once before, so that the `vector` type exists.
    """
    conn = psycopg.connect(database_url or get_settings().database_url)
    try:
        register_vector(conn)
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(database_url: str | None = None, embed_dim: int | None = None) -> None:
    """Create the extension, tables and indexes if they are missing.

    Raises RuntimeError if the existing `chunks.embedding` column has a different
    dimension than configured (e.g. after switching the embedding model).
    """
    settings = get_settings()
    dim = embed_dim or settings.embed_dim
    with psycopg.connect(database_url or settings.database_url) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_INIT_LOCK_ID,))
        conn.execute(schema_sql(dim))
        existing = existing_embedding_dim(conn)
        if existing is not None and existing != dim:
            raise RuntimeError(
                f"chunks.embedding has dimension {existing}, but EMBED_DIM={dim}. "
                "Re-create the database or set EMBED_DIM to match."
            )


def existing_embedding_dim(conn: psycopg.Connection) -> int | None:
    """Return the dimension of `chunks.embedding`, or None if the column does not exist."""
    row = conn.execute(
        """
        SELECT a.atttypmod
        FROM pg_attribute a
        WHERE a.attrelid = to_regclass('chunks') AND a.attname = 'embedding' AND NOT a.attisdropped
        """
    ).fetchone()
    return int(row[0]) if row else None
