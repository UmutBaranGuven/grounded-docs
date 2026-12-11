"""Retrieval: vector search, keyword search, RRF fusion and an optional reranker."""

from dataclasses import dataclass

from pgvector import Vector

from app.db import get_conn

_SELECT_CHUNK = """
    SELECT c.id, c.document_id, d.file_name, c.page, c.chunk_index, c.content, {score}
    FROM chunks c JOIN documents d ON d.id = c.document_id
"""


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk plus the scores it collected on the way through retrieval."""

    chunk_id: int
    document_id: int
    file_name: str
    page: int
    chunk_index: int
    content: str
    cosine: float | None = None  # cosine similarity to the query (vector hits)
    keyword_score: float | None = None  # ts_rank (keyword hits)
    rrf_score: float = 0.0
    rerank_score: float | None = None


def vector_search(
    query_emb: list[float], k: int, database_url: str | None = None
) -> list[RetrievedChunk]:
    """Top-k chunks by cosine similarity (`1 - cosine distance`), best first."""
    sql = (
        _SELECT_CHUNK.format(score="1 - (c.embedding <=> %(q)s) AS cosine")
        + " ORDER BY c.embedding <=> %(q)s LIMIT %(k)s"
    )
    with get_conn(database_url) as conn:
        rows = conn.execute(sql, {"q": Vector(query_emb), "k": k}).fetchall()
    return [RetrievedChunk(*row[:6], cosine=float(row[6])) for row in rows]
