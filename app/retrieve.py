"""Retrieval: vector search, keyword search, RRF fusion and an optional reranker."""

import re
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


# Question and filler words (English + Turkish). The 'simple' text-search config keeps
# every word, so without this list "what are the ..." would dominate keyword matches.
STOPWORDS = frozenset(
    """
    a about above after all also an and any are as at be been being between both but by
    can could did do does doing done during each either else for from had has have having
    he her here hers him his how i if in into is it its just me more most my no nor not
    of on once only or other our ours out over own same she should so some such than that
    the their theirs them then there these they this those through to too under until up
    upon very was we were what when where which while who whom whose why will with would
    you your yours according describe described explain list mention mentioned tell
    acaba ama ancak bana bir biri bu bunlar bunu da daha de diye en gibi göre hangi
    hangisi hem her için ile ilgili ise kaç ki kim mi mı mu mü midir mıdır nasıl ne neden
    nedir nelerdir neler o olan olarak sadece şu ve veya ya yani
    """.split()
)
_TERM = re.compile(r"[^\W_]+")


def keyword_terms(query: str) -> list[str]:
    """Content words of a query: lower-cased, de-duplicated, stopwords and 1-char tokens out."""
    terms = (t for t in _TERM.findall(query.lower()) if t not in STOPWORDS)
    return list(dict.fromkeys(t for t in terms if len(t) > 1 or t.isdigit()))


def keyword_search(query: str, k: int, database_url: str | None = None) -> list[RetrievedChunk]:
    """Top-k chunks by Postgres full-text rank (`ts_rank`), best first.

    Terms are OR-ed rather than AND-ed (`plainto_tsquery`): with AND, a natural question
    rarely matches any chunk because every word would have to appear. `ts_rank` still
    puts chunks that match more terms first.
    """
    terms = keyword_terms(query)
    if not terms:
        return []
    # Terms contain only letters/digits, so quoting them is enough to make the query safe.
    tsquery = " | ".join(f"'{t}'" for t in terms)
    sql = (
        _SELECT_CHUNK.format(score="ts_rank(c.tsv, q.query) AS rank")
        + ", to_tsquery('simple', %(tsq)s) AS q(query)"
        + " WHERE c.tsv @@ q.query ORDER BY rank DESC, c.id LIMIT %(k)s"
    )
    with get_conn(database_url) as conn:
        rows = conn.execute(sql, {"tsq": tsquery, "k": k}).fetchall()
    return [RetrievedChunk(*row[:6], keyword_score=float(row[6])) for row in rows]
