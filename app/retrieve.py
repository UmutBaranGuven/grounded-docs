"""Retrieval: vector search, keyword search, RRF fusion and an optional reranker."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

from pgvector import Vector

from app.config import Settings, get_settings
from app.db import get_conn
from app.embeddings import embed

EmbedFn = Callable[[Sequence[str]], list[list[float]]]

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


# --- hybrid retrieval ---


@dataclass(frozen=True)
class RetrievalResult:
    """Fused top-k chunks plus the best raw cosine similarity, used by the abstain gate."""

    chunks: list[RetrievedChunk] = field(default_factory=list)
    best_cosine: float = 0.0


def rrf_fuse(rank_lists: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank(d)), rank 1-based.

    Returns (id, score) best first. Ties keep the order of first appearance, scanning the
    lists in the order given (so the first list wins ties).
    """
    scores: dict[int, float] = {}
    for ranked in rank_lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    first_seen = {item: i for i, item in enumerate(dict.fromkeys(x for r in rank_lists for x in r))}
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def hybrid(
    query: str,
    k: int | None = None,
    *,
    settings: Settings | None = None,
    database_url: str | None = None,
    embed_fn: EmbedFn | None = None,
) -> RetrievalResult:
    """Vector top-N + keyword top-N, fused with RRF, optionally reranked, cut to top-k.

    `best_cosine` is the similarity of the best vector hit, even if fusion or reranking
    pushed that chunk out of the returned top-k.
    """
    settings = settings or get_settings()
    k = k or settings.top_k
    n = settings.retrieve_candidates
    query_emb = (embed_fn or (lambda texts: embed(texts, settings=settings)))([query])[0]

    vector_hits = vector_search(query_emb, n, database_url)
    keyword_hits = keyword_search(query, n, database_url)

    by_id = {c.chunk_id: c for c in vector_hits}
    for c in keyword_hits:
        prev = by_id.get(c.chunk_id)
        by_id[c.chunk_id] = replace(prev, keyword_score=c.keyword_score) if prev else c

    fused = rrf_fuse(
        [[c.chunk_id for c in vector_hits], [c.chunk_id for c in keyword_hits]], settings.rrf_k
    )
    ranked = [replace(by_id[chunk_id], rrf_score=score) for chunk_id, score in fused]
    if settings.use_reranker:
        ranked = rerank(query, ranked[: settings.rerank_candidates], settings)
    best_cosine = vector_hits[0].cosine if vector_hits else 0.0
    return RetrievalResult(chunks=ranked[:k], best_cosine=best_cosine or 0.0)


# --- optional cross-encoder reranker ---


@lru_cache(maxsize=2)
def _load_reranker(model_name: str) -> Any:
    """Load the cross-encoder once per process (first call downloads it if needed)."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "USE_RERANKER=true needs sentence-transformers. Install it with: uv sync --extra ml"
        ) from exc
    return CrossEncoder(model_name)


def rerank(query: str, chunks: list[RetrievedChunk], settings: Settings) -> list[RetrievedChunk]:
    """Re-order chunks by cross-encoder relevance to the query, best first.

    Ties keep the incoming (RRF) order because Python's sort is stable.
    """
    if not chunks:
        return []
    model = _load_reranker(settings.reranker_model)
    scores = model.predict([(query, c.content) for c in chunks])
    scored = [replace(c, rerank_score=float(s)) for c, s in zip(chunks, scores, strict=True)]
    return sorted(scored, key=lambda c: -(c.rerank_score or 0.0))
