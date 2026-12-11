"""Tests for app.retrieve."""

import sys
from pathlib import Path

import pytest
from pgvector import Vector

from app import db, retrieve
from app.config import Settings
from app.ingest import extract_pages
from app.retrieve import (
    RetrievedChunk,
    hybrid,
    keyword_search,
    keyword_terms,
    rerank,
    rrf_fuse,
    vector_search,
)

DIM = 3

# (file, page, content, embedding) - hand-made vectors so similarity order is known
SEED = [
    ("a.pdf", 1, "The AI RMF Core has four functions: govern, map, measure and manage.", [1, 0, 0]),
    ("a.pdf", 2, "Risk tolerance differs between organizations.", [0.8, 0.6, 0]),
    ("b.pdf", 1, "Ragas measures faithfulness and answer relevance.", [0.6, 0.8, 0]),
    ("b.pdf", 3, "Self-reflection tokens decide when to retrieve.", [0, 0, 1]),
]


@pytest.fixture
def seeded_db(test_database_url: str) -> str:
    """Throwaway DB with SEED rows; returns its URL."""
    db.init_db(test_database_url, embed_dim=DIM)
    with db.get_conn(test_database_url) as conn:
        doc_ids: dict[str, int] = {}
        for i, (file_name, page, content, emb) in enumerate(SEED):
            if file_name not in doc_ids:
                doc_ids[file_name] = conn.execute(
                    "INSERT INTO documents (file_name, sha256, num_pages) "
                    "VALUES (%s, %s, 3) RETURNING id",
                    (file_name, file_name),
                ).fetchone()[0]
            conn.execute(
                "INSERT INTO chunks (document_id, page, chunk_index, content, embedding) "
                "VALUES (%s, %s, %s, %s, %s)",
                (doc_ids[file_name], page, i, content, Vector(emb)),
            )
    return test_database_url


@pytest.mark.integration
def test_vector_search_orders_by_cosine(seeded_db: str) -> None:
    hits = vector_search([1.0, 0.0, 0.0], k=3, database_url=seeded_db)

    assert [(h.file_name, h.page) for h in hits] == [("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 1)]
    assert hits[0].cosine == pytest.approx(1.0)
    assert hits[1].cosine == pytest.approx(0.8)
    assert hits[2].cosine == pytest.approx(0.6)
    assert "four functions" in hits[0].content


@pytest.mark.integration
def test_vector_search_respects_k(seeded_db: str) -> None:
    assert len(vector_search([0.0, 1.0, 0.0], k=1, database_url=seeded_db)) == 1


# --- keyword search ---


def test_keyword_terms_drops_stopwords_and_punctuation() -> None:
    assert keyword_terms("What are the four functions of the AI RMF core?") == [
        "four",
        "functions",
        "ai",
        "rmf",
        "core",
    ]


def test_keyword_terms_turkish_and_hyphens() -> None:
    assert keyword_terms("Self-RAG reflection tokens nelerdir?") == [
        "self",
        "rag",
        "reflection",
        "tokens",
    ]


def test_keyword_terms_cannot_inject_tsquery_syntax() -> None:
    assert keyword_terms("risk' | !map & (govern) <-> core:*") == ["risk", "map", "govern", "core"]


def test_keyword_terms_only_stopwords() -> None:
    assert keyword_terms("What is it?") == []


@pytest.mark.integration
def test_keyword_search_ranks_matching_chunk_first(seeded_db: str) -> None:
    hits = keyword_search(
        "What are the four functions of the RMF core?", k=5, database_url=seeded_db
    )

    assert (hits[0].file_name, hits[0].page) == ("a.pdf", 1)
    assert hits[0].keyword_score > 0
    assert hits[0].cosine is None


@pytest.mark.integration
def test_keyword_search_matches_any_term(seeded_db: str) -> None:
    hits = keyword_search("Ragas faithfulness nedir?", k=5, database_url=seeded_db)

    assert [(h.file_name, h.page) for h in hits] == [("b.pdf", 1)]


@pytest.mark.integration
def test_keyword_search_no_terms_returns_nothing(seeded_db: str) -> None:
    assert keyword_search("What is it?", k=5, database_url=seeded_db) == []


# --- RRF ---


def test_rrf_scores_match_formula() -> None:
    fused = dict(rrf_fuse([[10, 20, 30], [30, 10]], k=60))

    assert fused[10] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[20] == pytest.approx(1 / 62)
    assert fused[30] == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_rewards_agreement_between_lists() -> None:
    # 7 is only 3rd in both lists but beats items that top a single list
    order = [item for item, _ in rrf_fuse([[1, 2, 7], [3, 4, 7]], k=60)]
    assert order[0] == 7


def test_rrf_ties_prefer_first_list() -> None:
    order = [item for item, _ in rrf_fuse([[1], [2]], k=60)]
    assert order == [1, 2]


def test_rrf_empty() -> None:
    assert rrf_fuse([[], []]) == []


# --- hybrid (search functions mocked) ---


def _chunk(chunk_id: int, **scores) -> RetrievedChunk:
    return RetrievedChunk(chunk_id, 1, "x.pdf", chunk_id, 0, f"text {chunk_id}", **scores)


def test_hybrid_fuses_merges_scores_and_cuts_to_k(monkeypatch: pytest.MonkeyPatch) -> None:
    vec = [_chunk(1, cosine=0.9), _chunk(2, cosine=0.8), _chunk(3, cosine=0.7)]
    kw = [_chunk(3, keyword_score=0.5), _chunk(4, keyword_score=0.4)]
    monkeypatch.setattr("app.retrieve.vector_search", lambda emb, n, url: vec)
    monkeypatch.setattr("app.retrieve.keyword_search", lambda q, n, url: kw)
    settings = Settings(_env_file=None)

    result = hybrid("q", k=2, settings=settings, embed_fn=lambda texts: [[0.0]])

    assert [c.chunk_id for c in result.chunks] == [3, 1]  # 3 is in both lists
    top = result.chunks[0]
    assert top.cosine == 0.7 and top.keyword_score == 0.5
    assert top.rrf_score == pytest.approx(1 / 63 + 1 / 61)
    assert result.best_cosine == 0.9


def test_hybrid_best_cosine_survives_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    vec = [_chunk(1, cosine=0.6)]
    kw = [_chunk(5, keyword_score=0.9), _chunk(6, keyword_score=0.8)]
    monkeypatch.setattr("app.retrieve.vector_search", lambda emb, n, url: vec)
    monkeypatch.setattr("app.retrieve.keyword_search", lambda q, n, url: kw)

    result = hybrid("q", k=1, settings=Settings(_env_file=None), embed_fn=lambda t: [[0.0]])

    assert len(result.chunks) == 1
    assert result.best_cosine == 0.6


def test_hybrid_empty_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.retrieve.vector_search", lambda emb, n, url: [])
    monkeypatch.setattr("app.retrieve.keyword_search", lambda q, n, url: [])

    result = hybrid("q", settings=Settings(_env_file=None), embed_fn=lambda t: [[0.0]])

    assert result.chunks == [] and result.best_cosine == 0.0


# --- hybrid on a real sample PDF (Postgres + Ollama) ---

RAGAS_PDF = Path(__file__).resolve().parent.parent / "data" / "samples" / "ragas_2309.15217.pdf"


@pytest.mark.integration
def test_hybrid_finds_page_of_copied_passage(test_database_url: str) -> None:
    from app.embeddings import EmbeddingError
    from app.index import add_document

    settings = Settings(_env_file=None)
    db.init_db(test_database_url, embed_dim=settings.embed_dim)
    try:
        add_document(RAGAS_PDF, database_url=test_database_url, settings=settings)
    except EmbeddingError as exc:
        pytest.skip(str(exc))

    pages = {p.page: p.text for p in extract_pages(RAGAS_PDF)}
    # Body pages only: page 6+ is the reference list, where names carry little meaning.
    for page in (2, 3, 4, 5):
        words = pages[page].split()
        question = " ".join(words[40:70])  # a passage copied from the middle of the page

        result = hybrid(question, k=5, settings=settings, database_url=test_database_url)

        top3 = [c.page for c in result.chunks[:3]]
        assert page in top3, f"page {page} not in top 3 {top3} for: {question!r}"


# --- reranker (model mocked) ---


class FakeCrossEncoder:
    """Scores a pair by how often 'apple' appears in the passage."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls += 1
        return [float(passage.count("apple")) for _, passage in pairs]


def test_rerank_reorders_by_model_score(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCrossEncoder()
    monkeypatch.setattr("app.retrieve._load_reranker", lambda name: fake)
    chunks = [
        RetrievedChunk(1, 1, "x.pdf", 1, 0, "pear"),
        RetrievedChunk(2, 1, "x.pdf", 2, 1, "apple apple"),
        RetrievedChunk(3, 1, "x.pdf", 3, 2, "apple"),
    ]

    ranked = rerank("which fruit?", chunks, Settings(_env_file=None))

    assert [c.chunk_id for c in ranked] == [2, 3, 1]
    assert [c.rerank_score for c in ranked] == [2.0, 1.0, 0.0]


def test_hybrid_uses_reranker_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCrossEncoder()
    monkeypatch.setattr("app.retrieve._load_reranker", lambda name: fake)
    vec = [_chunk(1, cosine=0.9), RetrievedChunk(2, 1, "x.pdf", 2, 0, "apple", cosine=0.8)]
    monkeypatch.setattr("app.retrieve.vector_search", lambda emb, n, url: vec)
    monkeypatch.setattr("app.retrieve.keyword_search", lambda q, n, url: [])
    settings = Settings(_env_file=None, use_reranker=True)

    result = hybrid("q", k=2, settings=settings, embed_fn=lambda t: [[0.0]])

    assert [c.chunk_id for c in result.chunks] == [2, 1]
    assert fake.calls == 1
    assert result.best_cosine == 0.9


def test_reranker_sees_candidates_beyond_one_search_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """With 2 candidates per search, fusion yields 4; all of them reach the reranker."""
    seen: list[int] = []

    class Recorder(FakeCrossEncoder):
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            seen.append(len(pairs))
            return super().predict(pairs)

    monkeypatch.setattr("app.retrieve._load_reranker", lambda name: Recorder())
    vec = [_chunk(1, cosine=0.9), _chunk(2, cosine=0.8)]
    kw = [RetrievedChunk(3, 1, "x.pdf", 3, 0, "pear"), RetrievedChunk(4, 1, "x.pdf", 4, 0, "apple")]
    monkeypatch.setattr("app.retrieve.vector_search", lambda emb, n, url: vec)
    monkeypatch.setattr("app.retrieve.keyword_search", lambda q, n, url: kw)
    settings = Settings(_env_file=None, use_reranker=True, retrieve_candidates=2)

    result = hybrid("q", k=1, settings=settings, embed_fn=lambda t: [[0.0]])

    assert seen == [4]
    assert result.chunks[0].chunk_id == 4  # last in fusion order, first after reranking

    capped = Settings(_env_file=None, use_reranker=True, retrieve_candidates=2, rerank_candidates=3)
    seen.clear()
    hybrid("q", k=1, settings=capped, embed_fn=lambda t: [[0.0]])
    assert seen == [3]


def test_reranker_flag_off_loads_no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_load(name: str) -> None:
        raise AssertionError("reranker model loaded while USE_RERANKER=false")

    monkeypatch.setattr("app.retrieve._load_reranker", must_not_load)
    monkeypatch.setattr("app.retrieve.vector_search", lambda emb, n, url: [_chunk(1, cosine=0.5)])
    monkeypatch.setattr("app.retrieve.keyword_search", lambda q, n, url: [])

    result = hybrid("q", settings=Settings(_env_file=None), embed_fn=lambda t: [[0.0]])

    assert [c.chunk_id for c in result.chunks] == [1]
    assert result.chunks[0].rerank_score is None


def test_missing_ml_extra_gives_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    retrieve._load_reranker.cache_clear()
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # makes the import fail
    try:
        with pytest.raises(RuntimeError, match="uv sync --extra ml"):
            retrieve._load_reranker("any-model")
    finally:
        retrieve._load_reranker.cache_clear()
