"""Tests for app.retrieve."""

import pytest
from pgvector import Vector

from app import db
from app.retrieve import keyword_search, keyword_terms, vector_search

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
