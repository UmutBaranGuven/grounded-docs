"""Tests for app.config."""

import pytest
from pydantic import ValidationError

from app.config import Settings

ENV_VARS = [
    "DATABASE_URL",
    "OLLAMA_URL",
    "LLM_MODEL",
    "EMBED_MODEL",
    "EMBED_DIM",
    "TOP_K",
    "ABSTAIN_THRESHOLD",
    "VERIFY_MODE",
    "VERIFY_THRESHOLD",
    "USE_RERANKER",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make sure the developer's shell environment does not leak into the tests."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.embed_model == "bge-m3"
    assert s.embed_dim == 1024
    assert s.top_k == 5
    assert s.abstain_threshold == 0.45
    assert s.verify_mode == "nli"
    assert s.verify_threshold == 0.5
    assert s.use_reranker is False
    assert s.chunk_size == 500
    assert s.chunk_overlap == 80


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "llama3.1:8b")
    monkeypatch.setenv("TOP_K", "8")
    monkeypatch.setenv("ABSTAIN_THRESHOLD", "0.3")
    monkeypatch.setenv("USE_RERANKER", "true")
    monkeypatch.setenv("VERIFY_MODE", "llm")

    s = Settings(_env_file=None)

    assert s.llm_model == "llama3.1:8b"
    assert s.top_k == 8
    assert s.abstain_threshold == 0.3
    assert s.use_reranker is True
    assert s.verify_mode == "llm"


def test_env_file_is_read(tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("EMBED_DIM=768\nCHUNK_SIZE=300\n", encoding="utf-8")

    s = Settings(_env_file=env_file)

    assert s.embed_dim == 768
    assert s.chunk_size == 300


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("VERIFY_MODE", "magic"),
        ("ABSTAIN_THRESHOLD", "1.5"),
        ("TOP_K", "0"),
    ],
)
def test_invalid_values_rejected(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_overlap_must_be_smaller_than_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "100")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        Settings(_env_file=None)
