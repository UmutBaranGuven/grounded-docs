"""Tests for app.embeddings. Unit tests mock HTTP; the integration test needs Ollama + bge-m3."""

import json

import httpx
import pytest

from app.config import Settings
from app.embeddings import EmbeddingError, embed

DIM = 4


def _settings(**overrides) -> Settings:
    values = {"embed_dim": DIM, "embed_batch_size": 2, "ollama_url": "http://ollama:11434"}
    return Settings(_env_file=None, **{**values, **overrides})


def _fake_vector(text: str) -> list[float]:
    """Deterministic vector that encodes the text length, so order can be checked."""
    return [float(len(text))] + [0.0] * (DIM - 1)


def _ok_handler(calls: list[dict]):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(200, json={"embeddings": [_fake_vector(t) for t in body["input"]]})

    return handler


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_empty_input_makes_no_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("should not be called")

    assert embed([], settings=_settings(), client=_client(handler)) == []


def test_batches_and_keeps_order() -> None:
    calls: list[dict] = []
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]

    vectors = embed(texts, settings=_settings(), client=_client(_ok_handler(calls)))

    assert [c["input"] for c in calls] == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert all(c["model"] == "bge-m3" for c in calls)
    assert [v[0] for v in vectors] == [1, 2, 3, 4, 5]


def test_posts_to_embed_endpoint() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, json={"embeddings": [_fake_vector("x")]})

    embed(["x"], settings=_settings(ollama_url="http://ollama:11434/"), client=_client(handler))

    assert seen == ["http://ollama:11434/api/embed"]


def test_retries_transient_errors_then_succeeds() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise httpx.ConnectError("refused")
        if attempts["n"] == 2:
            return httpx.Response(503, text="loading model")
        return httpx.Response(200, json={"embeddings": [_fake_vector("x")]})

    vectors = embed(["x"], settings=_settings(), client=_client(handler), backoff_s=0)

    assert attempts["n"] == 3
    assert len(vectors) == 1


def test_ollama_down_gives_clear_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(EmbeddingError, match="Cannot reach Ollama at http://ollama:11434"):
        embed(["x"], settings=_settings(), client=_client(handler), backoff_s=0)


def test_missing_model_suggests_pull() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'bge-m3' not found"})

    with pytest.raises(EmbeddingError, match="ollama pull bge-m3"):
        embed(["x"], settings=_settings(), client=_client(handler), backoff_s=0)


def test_wrong_dimension_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})

    with pytest.raises(EmbeddingError, match="EMBED_DIM"):
        embed(["x"], settings=_settings(), client=_client(handler))


def test_wrong_count_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [_fake_vector("x")]})

    with pytest.raises(EmbeddingError, match="Expected 2 embeddings"):
        embed(["x", "y"], settings=_settings(), client=_client(handler))


@pytest.mark.integration
def test_real_ollama_returns_1024_dim_vectors() -> None:
    settings = Settings(_env_file=None)
    try:
        vectors = embed(
            ["Grounded answers cite their sources.", "Merhaba dünya"], settings=settings
        )
    except EmbeddingError as exc:
        pytest.skip(str(exc))

    assert len(vectors) == 2
    assert all(len(v) == 1024 for v in vectors)
