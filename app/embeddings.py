"""Embedding client for Ollama's `/api/embed` endpoint."""

import time
from collections.abc import Sequence

import httpx

from app.config import Settings, get_settings

_RETRY_ATTEMPTS = 3


class EmbeddingError(RuntimeError):
    """Raised when embeddings cannot be produced; the message says how to fix it."""


def embed(
    texts: Sequence[str],
    *,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    backoff_s: float = 0.5,
) -> list[list[float]]:
    """Embed `texts` with the configured Ollama model, in batches, preserving order.

    Transient failures (connection errors, timeouts, HTTP 5xx) are retried with
    exponential backoff. Raises EmbeddingError with an actionable message otherwise.
    """
    if not texts:
        return []
    settings = settings or get_settings()
    own_client = client is None
    client = client or httpx.Client(timeout=settings.ollama_timeout_s)
    try:
        vectors: list[list[float]] = []
        size = settings.embed_batch_size
        for start in range(0, len(texts), size):
            batch = list(texts[start : start + size])
            vectors.extend(_embed_batch(client, batch, settings, backoff_s))
        return vectors
    finally:
        if own_client:
            client.close()


def _embed_batch(
    client: httpx.Client, batch: list[str], settings: Settings, backoff_s: float
) -> list[list[float]]:
    """Send one batch to Ollama, retrying transient errors, and validate the reply."""
    url = f"{settings.ollama_url.rstrip('/')}/api/embed"
    payload = {"model": settings.embed_model, "input": batch}
    last_error: Exception | None = None

    for attempt in range(_RETRY_ATTEMPTS):
        if attempt:
            time.sleep(backoff_s * 2 ** (attempt - 1))
        try:
            response = client.post(url, json=payload)
        except httpx.TransportError as exc:  # connection refused, timeout, ...
            last_error = exc
            continue
        if response.status_code >= 500:
            last_error = EmbeddingError(f"Ollama returned {response.status_code}: {response.text}")
            continue
        return _parse_response(response, len(batch), settings)

    if isinstance(last_error, httpx.TransportError):
        raise EmbeddingError(
            f"Cannot reach Ollama at {settings.ollama_url} ({last_error.__class__.__name__}). "
            "Is Ollama running? Start it, then check OLLAMA_URL."
        ) from last_error
    raise EmbeddingError(f"Embedding failed after {_RETRY_ATTEMPTS} attempts: {last_error}")


def _parse_response(
    response: httpx.Response, expected: int, settings: Settings
) -> list[list[float]]:
    """Turn an Ollama reply into vectors, with clear errors for the common failures."""
    if response.status_code == 404:
        raise EmbeddingError(
            f"Embedding model '{settings.embed_model}' not found in Ollama. "
            f"Run: ollama pull {settings.embed_model}"
        )
    if response.status_code != 200:
        raise EmbeddingError(f"Ollama returned {response.status_code}: {response.text}")

    vectors = response.json().get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != expected:
        got = len(vectors) if isinstance(vectors, list) else "no"
        raise EmbeddingError(f"Expected {expected} embeddings from Ollama, got {got}")
    for vector in vectors:
        if len(vector) != settings.embed_dim:
            raise EmbeddingError(
                f"Model '{settings.embed_model}' returned {len(vector)}-dim vectors, "
                f"but EMBED_DIM={settings.embed_dim}. Set EMBED_DIM to match the model."
            )
    return vectors
