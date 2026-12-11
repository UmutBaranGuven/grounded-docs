"""Tests for app.llm. Unit tests mock HTTP; the integration test needs Ollama + the LLM."""

import json

import httpx
import pytest

from app.config import Settings
from app.llm import LLMError, chat


def _settings(**overrides) -> Settings:
    values = {"ollama_url": "http://ollama:11434", "llm_model": "test-model", "llm_num_ctx": 2048}
    return Settings(_env_file=None, **{**values, **overrides})


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_sends_deterministic_request_and_returns_text() -> None:
    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": " Hi [1]\n"}})

    reply = chat("Hello?", settings=_settings(), client=_client(handler))

    assert reply == "Hi [1]"
    url, body = seen[0]
    assert url == "http://ollama:11434/api/chat"
    assert body["model"] == "test-model"
    assert body["stream"] is False
    assert body["messages"] == [{"role": "user", "content": "Hello?"}]
    assert body["options"] == {"temperature": 0, "seed": 0, "num_ctx": 2048}


def test_connection_error_is_clear() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="Cannot reach Ollama at http://ollama:11434"):
        chat("x", settings=_settings(), client=_client(handler))


def test_timeout_is_clear() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(LLMError, match="OLLAMA_TIMEOUT_S"):
        chat("x", settings=_settings(), client=_client(handler))


def test_missing_model_suggests_pull() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'test-model' not found"})

    with pytest.raises(LLMError, match="ollama pull test-model"):
        chat("x", settings=_settings(), client=_client(handler))


def test_server_error_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="out of memory")

    with pytest.raises(LLMError, match="500: out of memory"):
        chat("x", settings=_settings(), client=_client(handler))


def test_malformed_reply_is_reported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"done": True})

    with pytest.raises(LLMError, match="no message content"):
        chat("x", settings=_settings(), client=_client(handler))


@pytest.mark.integration
def test_real_llm_answers() -> None:
    try:
        reply = chat("Reply with exactly the word: OK", settings=Settings(_env_file=None))
    except LLMError as exc:
        pytest.skip(str(exc))
    assert "OK" in reply.upper()
