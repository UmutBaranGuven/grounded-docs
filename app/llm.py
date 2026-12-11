"""Chat client for Ollama's `/api/chat` endpoint (non-streaming, deterministic)."""

import httpx

from app.config import Settings, get_settings


class LLMError(RuntimeError):
    """Raised when the LLM cannot produce an answer; the message says how to fix it."""


def chat(
    prompt: str,
    *,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> str:
    """Send one user message to the configured model and return the reply text.

    Uses temperature 0 and a fixed seed so the same prompt gives the same answer.
    """
    settings = settings or get_settings()
    url = f"{settings.ollama_url.rstrip('/')}/api/chat"
    payload = {
        "model": settings.llm_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0, "seed": 0, "num_ctx": settings.llm_num_ctx},
    }
    own_client = client is None
    client = client or httpx.Client(timeout=settings.ollama_timeout_s)
    try:
        response = client.post(url, json=payload)
    except httpx.TimeoutException as exc:
        raise LLMError(
            f"Ollama did not answer within {settings.ollama_timeout_s:.0f} s. "
            "The model may still be loading; retry, or raise OLLAMA_TIMEOUT_S."
        ) from exc
    except httpx.TransportError as exc:
        raise LLMError(
            f"Cannot reach Ollama at {settings.ollama_url} ({exc.__class__.__name__}). "
            "Is Ollama running? Start it, then check OLLAMA_URL."
        ) from exc
    finally:
        if own_client:
            client.close()

    if response.status_code == 404:
        raise LLMError(
            f"LLM '{settings.llm_model}' not found in Ollama. Run: ollama pull {settings.llm_model}"
        )
    if response.status_code != 200:
        raise LLMError(f"Ollama returned {response.status_code}: {response.text}")
    content = (response.json().get("message") or {}).get("content")
    if not isinstance(content, str):
        raise LLMError("Ollama reply has no message content")
    return content.strip()
