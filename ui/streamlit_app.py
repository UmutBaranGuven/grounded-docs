"""GroundedDocs UI: upload PDFs, ask questions, see citations and unsupported sentences.

Talks to the FastAPI service over HTTP only. Run from the repo root:
    uv run streamlit run ui/streamlit_app.py
"""

import os
import sys
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

# Make `ui.render` importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui.render import (  # noqa: E402
    ABSTAIN_REASONS,
    answer_html,
    citation_label,
    groundedness_badge,
)

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
ASK_TIMEOUT_S = float(os.environ.get("ASK_TIMEOUT_S", "180"))

CSS = """
<style>
mark.gd-unsupported { background: rgba(255, 75, 75, 0.25); color: inherit;
  border-bottom: 2px solid #ff4b4b; padding: 0 2px; border-radius: 2px; cursor: help; }
sup.gd-cite { font-size: 0.7em; color: #6c7a89; margin-left: 1px; }
.gd-answer { line-height: 1.6; }
</style>
"""


# --- API client ---


class ApiError(RuntimeError):
    """An API call failed; the message is safe to show to the user."""


def _call(method: str, path: str, timeout: float = 30, **kwargs: Any) -> httpx.Response:
    try:
        response = httpx.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    except httpx.TimeoutException as exc:
        raise ApiError("The API took too long to answer. Is the model still loading?") from exc
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the API at {API_URL}. Is it running?") from exc
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(str(detail))
    return response


def api_health() -> dict[str, Any] | None:
    try:
        return httpx.get(f"{API_URL}/health", timeout=5).json()
    except (httpx.HTTPError, ValueError):
        return None


# --- sidebar ---


def sidebar() -> tuple[bool, int]:
    """Render the sidebar; return the (verify, top_k) settings."""
    with st.sidebar:
        st.header("Documents")
        health = api_health()
        if health is None:
            st.error(f"API not reachable at {API_URL}")
        elif health.get("status") != "ok":
            st.warning(f"Database: {health.get('db')}  \nOllama: {health.get('ollama')}")

        uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
        if uploads and st.button("Index uploaded files", type="primary", width="stretch"):
            for upload in uploads:
                with st.spinner(f"Indexing {upload.name}…"):
                    try:
                        files = {"file": (upload.name, upload.getvalue(), "application/pdf")}
                        doc = _call("POST", "/documents", timeout=600, files=files).json()
                        verb = "Already indexed" if doc["skipped"] else "Indexed"
                        st.success(f"{verb}: {doc['file_name']} ({doc['chunks']} chunks)")
                    except ApiError as exc:
                        st.error(f"{upload.name}: {exc}")

        try:
            documents = _call("GET", "/documents").json()
        except ApiError:
            documents = []
        if documents:
            st.caption(f"{len(documents)} document(s) indexed")
        for doc in documents:
            left, right = st.columns([5, 1], vertical_alignment="center")
            left.markdown(
                f"**{doc['file_name']}**  \n{doc['pages']} pages · {doc['chunks']} chunks"
            )
            if right.button("🗑", key=f"del-{doc['document_id']}", help="Delete document"):
                try:
                    _call("DELETE", f"/documents/{doc['document_id']}")
                    st.rerun()
                except ApiError as exc:
                    st.error(str(exc))

        st.divider()
        st.header("Settings")
        verify = st.toggle(
            "Check groundedness",
            value=True,
            help="Verify every answer sentence against its cited passages",
        )
        top_k = st.slider("Passages per answer (top-k)", min_value=1, max_value=10, value=5)
        if st.button("Clear chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()
    return verify, top_k


# --- answers ---


def show_answer(result: dict[str, Any]) -> None:
    """Render one AnswerResult: abstain box, or text + highlights + badge + citations."""
    if result["abstained"]:
        reason = ABSTAIN_REASONS.get(result.get("abstain_reason") or "", "")
        st.info(f"{result['answer']}  \n{reason}", icon="🔎")
        return

    st.markdown(
        f'<div class="gd-answer">{answer_html(result["answer"], result["sentences"])}</div>',
        unsafe_allow_html=True,
    )
    badge = groundedness_badge(result.get("groundedness"), result["sentences"])
    if badge:
        label, color = badge
        st.badge(label, color=color)
    if any(not s["supported"] for s in result["sentences"]):
        st.caption(
            "The check could not confirm the highlighted sentences in the cited passages. "
            "Open the sources to verify them."
        )

    for citation in result["citations"]:
        with st.expander(citation_label(citation)):
            st.write(citation["snippet"])
            if citation.get("score") is not None:
                st.caption(f"Similarity to the question: {citation['score']:.2f}")

    timings = result.get("timings_ms") or {}
    if timings:
        st.caption(" · ".join(f"{k} {v / 1000:.1f}s" for k, v in timings.items()))


def main() -> None:
    st.set_page_config(page_title="GroundedDocs", page_icon="📄", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("📄 GroundedDocs")
    st.caption(
        "Ask questions about your PDFs. Every answer cites its sources, says when the "
        "documents don't contain the answer, and flags sentences it cannot back up. "
        "Runs 100% locally."
    )
    verify, top_k = sidebar()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            elif "error" in message:
                st.error(message["error"])
            else:
                show_answer(message["result"])

    question = st.chat_input("Ask a question about your documents")
    if not question:
        return
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching your documents…"):
            try:
                body = {"question": question, "top_k": top_k, "verify": verify}
                result = _call("POST", "/ask", timeout=ASK_TIMEOUT_S, json=body).json()
                message: dict[str, Any] = {"role": "assistant", "result": result}
            except ApiError as exc:
                message = {"role": "assistant", "error": str(exc)}
        if "error" in message:
            st.error(message["error"])
        else:
            show_answer(message["result"])
    st.session_state.messages.append(message)


if __name__ == "__main__":
    main()
