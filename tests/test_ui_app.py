"""Smoke tests for the Streamlit app with Streamlit's AppTest (no browser, API mocked)."""

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1", reason="needs `uv sync --extra ui`")

APP = str(Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py")


def test_app_renders_when_api_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")  # nothing listens on port 9

    at = st_testing.AppTest.from_file(APP, default_timeout=30).run()

    assert not at.exception
    assert at.title[0].value == "📄 GroundedDocs"
    assert any("API not reachable" in e.value for e in at.sidebar.error)
    assert at.sidebar.toggle[0].value is True  # groundedness check on by default
    assert at.sidebar.slider[0].value == 5


def test_question_with_api_down_shows_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    at = st_testing.AppTest.from_file(APP, default_timeout=30).run()

    at.chat_input[0].set_value("What is the AI RMF?").run()

    assert not at.exception
    assert any("Cannot reach the API" in e.value for e in at.error)
    assert at.session_state.messages[0] == {"role": "user", "content": "What is the AI RMF?"}
