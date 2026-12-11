"""Tests for app.api. The pipeline, index and database are mocked: only the HTTP layer runs."""

from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import api
from app.config import Settings
from app.embeddings import EmbeddingError
from app.index import DocumentInfo, IngestError
from app.llm import LLMError
from app.schemas import AnswerResult, Citation

PDF_BYTES = b"%PDF-1.4\n% tiny fake pdf body\n"
SETTINGS = Settings(_env_file=None, warmup_models=False, max_upload_mb=1, max_top_k=10)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """App with settings overridden and init_db stubbed; records lifespan calls."""
    calls: list[str] = []
    monkeypatch.setattr("app.api.get_settings", lambda: SETTINGS)
    monkeypatch.setattr("app.api.init_db", lambda: calls.append("init_db"))
    with TestClient(api.app) as test_client:
        test_client.calls = calls  # type: ignore[attr-defined]
        yield test_client


def test_startup_initialises_schema(client: TestClient) -> None:
    assert client.calls == ["init_db"]  # type: ignore[attr-defined]


# --- health ---


def test_health_ok(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.api._check_db", lambda: "ok")
    monkeypatch.setattr("app.api._check_ollama", lambda: "ok")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "db": "ok", "ollama": "ok"}


def test_health_degraded_returns_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.api._check_db", lambda: "error: OperationalError")
    monkeypatch.setattr("app.api._check_ollama", lambda: "ok")

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


def _tags_response(*names: str):
    def fake_get(url: str, timeout: float) -> httpx.Response:
        request = httpx.Request("GET", url)
        return httpx.Response(200, json={"models": [{"name": n} for n in names]}, request=request)

    return fake_get


def test_check_ollama_accepts_latest_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.api.get_settings", lambda: SETTINGS)
    monkeypatch.setattr("app.api.httpx.get", _tags_response("bge-m3:latest", SETTINGS.llm_model))

    assert api._check_ollama() == "ok"


def test_check_ollama_reports_missing_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.api.get_settings", lambda: SETTINGS)
    monkeypatch.setattr("app.api.httpx.get", _tags_response("bge-m3:latest"))

    assert api._check_ollama() == f"error: missing models {SETTINGS.llm_model} (run ollama pull)"


def test_check_ollama_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(url: str, timeout: float) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr("app.api.get_settings", lambda: SETTINGS)
    monkeypatch.setattr("app.api.httpx.get", refuse)

    assert api._check_ollama().startswith("error: cannot reach")


# --- documents ---


@pytest.fixture
def fake_add(monkeypatch: pytest.MonkeyPatch) -> list[tuple[bytes, str]]:
    """Stub index.add_document; records (file bytes, file_name) of each call."""
    seen: list[tuple[bytes, str]] = []

    def add(path: Path, file_name: str) -> DocumentInfo:
        seen.append((Path(path).read_bytes(), file_name))
        return DocumentInfo(7, file_name, 3, 12, skipped=file_name == "again.pdf")

    monkeypatch.setattr("app.index.add_document", add)
    return seen


def _upload(client: TestClient, name: str, content: bytes = PDF_BYTES) -> httpx.Response:
    return client.post("/documents", files={"file": (name, content, "application/pdf")})


def test_upload_pdf_creates_document(client: TestClient, fake_add) -> None:
    response = _upload(client, "report.pdf")

    assert response.status_code == 201
    body = response.json()
    assert {k: body[k] for k in ("document_id", "file_name", "pages", "chunks", "skipped")} == {
        "document_id": 7,
        "file_name": "report.pdf",
        "pages": 3,
        "chunks": 12,
        "skipped": False,
    }
    assert fake_add == [(PDF_BYTES, "report.pdf")]


def test_reupload_returns_200_and_skipped(client: TestClient, fake_add) -> None:
    response = _upload(client, "again.pdf")

    assert response.status_code == 200
    assert response.json()["skipped"] is True


def test_upload_strips_client_directories(client: TestClient, fake_add) -> None:
    _upload(client, "../../etc/secret.pdf")

    assert fake_add[0][1] == "secret.pdf"


@pytest.mark.parametrize("name", ["notes.txt", "image.png", "noextension"])
def test_upload_rejects_non_pdf_names(client: TestClient, fake_add, name: str) -> None:
    response = _upload(client, name)

    assert response.status_code == 415
    assert fake_add == []


def test_upload_rejects_fake_pdf_content(client: TestClient, fake_add) -> None:
    response = _upload(client, "fake.pdf", b"MZ\x90\x00 this is an exe")

    assert response.status_code == 415
    assert "not a valid PDF" in response.json()["detail"]
    assert fake_add == []


def test_upload_rejects_too_large_file(client: TestClient, fake_add) -> None:
    big = PDF_BYTES + b"0" * (1024 * 1024)  # just over MAX_UPLOAD_MB=1

    response = _upload(client, "big.pdf", big)

    assert response.status_code == 413
    assert fake_add == []


def test_upload_pdf_without_text_is_422(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def add(path: Path, file_name: str) -> DocumentInfo:
        raise IngestError("scan.pdf: no extractable text")

    monkeypatch.setattr("app.index.add_document", add)

    response = _upload(client, "scan.pdf")

    assert response.status_code == 422
    assert "no extractable text" in response.json()["detail"]


def test_upload_with_ollama_down_is_503(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def add(path: Path, file_name: str) -> DocumentInfo:
        raise EmbeddingError("Cannot reach Ollama at http://x")

    monkeypatch.setattr("app.index.add_document", add)

    response = _upload(client, "a.pdf")

    assert response.status_code == 503
    assert "Cannot reach Ollama" in response.json()["detail"]


def test_list_documents(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "app.index.list_documents",
        lambda: [DocumentInfo(2, "b.pdf", 5, 9), DocumentInfo(1, "a.pdf", 3, 4)],
    )

    response = client.get("/documents")

    assert response.status_code == 200
    assert [(d["document_id"], d["file_name"]) for d in response.json()] == [
        (2, "b.pdf"),
        (1, "a.pdf"),
    ]


def test_delete_document(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    deleted: list[int] = []
    monkeypatch.setattr("app.index.delete_document", lambda i: deleted.append(i) or True)

    response = client.delete("/documents/5")

    assert response.status_code == 204
    assert response.content == b""
    assert deleted == [5]


def test_delete_missing_document_is_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.index.delete_document", lambda i: False)

    assert client.delete("/documents/99").status_code == 404


# --- ask ---

ANSWER = AnswerResult(
    answer="Four functions [1].",
    citations=[Citation(n=1, file_name="rmf.pdf", page=25, chunk_id=3, score=0.7, snippet="...")],
    groundedness=1.0,
    timings_ms={"retrieve": 1, "generate": 2, "verify": 3},
)


@pytest.fixture
def fake_ask(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []

    def ask(question: str, top_k: int | None, verify: bool) -> AnswerResult:
        calls.append((question, top_k, verify))
        return ANSWER

    monkeypatch.setattr("app.pipeline.ask", ask)
    return calls


def test_ask_returns_answer_result(client: TestClient, fake_ask) -> None:
    response = client.post("/ask", json={"question": "  How many?  ", "top_k": 3, "verify": False})

    assert response.status_code == 200
    assert response.json() == ANSWER.model_dump()
    assert fake_ask == [("How many?", 3, False)]


def test_ask_defaults(client: TestClient, fake_ask) -> None:
    client.post("/ask", json={"question": "How many?"})

    assert fake_ask == [("How many?", None, True)]


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "   "},
        {},
        {"question": "ok", "top_k": 0},
        {"question": "ok", "top_k": 11},  # above MAX_TOP_K=10
    ],
)
def test_ask_rejects_bad_requests(client: TestClient, fake_ask, body: dict) -> None:
    response = client.post("/ask", json=body)

    assert response.status_code == 422
    assert fake_ask == []


def test_ask_with_llm_down_is_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def ask(question, top_k, verify):
        raise LLMError("Cannot reach Ollama at http://x")

    monkeypatch.setattr("app.pipeline.ask", ask)

    response = client.post("/ask", json={"question": "q"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Cannot reach Ollama at http://x"}
