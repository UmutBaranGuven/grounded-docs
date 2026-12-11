"""FastAPI app: upload, list and delete PDFs; ask questions; health check (PLAN.md section 7).

Endpoints are plain `def` functions on purpose: FastAPI runs them in a thread pool, so the
blocking database, Ollama and model calls never stall the event loop.
"""

import logging
import tempfile
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
import psycopg
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import JSONResponse

from app import index, pipeline
from app.config import get_settings
from app.db import init_db
from app.embeddings import EmbeddingError
from app.index import DocumentInfo, IngestError
from app.llm import LLMError
from app.schemas import AnswerResult, AskRequest, DocumentOut, HealthOut

# Uvicorn configures this logger, so warm-up messages show up in `docker compose logs`.
logger = logging.getLogger("uvicorn.error")

_PDF_MAGIC = b"%PDF-"
_READ_BLOCK = 1 << 20


def _warmup() -> None:
    """Load the NLI model in the background so the first verified answer is not slow."""
    settings = get_settings()
    if settings.verify_mode != "nli":
        return
    try:
        from app.verify import _load_nli

        _load_nli(settings.nli_model)
        logger.info("NLI model %s loaded", settings.nli_model)
    except Exception:  # never take the API down because of a warm-up failure
        logger.exception("NLI warm-up failed; it will be retried on the first request")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create the schema on startup and start the optional model warm-up."""
    init_db()
    if get_settings().warmup_models:
        threading.Thread(target=_warmup, name="nli-warmup", daemon=True).start()
    yield


app = FastAPI(
    title="GroundedDocs API",
    description="Private PDF Q&A that cites its sources and tells you when it doesn't know.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(EmbeddingError)
@app.exception_handler(LLMError)
async def _ollama_unavailable(request: Request, exc: Exception) -> JSONResponse:
    """Ollama problems are a dependency outage, not a client error."""
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)}
    )


def _to_out(info: DocumentInfo) -> DocumentOut:
    return DocumentOut(
        document_id=info.document_id,
        file_name=info.file_name,
        pages=info.pages,
        chunks=info.chunks,
        skipped=info.skipped,
        created_at=info.created_at,
    )


# --- health ---


def _check_db() -> str:
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
        return "ok"
    except psycopg.Error as exc:
        return f"error: {exc.__class__.__name__}"


def _model_present(wanted: str, names: list[str]) -> bool:
    """Ollama lists `bge-m3` as `bge-m3:latest`; treat both spellings as the same model."""
    return wanted in names or (":" not in wanted and f"{wanted}:latest" in names)


def _check_ollama() -> str:
    settings = get_settings()
    try:
        response = httpx.get(f"{settings.ollama_url.rstrip('/')}/api/tags", timeout=3)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return f"error: cannot reach {settings.ollama_url} ({exc.__class__.__name__})"
    names = [m.get("name", "") for m in response.json().get("models", [])]
    missing = [
        m for m in (settings.llm_model, settings.embed_model) if not _model_present(m, names)
    ]
    return f"error: missing models {', '.join(missing)} (run ollama pull)" if missing else "ok"


@app.get("/health", response_model=HealthOut)
def health(response: Response) -> HealthOut:
    """Database and Ollama status. Returns 503 unless both are ok."""
    db, ollama = _check_db(), _check_ollama()
    ok = db == "ok" and ollama == "ok"
    if not ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthOut(status="ok" if ok else "degraded", db=db, ollama=ollama)


# --- documents ---


@app.post("/documents", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
def upload_document(response: Response, file: Annotated[UploadFile, File()]) -> DocumentOut:
    """Index an uploaded PDF (max MAX_UPLOAD_MB). Re-uploading the same bytes returns 200."""
    settings = get_settings()
    file_name = Path(file.filename or "").name  # drop any client-side directories
    if not file_name.lower().endswith(".pdf"):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only .pdf files are accepted")

    limit = settings.max_upload_mb * 1024 * 1024
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upload.pdf"
        size = 0
        with path.open("wb") as out:
            while block := file.file.read(_READ_BLOCK):
                size += len(block)
                if size > limit:
                    raise HTTPException(
                        status.HTTP_413_CONTENT_TOO_LARGE,
                        f"File is larger than {settings.max_upload_mb} MB",
                    )
                out.write(block)
        with path.open("rb") as fh:
            if fh.read(len(_PDF_MAGIC)) != _PDF_MAGIC:
                raise HTTPException(
                    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "File is not a valid PDF"
                )
        try:
            info = index.add_document(path, file_name)
        except IngestError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    if info.skipped:
        response.status_code = status.HTTP_200_OK
    return _to_out(info)


@app.get("/documents", response_model=list[DocumentOut])
def list_documents() -> list[DocumentOut]:
    """All indexed documents, newest first."""
    return [_to_out(info) for info in index.list_documents()]


@app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: int) -> Response:
    """Delete a document and its chunks."""
    if not index.delete_document(document_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Document {document_id} not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --- ask ---


@app.post("/ask", response_model=AnswerResult)
def ask(request: AskRequest) -> AnswerResult:
    """Answer a question from the indexed documents, with citations, or abstain."""
    settings = get_settings()
    if request.top_k is not None and request.top_k > settings.max_top_k:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"top_k must be at most {settings.max_top_k}"
        )
    return pipeline.ask(request.question, request.top_k, request.verify)
