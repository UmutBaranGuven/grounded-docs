# syntax=docker/dockerfile:1
# GroundedDocs API image: FastAPI + retrieval + CPU NLI verifier. Ollama runs on the host.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/huggingface

WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra ml

COPY app ./app

# Run as an unprivileged user. /models holds the Hugging Face cache (mounted as a volume).
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /models/huggingface \
    && chown -R app:app /models
USER app

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
