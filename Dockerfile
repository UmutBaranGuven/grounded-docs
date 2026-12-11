# syntax=docker/dockerfile:1
# Two images from one file: `api` (FastAPI + CPU NLI verifier) and `ui` (Streamlit).
# Ollama runs on the host. Build one with: docker build --target api .

FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# Unprivileged runtime user.
RUN useradd --create-home --uid 1000 app


FROM base AS api
ENV HF_HOME=/models/huggingface
# Dependencies first, so code changes do not reinstall them.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra ml
COPY app ./app
# /models holds the Hugging Face cache (mounted as a volume).
RUN mkdir -p /models/huggingface && chown -R app:app /models
USER app
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]


FROM base AS ui
# The code never changes inside the container: no file watching.
ENV STREAMLIT_SERVER_FILE_WATCHER_TYPE=none
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra ui
COPY .streamlit ./.streamlit
COPY ui ./ui
USER app
EXPOSE 8501
CMD ["streamlit", "run", "ui/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
