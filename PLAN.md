# GroundedDocs — Project Plan

> Private PDF Q&A that cites its sources and tells you when it doesn't know. Runs 100% locally.

This file is the single source of truth for the project. Work through `TODO.md` step by step.
Put both files in the repo root before starting Claude Code.

---

## 1. Goal

A public portfolio repo that a freelance client can clone and run in under 5 minutes. It shows:

- **Local RAG**: no paid API, no data leaves the machine.
- **Traceable answers**: every answer cites `[file, page]`.
- **Abstention**: if the documents don't contain the answer, it says so instead of guessing.
- **Hallucination check**: each answer sentence is checked against the retrieved text and marked supported / unsupported.
- **Evaluation**: a script that measures accuracy, citation accuracy, hallucination rate and abstention rate, with the check on vs off.

Non-goals for v1: OCR for scanned PDFs, user accounts, multi-tenant, cloud deploy, fine-tuning.

## 2. Ground rules (for Claude Code)

1. Follow `TODO.md` in order. One step at a time. Do not start the next step until the current step's **Done when** check passes.
2. After each step: run tests (`pytest -q`), then tick the box in `TODO.md`, then make one git commit with a short message (`feat: ...`, `test: ...`, `docs: ...`).
3. Keep it simple. No LangChain / LlamaIndex: plain Python so the pipeline is easy to read. (Mention in README that it can be ported to them.)
4. Everything configurable goes in `.env` / `app/config.py`. No hardcoded model names, URLs or thresholds.
5. Type hints everywhere, small functions, docstrings on public functions. Format with `ruff format`, lint with `ruff check`.
6. Tests must not need Ollama or a GPU. Mock the LLM and embedding calls in unit tests. Mark tests that need the real stack with `@pytest.mark.integration` and skip them by default.
7. Development machine is **Windows** with Docker Desktop and Ollama for Windows. All commands in docs must work in PowerShell. Use `pathlib`, never hardcoded `/` paths.
8. Use only public, freely licensed documents for samples and eval. Never add any employer code, data or prompts.
9. Do not push to GitHub or create a remote repo unless the user asks.

## 3. Architecture

```
            ┌──────────────┐
  PDF ──▶   │  1. Ingest   │  pypdf → text per page → chunks (~500 tokens, 80 overlap)
            └──────┬───────┘  metadata: doc_id, file_name, page, chunk_index
                   ▼
            ┌──────────────┐
            │  2. Index    │  bge-m3 embeddings (Ollama) → PostgreSQL + pgvector
            └──────┬───────┘  + Postgres full-text (tsvector) for keyword search
                   ▼
  Question ▶┌──────────────┐
            │ 3. Retrieve  │  hybrid: vector top-20 + keyword top-20 → RRF fusion → top-k (default 5)
            └──────┬───────┘  optional: bge-reranker-v2-m3 cross-encoder rerank
                   ▼
            ┌──────────────┐
            │ 4. Abstain   │  best score < ABSTAIN_THRESHOLD → return "not found", skip LLM
            │    gate      │
            └──────┬───────┘
                   ▼
            ┌──────────────┐
            │ 5. Generate  │  Ollama LLM, answer ONLY from context, cite [n] → mapped to [file, page]
            └──────┬───────┘  LLM may also answer "NOT_FOUND" → treated as abstention
                   ▼
            ┌──────────────┐
            │ 6. Verify    │  split answer into sentences → NLI (premise = cited chunks,
            └──────┬───────┘  hypothesis = sentence) → supported / unsupported + groundedness score
                   ▼
              JSON response → FastAPI → Streamlit UI (citations + red highlight on unsupported)
```

## 4. Stack

| Part | Choice | Notes |
| --- | --- | --- |
| Language | Python 3.11+ | managed with `uv` (or `pip` + `venv`) |
| LLM | Ollama, default `qwen2.5:7b-instruct` | any 7–8B instruct model; set `LLM_MODEL` in `.env` |
| Embeddings | Ollama `bge-m3` | 1024 dims, multilingual (works for Turkish PDFs too) |
| Vector DB | PostgreSQL 16 + pgvector | `pgvector/pgvector:pg16` Docker image, HNSW index, cosine |
| Keyword search | Postgres full-text (`tsvector`, `simple` config) | |
| Reranker (optional) | `BAAI/bge-reranker-v2-m3` via `sentence-transformers` | off by default (`USE_RERANKER=false`) |
| Groundedness | NLI cross-encoder, default `cross-encoder/nli-deberta-v3-base` | runs on CPU; fallback: LLM-as-judge (`VERIFY_MODE=llm`) |
| PDF parsing | `pypdf` | text PDFs only in v1 |
| API | FastAPI + Uvicorn | |
| UI | Streamlit | calls the API over HTTP |
| DB access | `psycopg[binary]` 3 + `pgvector` python package | plain SQL, no ORM |
| Tests | `pytest`, `httpx` (API tests) | |
| Lint/format | `ruff` | |
| Packaging | Docker Compose: `db`, `api`, `ui` | Ollama runs on the host; containers reach it at `http://host.docker.internal:11434` |

> Before starting, check the Ollama library for the newest good 7–8B instruct model and update `LLM_MODEL` if a better one exists.

## 5. Repo layout

```
grounded-docs/
├─ app/
│  ├─ __init__.py
│  ├─ config.py          # pydantic-settings, reads .env
│  ├─ db.py              # connection, schema init
│  ├─ ingest.py          # PDF → pages → chunks
│  ├─ embeddings.py      # Ollama embedding client
│  ├─ index.py           # insert chunks + vectors
│  ├─ retrieve.py        # vector, keyword, RRF, optional rerank
│  ├─ llm.py             # Ollama chat client + prompt
│  ├─ generate.py        # abstain gate + answer + citation mapping
│  ├─ verify.py          # sentence split + NLI / LLM judge
│  ├─ pipeline.py        # ask(question) → AnswerResult
│  ├─ schemas.py         # pydantic models for API
│  └─ api.py             # FastAPI app
├─ ui/
│  └─ streamlit_app.py
├─ eval/
│  ├─ questions.jsonl    # eval set
│  ├─ run_eval.py
│  └─ results/           # generated reports (md + json)
├─ data/
│  └─ samples/           # public sample PDFs (+ SOURCES.md with links/licenses)
├─ tests/
├─ docs/
│  └─ demo.gif
├─ docker-compose.yml
├─ Dockerfile
├─ .env.example
├─ pyproject.toml
├─ README.md
├─ LICENSE               # MIT
├─ PLAN.md
└─ TODO.md
```

## 6. Data model

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
  id          SERIAL PRIMARY KEY,
  file_name   TEXT NOT NULL,
  sha256      TEXT UNIQUE NOT NULL,       -- skip re-ingesting the same file
  num_pages   INT NOT NULL,
  created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE chunks (
  id           SERIAL PRIMARY KEY,
  document_id  INT REFERENCES documents(id) ON DELETE CASCADE,
  page         INT NOT NULL,               -- 1-based
  chunk_index  INT NOT NULL,
  content      TEXT NOT NULL,
  embedding    vector(1024) NOT NULL,
  tsv          tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED
);

CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON chunks USING gin (tsv);
```

## 7. API

| Method | Path | Body / params | Returns |
| --- | --- | --- | --- |
| GET | `/health` | – | `{status, db, ollama}` |
| POST | `/documents` | multipart PDF upload | `{document_id, file_name, pages, chunks}` |
| GET | `/documents` | – | list of documents |
| DELETE | `/documents/{id}` | – | 204 |
| POST | `/ask` | `{question, top_k?, verify?: bool}` | `AnswerResult` |

`AnswerResult`:

```json
{
  "answer": "string",
  "abstained": false,
  "abstain_reason": null,               // "low_retrieval_score" | "llm_not_found" | null
  "citations": [{"n": 1, "file_name": "x.pdf", "page": 4, "chunk_id": 12, "score": 0.71, "snippet": "..."}],
  "sentences": [{"text": "...", "supported": true, "score": 0.93, "citation_ns": [1]}],
  "groundedness": 0.85,                 // share of supported sentences, null if verify off
  "timings_ms": {"retrieve": 40, "generate": 2100, "verify": 300}
}
```

## 8. Key logic

**Chunking**: split each page's text by paragraphs, merge up to ~500 tokens (approximate tokens as `len(text)/4`), 80-token overlap, never cross a page boundary (keeps page citations exact).

**Hybrid retrieval (RRF)**: `score(d) = Σ 1 / (60 + rank_i(d))` over the vector and keyword result lists. Keep the raw cosine similarity of the best vector hit for the abstain gate.

**Abstain gate**: if best cosine similarity `< ABSTAIN_THRESHOLD` (start at 0.45, tune on the eval set) → return
`"I couldn't find this in the uploaded documents."` with `abstained=true`, no LLM call.

**Prompt (generate)**:

```
You answer questions using ONLY the numbered context passages below.
Rules:
- Every sentence must end with a citation like [1] or [2][3].
- If the passages do not contain the answer, reply exactly: NOT_FOUND
- Do not use outside knowledge. Be concise (max 5 sentences).
- Answer in the same language as the question.

Context:
[1] (file.pdf, p. 4) ...
[2] (file.pdf, p. 7) ...

Question: {question}
Answer:
```

The language rule was added after Qwen2.5 answered Turkish questions in Chinese.

Temperature 0. If the output is `NOT_FOUND` → `abstained=true, abstain_reason="llm_not_found"`.

**Verify**: split answer into sentences (simple regex, keep `[n]` markers), strip markers, run NLI with
premise = text of the cited chunks (or all retrieved chunks if none cited), hypothesis = sentence.
`supported = P(entailment) >= VERIFY_THRESHOLD` (default 0.5). `groundedness = supported / total`.
LLM-judge fallback asks the LLM "Is this sentence fully supported by the passage? Answer YES or NO."

## 9. Evaluation

- Sample corpus: 3–5 public PDFs (e.g. EU AI Act text from EUR-Lex, 1–2 arXiv papers under CC-BY, a public government report). Record sources and licenses in `data/samples/SOURCES.md`.
- `eval/questions.jsonl`, ~40 items:
  `{"id": "q01", "question": "...", "answerable": true, "gold_answer": "...", "gold_file": "x.pdf", "gold_pages": [4]}`
  About 30 answerable + 10 unanswerable (plausible questions whose answer is NOT in the docs).
- Metrics:
  - **Answer accuracy** (answerable only): LLM judge compares answer to `gold_answer` → correct / incorrect.
  - **Citation accuracy**: at least one citation hits `gold_file` + a page in `gold_pages`.
  - **Abstention**: correct-abstain rate on unanswerable; false-abstain rate on answerable.
  - **Hallucination rate**: share of answer sentences marked unsupported (plus answers given to unanswerable questions).
  - Latency p50 / p95.
- Run two configs: `verify=off` vs `verify=on` (and optional reranker on/off). Output `eval/results/report.md` with one table, copied into README.
- Optional extension: run the verify step on a small RAGTruth sample to report detection precision/recall. Only publish thesis-related numbers after checking with the advisor.

## 10. README outline (final step)

1. Title + one-line pitch
2. Demo GIF
3. Why: private / traceable / flags hallucinations
4. Features
5. Architecture diagram (section 3)
6. Quick start (≤5 commands, PowerShell and bash)
7. Configuration (`.env` table)
8. Evaluation results table + how to reproduce
9. Limitations and next steps
10. About the author (MSc research on RAG hallucination and abstention; links; "available for freelance RAG work")
11. License (MIT)

## 11. Definition of done (v1)

- `docker compose up` + `ollama pull` + open `http://localhost:8501` works on a clean Windows machine.
- Uploading a sample PDF and asking a question returns an answer with page citations in < 15 s on a laptop.
- An unanswerable question returns the "couldn't find" message.
- Unsupported sentences are highlighted in red in the UI.
- `pytest -q` passes; `ruff check` clean.
- `eval/results/report.md` exists and its table is in the README.
- README has the GIF.
