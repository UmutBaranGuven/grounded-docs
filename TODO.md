# GroundedDocs — TODO

Work top to bottom. One step = one commit. Tick `[x]` only when **Done when** passes.
Read `PLAN.md` first; it defines the architecture, schema, API and prompts.

## Phase 0 — Prerequisites (user does this by hand, once)

- [x] Install Docker Desktop, Git, Python 3.11+, `uv` (`pip install uv`), Ollama for Windows.
- [x] `ollama pull bge-m3` and `ollama pull qwen2.5:7b-instruct` (or the newer model chosen in PLAN.md §4).
- [x] Create an empty folder `grounded-docs`, put `PLAN.md` and `TODO.md` in it, open Claude Code there.

## Phase 1 — Skeleton

- [x] **1.1 Project setup.** `git init`, `pyproject.toml` (deps from PLAN §4, dev deps: pytest, httpx, ruff), `.gitignore` (Python, `.env`, `eval/results/*.json`), MIT `LICENSE`, folder layout from PLAN §5 with empty `__init__.py`.
  *Done when:* `uv sync` works and `pytest -q` runs (0 tests is fine).
- [x] **1.2 Config.** `app/config.py` with pydantic-settings: `DATABASE_URL`, `OLLAMA_URL`, `LLM_MODEL`, `EMBED_MODEL`, `EMBED_DIM=1024`, `TOP_K=5`, `ABSTAIN_THRESHOLD=0.45`, `VERIFY_MODE=nli`, `VERIFY_THRESHOLD=0.5`, `NLI_MODEL`, `USE_RERANKER=false`, `RERANKER_MODEL`, chunk size/overlap. Write `.env.example`.
  *Done when:* a test loads settings with defaults and with env overrides.
- [x] **1.3 Database in Docker.** `docker-compose.yml` with only the `db` service (`pgvector/pgvector:pg16`, volume, port 5432, healthcheck).
  *Done when:* `docker compose up -d db` is healthy.
- [x] **1.4 Schema.** `app/db.py`: `get_conn()`, `init_db()` running the SQL in PLAN §6 (idempotent).
  *Done when:* integration test creates tables twice without error; unit tests still pass without DB.

## Phase 2 — Ingest and index

- [x] **2.1 PDF to pages.** `ingest.extract_pages(path) -> list[Page(page, text)]` with pypdf; normalize whitespace; skip empty pages.
  *Done when:* test with a tiny generated 2-page PDF (create it in the test with `reportlab` or a fixture file) returns 2 pages with correct numbers.
- [x] **2.2 Chunking.** `ingest.chunk_pages(pages, size, overlap) -> list[Chunk]` per PLAN §8 (never crosses pages).
  *Done when:* tests cover: short page = 1 chunk, long page = several chunks with overlap, page numbers kept.
- [x] **2.3 Embedding client.** `embeddings.embed(texts: list[str]) -> list[list[float]]` calling Ollama `/api/embed` in batches of 32, with retry and a clear error if Ollama is down.
  *Done when:* unit test with mocked HTTP passes; integration test returns 1024-dim vectors.
- [x] **2.4 Index.** `index.add_document(path) -> DocumentInfo`: sha256 dedupe, insert document + chunks + embeddings in one transaction. Also `list_documents()`, `delete_document(id)`.
  *Done when:* integration test ingests a sample PDF, re-ingest is skipped, delete removes chunks.
- [x] **2.5 Sample data.** Download 3–5 public PDFs into `data/samples/`, write `SOURCES.md` (title, URL, license). Add a CLI: `python -m app.index data/samples`.
  *Done when:* CLI indexes all samples and prints chunk counts.

## Phase 3 — Retrieval

- [x] **3.1 Vector search.** `retrieve.vector_search(query_emb, k)` with cosine similarity (`1 - (embedding <=> q)`).
- [x] **3.2 Keyword search.** `retrieve.keyword_search(query, k)` with `plainto_tsquery('simple', ...)` and `ts_rank`.
- [x] **3.3 Hybrid + RRF.** `retrieve.hybrid(query, k) -> list[RetrievedChunk]` fuses 3.1 and 3.2 (PLAN §8), returns chunks with `rrf_score` and `best_cosine`.
  *Done when:* unit test of the RRF function on hand-made rank lists; integration test: a question copied from a sample PDF returns that page in top 3.
- [x] **3.4 Optional reranker.** If `USE_RERANKER`, rerank the fused top-20 with the cross-encoder, lazy-load the model once.
  *Done when:* test with a mocked reranker reorders results; flag off = no model load.

## Phase 4 — Generation with abstention

- [x] **4.1 LLM client.** `llm.chat(prompt) -> str` calling Ollama `/api/chat`, temperature 0, timeout, clear error.
  *Done when:* unit test with mocked HTTP.
- [x] **4.2 Prompt + citations.** `generate.build_prompt(question, chunks)` (PLAN §8) and `generate.parse_citations(answer, chunks)` mapping `[n]` → `{file_name, page, chunk_id, snippet}`; ignore out-of-range numbers.
  *Done when:* tests for prompt format and citation parsing (including `[2][3]`, bad `[9]`).
- [x] **4.3 Abstain gate.** Low `best_cosine` → abstain without LLM call; `NOT_FOUND` from LLM → abstain.
  *Done when:* tests for both paths (LLM mock asserts it was not called in the first).
- [x] **4.4 Pipeline.** `pipeline.ask(question, top_k, verify) -> AnswerResult` (schema in PLAN §7) with timings. Verify is a no-op stub for now.
  *Done when:* integration test on sample docs returns an answer with ≥1 citation.

## Phase 5 — Groundedness check

- [x] **5.1 Sentence split.** `verify.split_sentences(answer)` keeps `[n]` markers per sentence, handles abbreviations like "e.g." and decimals.
  *Done when:* tests with tricky sentences pass.
- [x] **5.2 NLI verifier.** `verify.nli_check(sentences, chunks)` with the cross-encoder (lazy-loaded, CPU), premise = cited chunks text (fallback: all retrieved), returns `supported` + `score`.
  *Done when:* test with a mocked model; integration test: a sentence copied from a chunk is supported, an invented one is not.
- [x] **5.3 LLM-judge fallback.** `VERIFY_MODE=llm` uses the YES/NO judge prompt.
  *Done when:* unit test with mocked LLM.
- [x] **5.4 Wire into pipeline.** Fill `sentences` and `groundedness` in `AnswerResult` when `verify=true`.
  *Done when:* pipeline tests updated and passing.

## Phase 6 — API

- [x] **6.1 FastAPI app.** `app/api.py` with endpoints from PLAN §7, `init_db()` on startup, pydantic schemas in `schemas.py`, upload limit 25 MB, PDF-only check.
  *Done when:* `httpx` tests with the pipeline mocked cover all endpoints and the error cases (non-PDF, empty question).
- [x] **6.2 Dockerize API.** `Dockerfile` (python slim, uv), add `api` service to compose, `OLLAMA_URL=http://host.docker.internal:11434`, `extra_hosts: host.docker.internal:host-gateway`.
  *Done when:* `docker compose up -d db api` and `curl http://localhost:8000/health` returns ok for db and ollama.

## Phase 7 — UI

- [x] **7.1 Streamlit app.** Sidebar: upload PDFs, list/delete documents, toggles for verify and top-k. Main: chat history; each answer shows text, citation chips `[file p.N]` with expandable snippet, unsupported sentences highlighted red, groundedness badge, abstain message in a neutral info box.
- [x] **7.2 Dockerize UI.** Add `ui` service (port 8501, `API_URL=http://api:8000`).
  *Done when:* `docker compose up` → upload a sample → ask → citations and highlighting visible.

## Phase 8 — Evaluation

- [ ] **8.1 Eval set.** Write `eval/questions.jsonl` (~30 answerable + ~10 unanswerable) over the sample PDFs, format in PLAN §9. Check every gold page by hand.
- [ ] **8.2 Eval runner.** `python -m eval.run_eval --config verify_on|verify_off [--reranker]` computing all metrics in PLAN §9; writes `eval/results/<config>.json`.
  *Done when:* runs end to end on the sample corpus.
- [ ] **8.3 Report.** `eval/run_eval.py --report` merges configs into `eval/results/report.md` (one markdown table + 3–4 sentences of findings).
- [ ] **8.4 Tune.** Adjust `ABSTAIN_THRESHOLD` and `VERIFY_THRESHOLD` to balance false abstains vs hallucinations; note the chosen values and why in the report.

## Phase 9 — Polish and release

- [ ] **9.1 README.** Follow PLAN §10. Quick start tested from a fresh clone in PowerShell. Paste eval table.
- [ ] **9.2 Demo GIF.** Record 20–30 s (upload → good answer with citations → unanswerable question → abstain), save `docs/demo.gif` (< 8 MB, e.g. ScreenToGif on Windows). Embed at top of README.
- [ ] **9.3 Final checks.** `ruff check`, `pytest -q`, fresh `docker compose up` test, no secrets or personal data in the repo, `.env` not committed.
- [ ] **9.4 Publish (user decides).** Create the GitHub repo, push, add topics (`rag`, `llm`, `ollama`, `pgvector`, `fastapi`, `hallucination-detection`), pin it on the profile.

## Later (not v1)

- [ ] OCR for scanned PDFs (Tesseract / docTR)
- [ ] DOCX / HTML ingestion
- [ ] RAGTruth detection benchmark for the verify step (after advisor OK)
- [ ] Streaming answers
- [ ] Simple auth + per-user collections
