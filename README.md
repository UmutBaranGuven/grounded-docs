# GroundedDocs

> Private PDF Q&A that cites its sources and tells you when it doesn't know. Runs 100% locally.

![Demo: three PDFs are indexed, a question gets a confirmed answer with page citations, a made-up answer is highlighted in red, and a question the PDFs don't cover gets a refusal](docs/demo.gif)

*The red answer is a real hallucination: the paper gives 500 and 200 as output length limits, and the
model presented them as a context window. Indexing and typing are sped up; answers run in real time.*

## Why

Most "chat with your PDFs" demos send your documents to a paid API and answer every question,
whether the answer is in the documents or not. GroundedDocs is built for documents you cannot send
anywhere, and for answers someone has to check:

- **Private.** Ollama, Postgres and the verifier all run on your machine. No API keys, no data
  leaves the computer, and every port is bound to `127.0.0.1`.
- **Traceable.** Every sentence cites `[file, page]`, and each citation opens the passage it came from.
- **Honest about gaps.** If retrieval finds nothing close enough, or the model says the passages
  don't contain the answer, you get *"I couldn't find this in the uploaded documents."* instead of a guess.
- **Flags hallucinations.** An NLI model checks every answer sentence against the passages it cites
  and highlights the ones it cannot confirm in red. A highlight means "check the source", not "wrong".

## Features

- PDF upload (several at once), page-exact chunking, re-upload detection by file hash
- Hybrid retrieval: `bge-m3` vectors (pgvector, HNSW) + Postgres full-text, fused with
  Reciprocal Rank Fusion
- Optional cross-encoder reranker (`BAAI/bge-reranker-v2-m3`)
- Two-stage abstention: a similarity gate before the LLM, plus the LLM's own `NOT_FOUND` reply
- Sentence-level groundedness check: NLI cross-encoder on CPU, or LLM-as-judge
- FastAPI backend with OpenAPI docs, Streamlit chat UI, Docker Compose for everything but Ollama
- An evaluation script that measures accuracy, citations, abstention, hallucinations and latency,
  and sweeps both thresholds
- Plain Python, no LangChain or LlamaIndex: about 1,900 lines you can read in an afternoon
  (and port to either framework if you need to)
- Multilingual retrieval (`bge-m3`), English-first answers: see [Limitations](#limitations-and-next-steps)

## Architecture

```mermaid
flowchart TD
    PDF([PDF]) --> I["1 · Ingest<br/>pypdf → pages → ~500-token chunks<br/>never crossing a page"]
    I --> X["2 · Index<br/>bge-m3 embeddings via Ollama<br/>PostgreSQL + pgvector + tsvector"]
    Q([Question]) --> R["3 · Retrieve<br/>vector top-20 + keyword top-20<br/>→ RRF → top-k (5)<br/>optional reranker"]
    X --> R
    R --> G{"4 · Abstain gate<br/>best cosine < 0.45?"}
    G -- yes --> A1(["I couldn't find this…"])
    G -- no --> L["5 · Generate<br/>Ollama LLM, answer only from<br/>context, cite [n] → file, page"]
    L -- NOT_FOUND --> A1
    L --> V["6 · Verify<br/>NLI per sentence against the cited passages<br/>→ supported / unsupported + groundedness"]
    V --> UI(["JSON → FastAPI → Streamlit<br/>citations + red highlights"])
```

| Service | Image | Port (localhost only) |
| --- | --- | --- |
| `db` | `pgvector/pgvector:pg16` | 5432 |
| `api` | FastAPI + CPU NLI verifier | 8000 (`/docs` for the OpenAPI UI) |
| `ui` | Streamlit | 8501 |
| Ollama | runs on the host, so it can use your GPU | 11434 |

## Quick start

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) and
[Ollama](https://ollama.com/download). Commands work the same in PowerShell and bash.

```powershell
git clone https://github.com/UmutBaranGuven/grounded-docs.git
cd grounded-docs
ollama pull qwen2.5:7b-instruct; ollama pull bge-m3
docker compose up -d --build
```

Then open <http://localhost:8501>, upload a PDF from the sidebar and ask a question.

**First start.** The build takes a few minutes, and the API downloads the NLI model (~700 MB) once
into a Docker volume, so the first groundedness check waits for it. After that the stack starts in
seconds. Disk: ~3 GB of images, ~6 GB of Ollama models.

**First question.** Make sure Ollama is running. It loads the models into memory on first use, so
the first answer can take a minute or more right after a reboot. Ollama also unloads idle models
(after 5 minutes by default), so a question after a break is slower too.

**Try it on the sample documents.** [`data/samples/`](data/samples/SOURCES.md) has three public PDFs
(the NIST AI Risk Management Framework, the Self-RAG and Ragas papers). Upload them in the UI, or:

```powershell
Get-ChildItem data/samples/*.pdf | ForEach-Object { curl.exe -s -F "file=@$($_.FullName)" http://127.0.0.1:8000/documents }
```

```bash
for f in data/samples/*.pdf; do curl -s -F "file=@$f" http://127.0.0.1:8000/documents; done
```

Then ask *"What are the four functions of the AI RMF Core?"*, something the model gets wrong, like
*"What is the maximum context window of the Self-RAG models?"*, and something the documents don't
cover, like *"What does the EU AI Act say about biometric identification?"*

### Use the API directly

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ask -Method Post -ContentType application/json -Body '{"question": "What are the four functions of the AI RMF Core?"}' | ConvertTo-Json -Depth 5
```

```bash
curl -s http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"question": "What are the four functions of the AI RMF Core?"}'
```

```json
{
  "answer": "The four functions of the AI RMF Core are GOVERN, MAP, MEASURE, and MANAGE [1][2].",
  "abstained": false,
  "abstain_reason": null,
  "citations": [
    {"n": 1, "file_name": "nist_ai_rmf_1_0.pdf", "page": 25, "chunk_id": 38, "score": 0.73, "snippet": "5. AI RMF Core ... the Core is composed of four functions: ..."},
    {"n": 2, "file_name": "nist_ai_rmf_1_0.pdf", "page": 8, "chunk_id": 10, "score": 0.62, "snippet": "Part 2 comprises the \"Core\" of the Framework ..."}
  ],
  "sentences": [{"text": "The four functions of the AI RMF Core are GOVERN, MAP, MEASURE, and MANAGE [1][2].", "supported": true, "score": 0.9976, "citation_ns": [1, 2]}],
  "groundedness": 1.0,
  "timings_ms": {"retrieve": 37, "generate": 301, "verify": 1847}
}
```

| Method | Path | Does |
| --- | --- | --- |
| `GET` | `/health` | checks Postgres, Ollama and that both models are pulled |
| `POST` | `/documents` | uploads and indexes one PDF (multipart field `file`) |
| `GET` | `/documents` | lists indexed documents |
| `DELETE` | `/documents/{id}` | removes a document and its chunks |
| `POST` | `/ask` | `{"question": "...", "top_k": 5, "verify": true}` → answer, citations, sentence checks |

### Run without Docker (development)

Needs [uv](https://docs.astral.sh/uv/). Postgres still runs in Docker.

```powershell
uv sync --extra ml --extra ui
docker compose up -d db
uv run uvicorn app.api:app --port 8000
uv run streamlit run ui/streamlit_app.py   # in a second terminal
```

```powershell
uv run pytest -q                 # unit tests: no Ollama, GPU or database needed
uv run pytest -m integration     # against the real stack
uv run ruff check; uv run ruff format --check
```

## Configuration

Copy `.env.example` to `.env` and change what you need; every value is optional. Docker Compose reads
`.env` too (it sets the database and Ollama URLs itself).

| Variable | Default | What it does |
| --- | --- | --- |
| `LLM_MODEL` | `qwen2.5:7b-instruct` | any Ollama chat model |
| `EMBED_MODEL` / `EMBED_DIM` | `bge-m3` / `1024` | embedding model and its vector size |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `80` | approximate tokens per chunk and overlap |
| `TOP_K` | `5` | passages given to the LLM |
| `RETRIEVE_CANDIDATES` | `20` | hits per search (vector and keyword) before fusion |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `ABSTAIN_THRESHOLD` | `0.45` | refuse without calling the LLM below this best cosine similarity |
| `USE_RERANKER` | `false` | re-score candidates with a cross-encoder (slow on CPU, see below) |
| `RERANKER_MODEL` / `RERANK_CANDIDATES` | `BAAI/bge-reranker-v2-m3` / `40` | reranker and how many fused candidates it scores |
| `VERIFY_MODE` | `nli` | `nli` (cross-encoder on CPU) or `llm` (LLM-as-judge) |
| `VERIFY_THRESHOLD` | `0.5` | minimum entailment probability for "supported" |
| `NLI_MODEL` | `cross-encoder/nli-deberta-v3-base` | verifier model |
| `NLI_WINDOW_SENTENCES` | `2` | premises are runs of up to N consecutive sentences of a cited passage |
| `LLM_NUM_CTX` | `8192` | Ollama context window |
| `MAX_UPLOAD_MB` | `25` | upload size limit |
| `DOCKER_OLLAMA_URL` | `http://host.docker.internal:11434` | how containers reach Ollama |

See [`.env.example`](.env.example) for the full list.

## Evaluation

42 questions over the three sample PDFs: 32 answerable (each with a gold answer and gold pages,
checked against the extracted page text) and 10 plausible questions the documents don't answer.
An LLM judge decides whether each answer matches the gold answer and whether each sentence is
supported by the passages it cites. Full report with threshold sweeps:
[`eval/results/report.md`](eval/results/report.md).

| Config | Retrieval recall@5 | Answer accuracy | Citation accuracy | Correct abstain | False abstain | Hallucinated sentences | Unflagged hallucinations | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| `verify_on` (default) | 75% | 66% | 71% | 90% | 12% | 13% | **0%** | 1.3 s / 4.2 s |
| `verify_on_rerank` | 78% | 84% | 86% | 90% | 12% | 10% | **0%** | 12.0 s / 16.8 s |
| `verify_off` | 75% | 66% | 71% | 90% | 12% | 13% | 13% | 0.6 s / 1.0 s |

`qwen2.5:7b-instruct` on an RTX 5070 through Ollama; NLI verifier and reranker on CPU.

What the numbers say:

- **The check catches every hallucinated sentence** the judge found (recall 100%), so unflagged
  hallucinations drop from 13% to 0% of all sentences, for 0.7 s at the median. Precision is 50%:
  half of the highlights are false alarms, which is the right trade-off for "double-check this".
- **Abstention works on 9 of 10 unanswerable questions**, at the cost of refusing 4 of 32 answerable
  ones. Every gate value from 0.30 to 0.525 gives the same result here, because the LLM's own
  `NOT_FOUND` catches what the gate lets through.
- **Retrieval is the bottleneck.** 8 of the 11 failed answerable questions never had a gold page
  among the five passages the LLM saw.
- **The reranker helps but costs 10 s on CPU.** Accuracy goes from 66% to 84%, but only 2 of the 6
  new correct answers come from a gold page entering the top 5; three wrong answers became safe
  refusals. It is off by default; turn it on with a GPU or when quality matters more than speed.

Reproduce (after indexing `data/samples`):

```powershell
uv run python -m app.index data/samples
uv run python -m eval.run_eval --config verify_off
uv run python -m eval.run_eval --config verify_on
uv run python -m eval.run_eval --config verify_on --reranker   # optional, ~2.3 GB model
uv run python -m eval.run_eval --report
```

42 questions is a small sample and the judge is a 7B model, so treat differences of a few points as noise.

## Limitations and next steps

- **Chunking limits retrieval.** Fixed-size chunks can mix topics (one 1,800-character chunk of the
  Self-RAG paper holds both baselines and training details), and the sentence you need gets lost in
  it. Next: section-aware chunks or a short context header per chunk.
- **English-first.** Retrieval is multilingual and the LLM answers in the question's language, but
  the eval set is English and the default NLI verifier is an English model. For other languages use
  `VERIFY_MODE=llm`.
- **The verifier over-flags.** False alarms come from PDF extraction artefacts (footnote numbers
  glued to words), symbols and paraphrases that need a reasoning step. It only highlights; it never
  changes the answer.
- **Text PDFs only.** Scanned PDFs need OCR (Tesseract or docTR), which is not in v1. No DOCX or HTML.
- **Single user.** No authentication or per-user collections; it is meant to run on your own machine.
- **Not fully deterministic.** Ollama can vary slightly even at temperature 0 with a fixed seed.

Later: OCR, DOCX/HTML ingestion, streaming answers, auth with per-user collections, and a
detection benchmark for the verifier on RAGTruth.

## Project layout

```
app/        config, ingest, embeddings, index, retrieve, llm, generate, verify, pipeline, api
ui/         Streamlit app and HTML rendering of answers
eval/       questions.jsonl, run_eval.py, results/report.md
data/       public sample PDFs and their licenses
tests/      pytest suite (Ollama and the database are mocked; integration tests are opt-in)
```

## About the author

Built by **Umut Baran Güven**. My MSc research is on hallucination detection and abstention in
retrieval-augmented generation, and this project puts those ideas into a tool you can run.
Available for freelance RAG work: private document Q&A, retrieval tuning and evaluation.

## License

[MIT](LICENSE). The sample PDFs keep their own licenses, listed in
[`data/samples/SOURCES.md`](data/samples/SOURCES.md).
