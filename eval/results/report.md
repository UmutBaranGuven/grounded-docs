# Evaluation results

32 answerable and 10 unanswerable questions over the sample corpus (`eval/questions.jsonl`). LLM `qwen2.5:7b-instruct`, embeddings `bge-m3`, top-k 5, NLI check `cross-encoder/nli-deberta-v3-base`. ABSTAIN_THRESHOLD = 0.45, VERIFY_THRESHOLD = 0.5. Judge: `qwen2.5:7b-instruct`.

| Config | Retrieval recall@k | Answer accuracy | Citation accuracy | Correct abstain | False abstain | Hallucinated sentences | Unflagged hallucinations | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| `verify_on` | 75% | 66% | 71% | 90% | 12% | 13% | 0% | 1.3 s / 4.2 s |
| `verify_on_rerank` | 78% | 84% | 86% | 90% | 12% | 10% | 0% | 12.0 s / 16.8 s |
| `verify_off` | 75% | 66% | 71% | 90% | 12% | 13% | 13% | 0.6 s / 1.0 s |

**Definitions.** Retrieval recall@k: answerable questions with a gold page among the passages given to the LLM. Answer accuracy: correct answers / answerable questions (abstaining counts as wrong). Citation accuracy: answers citing a gold page / answered answerable questions. Hallucinated sentences: answer sentences the judge finds unsupported by their cited passages, plus every sentence answering an unanswerable question. Unflagged: the share of all sentences that are hallucinated *and* not highlighted in the UI.

## Findings

- The NLI check flags 100% of the hallucinated sentences (precision 50%), so unflagged hallucinations drop from 13% to 0% of all sentences. It adds 0.7 s at the median and does not change the answer text: it only marks what to double-check.
- 90% of unanswerable questions get the "couldn't find" reply while 12% of answerable ones are wrongly refused; the threshold sweep below shows the trade-off.
- 71% of answers cite a page that contains the gold answer, and 66% of answerable questions are answered correctly.
- Retrieval is the main bottleneck: 8 of the 11 answerable questions that were refused or answered wrongly never had a gold page among the passages given to the LLM (recall@k 75%). The LLM cannot cite a page it never sees.
- The cross-encoder reranker (`verify_on_rerank`) moves retrieval recall@k from 75% to 78% and answer accuracy from 66% to 84%, but read the accuracy gain with care: of the 6 newly correct answers, 4 have the gold page at the same position as before (a different passage mix, or judge variance). The gold page entered the top-k for 2 question(s), and 3 wrong answer(s) became "couldn't find" replies. Median latency goes from 1.3 s to 12.0 s on CPU (p95 16.8 s), so USE_RERANKER stays off by default; turn it on when a GPU is available or answer quality matters more than speed.

## Abstain threshold sweep

Config `verify_on`. The LLM's own NOT_FOUND reply still applies at every value.

| ABSTAIN_THRESHOLD | Correct abstain | False abstain | Answer accuracy | Hallucinated sentences |
|---|---|---|---|---|
| 0.300 | 90% | 12% | 66% | 13% |
| 0.325 | 90% | 12% | 66% | 13% |
| 0.350 | 90% | 12% | 66% | 13% |
| 0.375 | 90% | 12% | 66% | 13% |
| 0.400 | 90% | 12% | 66% | 13% |
| 0.425 | 90% | 12% | 66% | 13% |
| 0.450 **(chosen)** | 90% | 12% | 66% | 13% |
| 0.475 | 90% | 12% | 66% | 13% |
| 0.500 | 90% | 12% | 66% | 13% |
| 0.525 | 90% | 12% | 66% | 13% |
| 0.550 | 90% | 25% | 56% | 9% |
| 0.575 | 100% | 31% | 53% | 3% |
| 0.600 | 100% | 41% | 47% | 4% |

Best cosine on answerable questions: 0.531–0.734 (median 0.638); on unanswerable: 0.398–0.613 (median 0.544).

**Chosen ABSTAIN_THRESHOLD = 0.45.** Every value from 0.300 to 0.525 gives the same abstain rates here, because the LLM's NOT_FOUND reply catches the unanswerable questions the gate lets through; higher values start refusing answerable questions. 0.45 keeps a margin of 0.08 below the lowest best cosine of an answerable question, leaving room for corpora whose scores sit lower; the gate then mainly saves an LLM call on clearly off-topic questions.

## Verify threshold sweep

Config `verify_on`: the NLI check scored against the judge.

| VERIFY_THRESHOLD | Flagged sentences | Precision | Recall | Unflagged hallucinations |
|---|---|---|---|---|
| 0.1 | 21% | 50% | 80% | 3% |
| 0.2 | 21% | 50% | 80% | 3% |
| 0.3 | 23% | 44% | 80% | 3% |
| 0.4 | 23% | 44% | 80% | 3% |
| 0.5 **(chosen)** | 26% | 50% | 100% | 0% |
| 0.6 | 26% | 50% | 100% | 0% |
| 0.7 | 26% | 50% | 100% | 0% |
| 0.8 | 28% | 45% | 100% | 0% |
| 0.9 | 31% | 42% | 100% | 0% |

**Chosen VERIFY_THRESHOLD = 0.5.** Recall is 100% for every value from 0.5 to 0.9: NLI scores are bimodal (near 0 or near 1), so the exact value matters little in that range.

Where the check and the judge disagree (worth reading: some are judge errors, some are PDF extraction artefacts):

| Question | Case | NLI score | Sentence |
|---|---|---|---|
| q03 | flagged, judge says supported | 0.00 | The National Artificial Intelligence Initiative Act of 2020 (P.L. 116-283) directed NIST to develop the AI RMF [5]. |
| q19 | flagged, judge says supported | 0.02 | GPT-4 was prompted to generate reflection tokens and distill their knowledge into an in-house critic model [1]. |
| q21 | flagged, judge says supported | 0.27 | SELF-RAG dynamically decides when to retrieve text passages by predicting the `Retrieve` token. |
| q27 | flagged, judge says supported | 0.01 | The WikiEval dataset was constructed by selecting 50 Wikipedia pages covering events since the start of 2022, prioritizing those with rec… |
| q28 | flagged, judge says supported | 0.02 | The Ragas authors used ChatGPT to evaluate their prompts for aspects such as faithfulness and answer relevance [2][4]. |

## Reproduce

```powershell
uv run python -m app.index data/samples
uv run python -m eval.run_eval --config verify_off
uv run python -m eval.run_eval --config verify_on
uv run python -m eval.run_eval --config verify_on --reranker  # optional: ~2.3 GB model
uv run python -m eval.run_eval --report
```

Limitations: 42 questions is a small sample, and the judge is a 7B model judging its own family's answers, so treat differences of a few points as noise. Ollama is not bit-for-bit deterministic even at temperature 0 with a fixed seed, so a few answers differ in wording between the two configs.
