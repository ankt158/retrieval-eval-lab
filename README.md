# Retrieval Eval Lab

**A deterministic, offline regression evaluator for retrieval-augmented generation (RAG).** Given a document corpus, evidence-labelled benchmark questions, and a system's output, it finds retrieval misses, unknown or irrelevant citations, inconsistent provenance and failures to abstain. It emits machine-readable reports and can fail CI when quality bounds are not met.

This is independent of an LLM provider or vector database. Connect it to an existing retriever/generator by exporting the three JSON arrays below. It makes no network calls.

## Quick start

Requires Python 3.10+; no external packages or API keys.

```bash
python -m retrieval_eval \
  --docs examples/documents.json \
  --cases examples/cases.json \
  --predictions examples/predictions.json \
  --k 5 --output report.json

python -m unittest discover -s tests -v
```

A CI-quality gate using the synthetic fixture:

```bash
python -m retrieval_eval --docs examples/documents.json \
  --cases examples/cases.json --predictions examples/predictions.json \
  --min decision_accuracy=0.6 --min evidence_recall_at_k=0.5
```

The included predictions contain deliberately flawed answers. Setting `--min decision_accuracy=0.9` produces the same detailed report and exits with status 1; invalid inputs exit with status 2. There is no default passing quality threshold: set one appropriate to your use case. `--output` writes atomically in the destination directory, refuses input-file aliases (including hard links), and rejects output symlinks or non-regular files. A failed replacement leaves the prior report intact. Existing ordinary report files at distinct paths may be replaced. Concurrent hostile filesystem modifications are outside this protection.

## Data contract

Each file is a UTF-8 JSON array of objects. Ambiguous duplicate object keys and non-finite numbers (including overflowing floating-point literals) are rejected instead of silently interpreted. IDs must be unique within each file. Evidence/retrieval/citation arrays are arrays of unique nonempty string IDs.

| File | Example |
| --- | --- |
| Documents | `{"id":"p1","text":"Returns within 30 days."}` |
| Gold benchmark | `{"id":"q1","question":"Return window?","answerable":true,"evidence_ids":["p1"]}` |
| System predictions | `{"id":"q1","answer":"30 days","abstain":false,"retrieved_ids":["p1"],"citation_ids":["p1"]}` |

Predictions must match all benchmark IDs exactly. Retrieval is rank-ordered, scored against the first K entries. Unanswerable cases must have empty gold evidence. Abstained predictions must have an empty answer string and no citations; they may still report retrieved passages. The evaluator intentionally permits unknown IDs in predictions to detect hallucinated provenance. Unknown IDs in the corpus's gold labels are invalid.

### Architecture

```
Corpus JSON ----┐
Gold labels ----┼--> validation --> case-level evidence checks --> metrics + counts
Predictions ----┘                                  |                  |
                                                  v                  v
                                             issue labels      quality gates
                                                                     |
                                                               JSON + exit code
```

- `retrieval_eval/core.py`: validates structure and computes the evidence metrics.
- `retrieval_eval/__main__.py`: CLI parsing, JSON export and quality gates.
- `examples/`: five entirely fabricated questions on a fictional warehouse corpus, with intentionally imperfect outputs.
- `tests/`: unit and real subprocess CLI tests.
- `.github/workflows/test.yml`: configured CI for two Python versions. The remote workflow's execution status must be checked in GitHub after publication.

### Metrics

Rates are between 0 and 1 and rounded to six decimals; undefined denominators produce JSON `null`. Aggregates are micro-averaged over the listed units, except MRR and nDCG, which average the answerable cases equally.

| Metric | Calculation |
| --- | --- |
| Decision accuracy | Correct answer/abstain decisions / total cases |
| Unanswerable abstention rate | Abstentions on unanswerable cases / unanswerable cases |
| Answerable abstention rate | Abstentions on answerable cases / answerable cases (lower is better) |
| Mean reciprocal rank@K | Mean reciprocal rank of the first gold passage among answerable cases; a miss is zero |
| Mean nDCG@K | Mean normalized discounted cumulative gain with binary relevance; higher-ranked gold passages earn more credit, compared to an ideal top-K ranking |
| Evidence recall@K | Gold evidence IDs retrieved within cutoff / all gold evidence IDs |
| Retrieved ID validity@K | Existing corpus IDs in top K / all returned top-K IDs |
| Citation precision | Gold evidence IDs cited / all cited IDs |
| Citation recall | Gold evidence IDs cited / all gold evidence IDs (misses and abstentions count) |
| Citation ID validity | IDs existing in corpus / all cited IDs |
| Citation retrieval consistency@K | Citation IDs present in top K / all cited IDs |
| Exact evidence grounded rate | Answered answerable cases where citations exactly match all gold evidence and appear in top K / answered answerable cases |

MRR and nDCG are null for unanswerable cases; they do not score irrelevant or missing gold labels as useful retrievals. Per-case output identifies faults, with missing evidence IDs and decision correctness. Example evidence recall@5 = 0.5, decision accuracy = 0.6, citation precision = 0.666667. These are scores of the **synthetic fixture**, not actual model performance.

Gate examples: `--min decision_accuracy=0.90` and `--min citation_id_validity=1.0` are lower bounds. Use `--max answerable_abstention_rate=0.2` to express an upper bound for a lower-is-better metric. Bounds are inclusive; both bounds may constrain the same metric as an interval. Duplicate bounds of the same kind and contradictory intervals are input errors. A null metric fails any specified gate. Gates operate on the reported six-decimal values.

### Baseline regression analysis

Export a previous version's predictions using the same benchmark IDs. Compare it with the candidate version without changing either set:

```bash
python -m retrieval_eval --docs examples/documents.json \
  --cases examples/cases.json --predictions candidate.json \
  --baseline-predictions previous.json --k 5
```

The report adds baseline metrics, signed candidate-minus-baseline deltas, and case IDs whose decision correctness or issue labels changed. Null metrics remain null rather than inventing a delta. A positive delta is not automatically an improvement (e.g., false abstention rises if answerable abstention increases). Quality gates still apply to the candidate only. Both inputs must match the same gold-case IDs exactly.

## Scope and limitations

- Gold labels indicate expected passage IDs, not factual verification of each generated claim. A wrong answer can cite the right passage. Human annotation or a separate claim-entailment evaluator is required for semantic correctness.
- Gold evidence is treated as an exact required set: alternate valid passages should be represented explicitly through updated benchmark labels.
- This tool evaluates pre-generated predictions; it does not generate, embed, retrieve or call an LLM itself. It cannot measure answer latency, token usage or cost from these inputs.
- Fixture data is synthetic; results are illustrative, not a deployment or business performance claim.
- Large corpora are loaded into memory. For very large benchmarks, a future streaming input mode would reduce memory use.

## Development note

This educational portfolio prototype was developed with AI assistance. It is suitable as a reproducible evaluation starter, not a claim of production deployment or independent personal authorship.
