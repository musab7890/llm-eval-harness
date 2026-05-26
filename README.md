# LLM Eval Harness

**Stack-agnostic RAG evaluation framework. RAGAS-style metrics, no RAGAS dependency.**

Give it `(question, answer, context)` tuples, get back structured metric scores with per-sample breakdowns, aggregate statistics, and CI-friendly exit codes.

---

## Metrics

| Metric | Approach | Needs Reference |
|---|---|---|
| `faithfulness` | Claim decomposition — extract atomic claims, verify each against context, score = supported/total | No |
| `answer_relevancy` | Question reverse-engineering — generate N questions the answer addresses, score mean semantic similarity to original | No |
| `context_precision` | Per-chunk usefulness — for each retrieved chunk, ask: was this necessary? score = useful/total | No |
| `context_recall` | Fact attribution — extract facts from reference, check each is attributable to context | Yes |

**Why claim decomposition for faithfulness instead of a holistic score?**
A holistic "rate faithfulness 0-1" prompt masks partial hallucination. A single fabricated claim in an otherwise grounded answer gets diluted into a 0.85 rather than being flagged specifically. Decomposition exposes exactly which claims failed, making the metric actionable.

**Why question reverse-engineering for relevancy?**
An answer can be 100% faithful to context but still not answer the question asked — it might address a related but different question. Reverse-engineering the implied question and measuring its similarity to the original catches this case. A drifted answer generates questions semantically distant from the original.

---

## Architecture

```
src/eval_harness/
├── config.py          pydantic-settings, env-driven
├── schema.py          EvalSample · MetricScore · SampleResult · AggregateStats · EvalReport
├── judge.py           AsyncAnthropic with prompt caching, retry/backoff, JSON parsing
├── metrics/
│   ├── base.py        BaseMetric ABC
│   ├── faithfulness.py
│   ├── answer_relevancy.py
│   ├── context_precision.py
│   └── context_recall.py
├── runner.py          asyncio.Semaphore concurrency + Rich progress
└── reporter.py        Rich terminal table + regression diff + JSON export

eval.py                CLI entry point (run / compare / metrics subcommands)
datasets/              JSONL eval datasets
tests/                 28 unit tests, all LLM calls mocked
```

### Key engineering decisions

- **Async with semaphore**: LLM judge calls run concurrently across samples. Within faithfulness/recall, claim verifications also run in parallel. Total in-flight requests = `concurrency × avg_calls_per_sample`.
- **Prompt caching**: All judge system prompts use Anthropic's `cache_control: {type: ephemeral}`. On repeated evaluations of the same metric, system prompt tokens are served from cache.
- **Retry with backoff**: `RateLimitError` → exponential backoff. 5xx server errors → retry up to `max_retries`. Other API errors fail fast with a clear message.
- **Temperature 0**: All judge calls use `temperature=0.0` for deterministic, reproducible scores.
- **Metric registry**: New metrics are added by subclassing `BaseMetric`, implementing `async score()`, and registering in `metrics/__init__.py`. No changes needed to the runner, reporter, or CLI.

---

## Setup

```bash
cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env

pip install -r requirements.txt
```

---

## Usage

### Run evaluation

```bash
python eval.py run --dataset datasets/telecom_rag_eval.jsonl
```

```bash
# With options
python eval.py run \
  --dataset datasets/telecom_rag_eval.jsonl \
  --metrics faithfulness,answer_relevancy,context_precision \
  --threshold 0.7 \
  --output results/run_001.json \
  --concurrency 5
```

```bash
# Quick smoke-test on first 3 samples
python eval.py run --dataset datasets/telecom_rag_eval.jsonl --limit 3
```

Exit codes: `0` = all metrics above threshold (or no threshold set), `1` = threshold breach, `2` = input/config error.

### Regression detection

```bash
python eval.py compare results/run_a.json results/run_b.json --threshold 0.65
```

Prints a delta table. Exits `1` if any metric dropped below threshold in run B.

### List available metrics

```bash
python eval.py metrics
```

---

## Dataset format (JSONL)

One JSON object per line:

```json
{
  "id": "q001",
  "question": "What are the URLLC latency requirements?",
  "answer": "URLLC requires 0.5ms user plane latency...",
  "context": ["chunk text 1", "chunk text 2"],
  "reference": "optional ground truth for context_recall",
  "metadata": {}
}
```

`context` is a `List[str]` of raw chunk texts — no RAG plumbing, no vector scores. The harness is stack-agnostic.

---

## Tests

```bash
python -m pytest tests/ -v
# 28 tests, all LLM calls mocked — no API key needed
```

---

## CI integration (GitHub Actions)

```yaml
- name: Eval RAG quality gate
  env:
    ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
  run: |
    python eval.py run \
      --dataset datasets/telecom_rag_eval.jsonl \
      --metrics faithfulness,answer_relevancy \
      --threshold 0.70 \
      --output results/ci_run.json
  # Fails the workflow if faithfulness or answer_relevancy drops below 0.70
```
