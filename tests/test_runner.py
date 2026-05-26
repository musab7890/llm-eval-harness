"""Unit tests for the async runner — metrics mocked."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from eval_harness.schema import EvalReport, EvalSample, MetricScore


def _sample(sample_id: str, **kwargs) -> EvalSample:
    return EvalSample(
        id=sample_id,
        question="Test question?",
        answer="Test answer.",
        context=["Test context."],
        **kwargs,
    )


def _mock_metric(name: str, score: float, error: bool = False):
    metric = MagicMock()
    metric.name = name
    metric.requires_reference = False
    metric.score = AsyncMock(
        return_value=MetricScore(
            score=score,
            reasoning="mocked",
            error=error,
        )
    )
    return metric


def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


def test_runner_produces_report_with_correct_shape():
    from eval_harness.runner import evaluate

    samples = [_sample("s1"), _sample("s2"), _sample("s3")]
    metrics = [_mock_metric("faithfulness", 0.8), _mock_metric("answer_relevancy", 0.6)]

    report = run(
        evaluate(
            samples=samples,
            metrics=metrics,
            judge=MagicMock(),
            concurrency=2,
            dataset_path="test.jsonl",
            threshold=0.7,
        )
    )

    assert isinstance(report, EvalReport)
    assert report.n_samples == 3
    assert set(report.metrics_run) == {"faithfulness", "answer_relevancy"}
    assert len(report.results) == 3
    assert "faithfulness" in report.aggregate
    assert "answer_relevancy" in report.aggregate


def test_runner_aggregate_mean():
    from eval_harness.runner import evaluate

    samples = [_sample("s1"), _sample("s2")]
    # s1 gets 0.9, s2 gets 0.7 → mean 0.8
    call_count = [0]

    async def score_side_effect(sample, judge):
        call_count[0] += 1
        return MetricScore(score=0.9 if sample.id == "s1" else 0.7, reasoning="ok")

    metric = MagicMock()
    metric.name = "faithfulness"
    metric.requires_reference = False
    metric.score = score_side_effect

    report = run(
        evaluate(samples=samples, metrics=[metric], judge=MagicMock())
    )

    assert abs(report.aggregate["faithfulness"].mean - 0.8) < 1e-3


def test_runner_errors_dont_crash_batch():
    from eval_harness.runner import evaluate

    samples = [_sample("s1"), _sample("s2")]

    async def raise_on_s1(sample, judge):
        if sample.id == "s1":
            raise RuntimeError("simulated failure")
        return MetricScore(score=0.9, reasoning="ok")

    metric = MagicMock()
    metric.name = "faithfulness"
    metric.requires_reference = False
    metric.score = raise_on_s1

    report = run(
        evaluate(samples=samples, metrics=[metric], judge=MagicMock())
    )

    assert report.n_samples == 2
    s1_result = next(r for r in report.results if r.sample_id == "s1")
    assert s1_result.scores["faithfulness"].error is True
    assert report.aggregate["faithfulness"].error_count == 1


def test_runner_threshold_detection():
    from eval_harness.runner import evaluate

    samples = [_sample("s1")]
    metrics = [_mock_metric("faithfulness", 0.4)]

    report = run(
        evaluate(
            samples=samples,
            metrics=metrics,
            judge=MagicMock(),
            threshold=0.7,
        )
    )

    assert "faithfulness" in report.failed_threshold()


def test_runner_respects_concurrency():
    """Verify semaphore allows concurrent execution — all samples complete."""
    from eval_harness.runner import evaluate

    samples = [_sample(f"s{i}") for i in range(10)]
    metrics = [_mock_metric("faithfulness", 0.75)]

    report = run(
        evaluate(
            samples=samples,
            metrics=metrics,
            judge=MagicMock(),
            concurrency=3,
        )
    )

    assert report.n_samples == 10
    assert len(report.results) == 10
