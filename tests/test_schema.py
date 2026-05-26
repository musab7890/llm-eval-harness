"""Unit tests for schema models — no LLM calls."""

import pytest
from pydantic import ValidationError

from eval_harness.schema import AggregateStats, EvalReport, EvalSample, MetricScore, SampleResult


def make_sample(**kwargs) -> EvalSample:
    defaults = dict(
        id="t001",
        question="What is URLLC?",
        answer="URLLC requires 0.5ms latency.",
        context=["URLLC requires 0.5ms user plane latency."],
    )
    return EvalSample(**{**defaults, **kwargs})


def test_eval_sample_rejects_empty_question():
    with pytest.raises(ValidationError):
        make_sample(question="   ")


def test_eval_sample_rejects_empty_answer():
    with pytest.raises(ValidationError):
        make_sample(answer="")


def test_eval_sample_rejects_empty_context():
    with pytest.raises(ValidationError):
        make_sample(context=[])


def test_metric_score_clamps_above_one():
    score = MetricScore(score=1.5, reasoning="test")
    assert score.score == 1.0


def test_metric_score_clamps_below_zero():
    score = MetricScore(score=-0.3, reasoning="test")
    assert score.score == 0.0


def test_sample_result_composite_excludes_errors():
    result = SampleResult(
        sample_id="t001",
        scores={
            "faithfulness": MetricScore(score=0.8, reasoning="ok"),
            "answer_relevancy": MetricScore(score=0.0, reasoning="error", error=True),
        },
    )
    assert result.composite == 0.8


def test_aggregate_stats_mean_std():
    stats = AggregateStats.from_scores([0.9, 0.8, 0.7])
    assert abs(stats.mean - 0.8) < 1e-3
    assert stats.minimum == 0.7
    assert stats.maximum == 0.9
    assert stats.count == 3


def test_aggregate_stats_pass_rate():
    stats = AggregateStats.from_scores([0.9, 0.6, 0.8, 0.5])
    assert stats.pass_rate(0.7) == 0.5  # 2/4 above 0.7


def test_aggregate_stats_empty():
    stats = AggregateStats.from_scores([])
    assert stats.mean == 0.0
    assert stats.pass_rate(0.7) == 0.0


def test_eval_report_failed_threshold():
    results = [
        SampleResult(
            sample_id="t001",
            scores={
                "faithfulness": MetricScore(score=0.9, reasoning="ok"),
                "answer_relevancy": MetricScore(score=0.4, reasoning="low"),
            },
        )
    ]
    report = EvalReport.build(
        results=results,
        dataset_path="test.jsonl",
        model="claude-sonnet-4-6",
        metrics_run=["faithfulness", "answer_relevancy"],
        threshold=0.7,
    )
    failed = report.failed_threshold()
    assert "faithfulness" not in failed
    assert "answer_relevancy" in failed


def test_eval_report_no_threshold():
    results = [
        SampleResult(
            sample_id="t001",
            scores={"faithfulness": MetricScore(score=0.2, reasoning="bad")},
        )
    ]
    report = EvalReport.build(
        results=results,
        dataset_path="test.jsonl",
        model="claude-sonnet-4-6",
        metrics_run=["faithfulness"],
        threshold=None,
    )
    assert report.failed_threshold() == []


def test_eval_report_json_roundtrip():
    results = [
        SampleResult(
            sample_id="t001",
            scores={"faithfulness": MetricScore(score=0.85, reasoning="good")},
        )
    ]
    report = EvalReport.build(
        results=results,
        dataset_path="test.jsonl",
        model="claude-sonnet-4-6",
        metrics_run=["faithfulness"],
    )
    json_str = report.model_dump_json()
    restored = EvalReport.model_validate_json(json_str)
    assert restored.run_id == report.run_id
    assert restored.aggregate["faithfulness"].mean == report.aggregate["faithfulness"].mean
