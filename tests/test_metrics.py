"""Unit tests for metric logic — all LLM calls mocked."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from eval_harness.schema import EvalSample


def _sample(**kwargs) -> EvalSample:
    defaults = dict(
        id="t001",
        question="What is the URLLC latency requirement?",
        answer="URLLC requires 0.5ms user plane latency per 3GPP spec.",
        context=["URLLC requires 0.5ms user plane latency (UL and DL)."],
        reference="URLLC user plane latency is 0.5ms.",
    )
    return EvalSample(**{**defaults, **kwargs})


def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


# ── Faithfulness ───────────────────────────────────────────────────────────────

def test_faithfulness_all_supported():
    from eval_harness.metrics.faithfulness import FaithfulnessMetric

    judge = MagicMock()
    judge.call_json = AsyncMock(side_effect=[
        {"claims": ["URLLC requires 0.5ms latency."]},
        {"verdict": "supported", "reasoning": "Directly in context."},
    ])

    metric = FaithfulnessMetric()
    result = run(metric.score(_sample(), judge))

    assert result.score == 1.0
    assert result.details["supported_claims"] == 1
    assert result.details["total_claims"] == 1


def test_faithfulness_partial_hallucination():
    from eval_harness.metrics.faithfulness import FaithfulnessMetric

    judge = MagicMock()
    judge.call_json = AsyncMock(side_effect=[
        {"claims": ["URLLC latency is 0.5ms.", "NR uses 64 HARQ processes for mmWave."]},
        {"verdict": "supported", "reasoning": "In context."},
        {"verdict": "not_supported", "reasoning": "Not in context."},
    ])

    metric = FaithfulnessMetric()
    result = run(metric.score(_sample(), judge))

    assert result.score == 0.5
    assert result.details["supported_claims"] == 1
    assert result.details["total_claims"] == 2


def test_faithfulness_no_claims_returns_perfect():
    from eval_harness.metrics.faithfulness import FaithfulnessMetric

    judge = MagicMock()
    judge.call_json = AsyncMock(return_value={"claims": []})

    metric = FaithfulnessMetric()
    result = run(metric.score(_sample(), judge))

    assert result.score == 1.0
    assert not result.error


# ── Answer Relevancy ───────────────────────────────────────────────────────────

def test_answer_relevancy_high():
    from eval_harness.metrics.answer_relevancy import AnswerRelevancyMetric

    judge = MagicMock()
    judge.call_json = AsyncMock(side_effect=[
        {"questions": ["What latency does URLLC require?", "What is the URLLC user plane latency?"]},
        {"similarity": 0.92, "reasoning": "Same question."},
        {"similarity": 0.88, "reasoning": "Very similar."},
    ])

    metric = AnswerRelevancyMetric()
    result = run(metric.score(_sample(), judge))

    assert result.score == pytest.approx(0.9, abs=0.05)
    assert "generated_questions" in result.details


def test_answer_relevancy_low():
    from eval_harness.metrics.answer_relevancy import AnswerRelevancyMetric

    judge = MagicMock()
    judge.call_json = AsyncMock(side_effect=[
        {"questions": ["How does network slicing work?", "What is an S-NSSAI?"]},
        {"similarity": 0.1, "reasoning": "Different topic."},
        {"similarity": 0.15, "reasoning": "Unrelated."},
    ])

    metric = AnswerRelevancyMetric()
    result = run(metric.score(_sample(), judge))

    assert result.score < 0.3


def test_answer_relevancy_no_questions_returns_error():
    from eval_harness.metrics.answer_relevancy import AnswerRelevancyMetric

    judge = MagicMock()
    judge.call_json = AsyncMock(return_value={"questions": []})

    metric = AnswerRelevancyMetric()
    result = run(metric.score(_sample(), judge))

    assert result.error is True


# ── Context Precision ──────────────────────────────────────────────────────────

def test_context_precision_all_useful():
    from eval_harness.metrics.context_precision import ContextPrecisionMetric

    sample = _sample(context=["chunk A", "chunk B"])
    judge = MagicMock()
    judge.call_json = AsyncMock(side_effect=[
        {"useful": True, "reasoning": "Relevant."},
        {"useful": True, "reasoning": "Relevant."},
    ])

    metric = ContextPrecisionMetric()
    result = run(metric.score(sample, judge))

    assert result.score == 1.0
    assert result.details["precision@1"] == 1.0
    assert result.details["precision@2"] == 1.0


def test_context_precision_partial():
    from eval_harness.metrics.context_precision import ContextPrecisionMetric

    sample = _sample(context=["relevant", "irrelevant", "irrelevant"])
    judge = MagicMock()
    judge.call_json = AsyncMock(side_effect=[
        {"useful": True},
        {"useful": False},
        {"useful": False},
    ])

    metric = ContextPrecisionMetric()
    result = run(metric.score(sample, judge))

    assert abs(result.score - 1 / 3) < 0.01


# ── Context Recall ─────────────────────────────────────────────────────────────

def test_context_recall_full():
    from eval_harness.metrics.context_recall import ContextRecallMetric

    judge = MagicMock()
    judge.call_json = AsyncMock(side_effect=[
        {"facts": ["URLLC latency is 0.5ms."]},
        {"attributable": True, "reasoning": "In context."},
    ])

    metric = ContextRecallMetric()
    result = run(metric.score(_sample(), judge))

    assert result.score == 1.0


def test_context_recall_missing_reference():
    from eval_harness.metrics.context_recall import ContextRecallMetric

    sample = _sample(reference=None)
    judge = MagicMock()

    metric = ContextRecallMetric()
    result = run(metric.score(sample, judge))

    assert result.error is True
    assert result.score == 0.0


def test_context_recall_partial():
    from eval_harness.metrics.context_recall import ContextRecallMetric

    judge = MagicMock()
    judge.call_json = AsyncMock(side_effect=[
        {"facts": ["Fact A.", "Fact B.", "Fact C."]},
        {"attributable": True},
        {"attributable": False},
        {"attributable": True},
    ])

    metric = ContextRecallMetric()
    result = run(metric.score(_sample(), judge))

    assert abs(result.score - 2 / 3) < 0.01
