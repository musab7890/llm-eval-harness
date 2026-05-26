"""Data models for the evaluation harness."""

import statistics
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class EvalSample(BaseModel):
    """Single unit of evaluation input. Stack-agnostic — no RAG plumbing assumed."""

    id: str
    question: str
    answer: str
    context: List[str] = Field(min_length=1)
    reference: Optional[str] = None
    metadata: Dict[str, Any] = {}

    @field_validator("answer", "question")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v


class ClaimVerdict(BaseModel):
    claim: str
    verdict: str  # "supported" | "not_supported"
    reasoning: str


class MetricScore(BaseModel):
    score: float = Field(default=0.0, description="0.0–1.0 similarity/quality score")
    reasoning: str
    details: Dict[str, Any] = {}
    error: bool = False

    @field_validator("score", mode="before")
    @classmethod
    def clamp(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))


class SampleResult(BaseModel):
    sample_id: str
    scores: Dict[str, MetricScore]

    @property
    def composite(self) -> float:
        valid = [s.score for s in self.scores.values() if not s.error]
        return round(sum(valid) / len(valid), 4) if valid else 0.0


class AggregateStats(BaseModel):
    mean: float
    std: float
    minimum: float
    maximum: float
    count: int
    error_count: int
    raw_scores: List[float]

    @classmethod
    def from_scores(cls, scores: List[float], error_count: int = 0) -> "AggregateStats":
        if not scores:
            return cls(mean=0.0, std=0.0, minimum=0.0, maximum=0.0,
                       count=0, error_count=error_count, raw_scores=[])
        return cls(
            mean=round(statistics.mean(scores), 4),
            std=round(statistics.stdev(scores) if len(scores) > 1 else 0.0, 4),
            minimum=round(min(scores), 4),
            maximum=round(max(scores), 4),
            count=len(scores),
            error_count=error_count,
            raw_scores=scores,
        )

    def pass_rate(self, threshold: float) -> float:
        if not self.raw_scores:
            return 0.0
        return round(sum(1 for s in self.raw_scores if s >= threshold) / len(self.raw_scores), 4)


class EvalReport(BaseModel):
    run_id: str
    timestamp: str
    model: str
    dataset_path: str
    metrics_run: List[str]
    n_samples: int
    threshold: Optional[float]
    aggregate: Dict[str, AggregateStats]
    results: List[SampleResult]

    @classmethod
    def build(
        cls,
        results: List[SampleResult],
        dataset_path: str,
        model: str,
        metrics_run: List[str],
        threshold: Optional[float] = None,
    ) -> "EvalReport":
        from datetime import datetime, timezone
        import uuid

        aggregate: Dict[str, AggregateStats] = {}
        for metric in metrics_run:
            valid_scores = [
                r.scores[metric].score
                for r in results
                if metric in r.scores and not r.scores[metric].error
            ]
            error_count = sum(
                1 for r in results
                if metric in r.scores and r.scores[metric].error
            )
            aggregate[metric] = AggregateStats.from_scores(valid_scores, error_count)

        return cls(
            run_id=str(uuid.uuid4())[:8],
            timestamp=datetime.now(timezone.utc).isoformat(),
            model=model,
            dataset_path=dataset_path,
            metrics_run=metrics_run,
            n_samples=len(results),
            threshold=threshold,
            aggregate=aggregate,
            results=results,
        )

    def failed_threshold(self) -> List[str]:
        """Return metric names that fell below the threshold."""
        if self.threshold is None:
            return []
        return [
            name for name, stats in self.aggregate.items()
            if stats.mean < self.threshold
        ]
