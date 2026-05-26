"""Async batch evaluation runner with concurrency control and live progress."""

import asyncio
import logging
from typing import List, Optional

from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from .config import settings
from .judge import LLMJudge
from .metrics.base import BaseMetric
from .schema import EvalReport, EvalSample, MetricScore, SampleResult

logger = logging.getLogger(__name__)


async def evaluate(
    samples: List[EvalSample],
    metrics: List[BaseMetric],
    judge: Optional[LLMJudge] = None,
    concurrency: Optional[int] = None,
    dataset_path: str = "<inline>",
    threshold: Optional[float] = None,
) -> EvalReport:
    """
    Evaluate all samples against all metrics concurrently.

    Concurrency is bounded by a semaphore — each sample acquires a slot before
    firing its metric coroutines. Within a sample, metric LLM calls run in parallel
    (and within faithfulness/recall, claim verifications also run in parallel).
    Total in-flight LLM calls = concurrency * avg_calls_per_sample.
    """
    judge = judge or LLMJudge()
    limit = concurrency or settings.concurrency
    semaphore = asyncio.Semaphore(limit)

    metric_names = [m.name for m in metrics]

    # Warn if any metric needs reference but samples are missing it
    reference_metrics = [m.name for m in metrics if m.requires_reference]
    if reference_metrics:
        missing_ref = [s.id for s in samples if not s.reference]
        if missing_ref:
            logger.warning(
                "Metrics %s require 'reference'; %d sample(s) lack it: %s",
                reference_metrics,
                len(missing_ref),
                missing_ref[:5],
            )

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        transient=False,
    )
    task_id = progress.add_task("Evaluating", total=len(samples))

    async def eval_one(sample: EvalSample) -> SampleResult:
        async with semaphore:
            scores = {}
            for metric in metrics:
                try:
                    scores[metric.name] = await metric.score(sample, judge)
                except Exception as exc:
                    logger.error("Error scoring %s/%s: %s", sample.id, metric.name, exc)
                    scores[metric.name] = MetricScore(
                        score=0.0,
                        reasoning=f"evaluation error: {exc}",
                        error=True,
                    )
            progress.advance(task_id)
            return SampleResult(sample_id=sample.id, scores=scores)

    with progress:
        results = await asyncio.gather(*[eval_one(s) for s in samples])

    return EvalReport.build(
        results=list(results),
        dataset_path=dataset_path,
        model=settings.judge_model,
        metrics_run=metric_names,
        threshold=threshold,
    )
