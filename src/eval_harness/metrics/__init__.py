"""Metric registry — maps name strings to metric classes."""

from typing import Dict, List, Type

from .answer_relevancy import AnswerRelevancyMetric
from .base import BaseMetric
from .context_precision import ContextPrecisionMetric
from .context_recall import ContextRecallMetric
from .faithfulness import FaithfulnessMetric

REGISTRY: Dict[str, Type[BaseMetric]] = {
    FaithfulnessMetric.name: FaithfulnessMetric,
    AnswerRelevancyMetric.name: AnswerRelevancyMetric,
    ContextPrecisionMetric.name: ContextPrecisionMetric,
    ContextRecallMetric.name: ContextRecallMetric,
}

ALL_METRICS = list(REGISTRY.keys())


def get_metrics(names: List[str]) -> List[BaseMetric]:
    """Instantiate metrics by name. Raises ValueError for unknown names."""
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown metric(s): {unknown}. Available: {ALL_METRICS}"
        )
    return [REGISTRY[name]() for name in names]


__all__ = [
    "REGISTRY",
    "ALL_METRICS",
    "get_metrics",
    "BaseMetric",
    "FaithfulnessMetric",
    "AnswerRelevancyMetric",
    "ContextPrecisionMetric",
    "ContextRecallMetric",
]
