"""Abstract base class for all eval metrics."""

from abc import ABC, abstractmethod
from typing import ClassVar

from ..judge import LLMJudge
from ..schema import EvalSample, MetricScore


class BaseMetric(ABC):
    name: ClassVar[str]
    requires_reference: ClassVar[bool] = False

    @abstractmethod
    async def score(self, sample: EvalSample, judge: LLMJudge) -> MetricScore:
        """Compute a score for a single eval sample."""
        ...
