"""
Context Precision metric — per-chunk usefulness scoring.

Pipeline:
  For each retrieved context chunk, ask the judge:
    "Given this question and answer, was this chunk necessary?"
  score = useful_chunks / total_chunks

Interpretation:
  High precision → the retriever fetched mostly on-topic chunks.
  Low precision → the retriever over-fetched; noise dilutes the relevant context,
                  wastes prompt tokens, and risks confusing the generator.

Note: precision@k ordering also computed in details — useful for evaluating
re-ranking strategies where you care about whether good chunks came first.
"""

import asyncio
import logging
from typing import ClassVar

from ..judge import LLMJudge
from ..schema import EvalSample, MetricScore
from .base import BaseMetric

logger = logging.getLogger(__name__)

_SYSTEM = """\
You are evaluating the quality of context retrieval for a RAG (Retrieval-Augmented Generation) system.
Given a question, an answer, and a single retrieved context chunk, determine whether
the chunk was actually useful for producing the answer.

A chunk is USEFUL if:
  - It contains information that directly contributed to the answer's content
  - The answer would be meaningfully worse without this chunk

A chunk is NOT_USEFUL if:
  - The answer's content could be produced from the other chunks alone
  - The chunk is off-topic relative to the question

Respond with ONLY valid JSON, no markdown fences:
{"useful": true | false, "reasoning": "<one concise sentence>"}"""


class ContextPrecisionMetric(BaseMetric):
    name: ClassVar[str] = "context_precision"

    async def score(self, sample: EvalSample, judge: LLMJudge) -> MetricScore:
        async def check_chunk(chunk: str, idx: int) -> bool:
            result = await judge.call_json(
                system=_SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Question: {sample.question}\n\n"
                            f"Answer: {sample.answer}\n\n"
                            f"Context Chunk (#{idx + 1}):\n{chunk}"
                        ),
                    }
                ],
                fallback={"useful": False, "reasoning": "parse error"},
                max_tokens=200,
            )
            return bool(result.get("useful", False))

        usefulness = await asyncio.gather(
            *[check_chunk(chunk, i) for i, chunk in enumerate(sample.context)]
        )

        n_useful = sum(usefulness)
        total = len(usefulness)
        score = round(n_useful / total, 4) if total > 0 else 0.0

        # Precision@k: among the first k chunks, what fraction were useful?
        precision_at_k = {
            f"precision@{k}": round(
                sum(usefulness[:k]) / k, 4
            )
            for k in range(1, total + 1)
        }

        return MetricScore(
            score=score,
            reasoning=f"{n_useful}/{total} retrieved chunks were useful for the answer.",
            details={
                "per_chunk_useful": list(usefulness),
                **precision_at_k,
            },
        )
