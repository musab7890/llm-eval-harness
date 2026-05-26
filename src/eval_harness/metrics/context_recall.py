"""
Context Recall metric — reference-based fact attribution.

Requires: sample.reference (ground-truth answer)

Pipeline:
  1. Extract atomic facts from the reference answer (one LLM call)
  2. For each fact, ask: can this fact be attributed to the retrieved context? (N LLM calls)
  3. score = attributable_facts / total_facts

Interpretation:
  High recall → the retrieval pipeline fetched everything needed to reconstruct the answer.
  Low recall → the retriever missed relevant chunks; the generator is flying blind on some facts.

This metric diagnoses retrieval *coverage*, independent of generation quality.
Compare with context_precision (which diagnoses retrieval *noise*).
"""

import asyncio
import logging
from typing import ClassVar, List

from ..judge import LLMJudge
from ..schema import EvalSample, MetricScore
from .base import BaseMetric

logger = logging.getLogger(__name__)

_EXTRACT_SYSTEM = """\
You are decomposing a reference answer into its atomic factual claims.
Each claim should be a single, self-contained, verifiable statement.

Respond with ONLY valid JSON, no markdown fences:
{"facts": ["<fact 1>", "<fact 2>", ...]}"""

_ATTRIBUTE_SYSTEM = """\
You are evaluating whether a factual statement can be attributed to a retrieved context.
A fact is ATTRIBUTABLE if it is explicitly stated or directly inferable from the context.
A fact is NOT_ATTRIBUTABLE if the context does not contain the information needed to support it.

Respond with ONLY valid JSON, no markdown fences:
{"attributable": true | false, "reasoning": "<one concise sentence>"}"""


class ContextRecallMetric(BaseMetric):
    name: ClassVar[str] = "context_recall"
    requires_reference: ClassVar[bool] = True

    async def score(self, sample: EvalSample, judge: LLMJudge) -> MetricScore:
        if not sample.reference:
            return MetricScore(
                score=0.0,
                reasoning="context_recall requires a reference answer; none provided.",
                error=True,
            )

        context_text = "\n\n---\n\n".join(sample.context)

        # Step 1: extract facts from reference
        extraction = await judge.call_json(
            system=_EXTRACT_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": f"Reference answer to decompose:\n\n{sample.reference}",
                }
            ],
            fallback={"facts": []},
            max_tokens=512,
        )

        facts: List[str] = extraction.get("facts", [])
        if not facts:
            return MetricScore(
                score=1.0,
                reasoning="No attributable facts found in the reference answer.",
                details={"facts": [], "attribution": []},
            )

        # Step 2: check attribution for each fact in parallel
        async def attribute(fact: str) -> bool:
            result = await judge.call_json(
                system=_ATTRIBUTE_SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Context:\n{context_text}\n\n"
                            f"Fact to attribute: {fact}"
                        ),
                    }
                ],
                fallback={"attributable": False, "reasoning": "parse error"},
                max_tokens=200,
            )
            return bool(result.get("attributable", False))

        attribution = await asyncio.gather(*[attribute(f) for f in facts])

        n_attributed = sum(attribution)
        score = round(n_attributed / len(facts), 4)

        missing = [f for f, a in zip(facts, attribution) if not a]
        reasoning = (
            f"{n_attributed}/{len(facts)} reference facts attributable to retrieved context."
            + (f" Missing: {missing[:2]}" if missing else "")
        )

        return MetricScore(
            score=score,
            reasoning=reasoning,
            details={
                "total_facts": len(facts),
                "attributed_facts": n_attributed,
                "attribution": [
                    {"fact": f, "attributed": a}
                    for f, a in zip(facts, attribution)
                ],
            },
        )
