"""
Faithfulness metric — claim decomposition approach.

Pipeline:
  1. Extract atomic factual claims from the answer (one LLM call)
  2. Verify each claim against the full retrieved context (one LLM call per claim)
  3. score = supported_claims / total_claims

This is fundamentally more rigorous than asking for a holistic 0-1 score because:
  - It catches partial hallucination (some claims grounded, others invented)
  - The per-claim verdicts are interpretable and debuggable
  - The score is grounded in discrete evidence, not a model's gestalt judgment
"""

import asyncio
import logging
from typing import ClassVar, List

from ..config import settings
from ..judge import LLMJudge
from ..schema import ClaimVerdict, EvalSample, MetricScore
from .base import BaseMetric

logger = logging.getLogger(__name__)

_EXTRACT_SYSTEM = """\
You are an expert evaluator analyzing AI-generated answers for factual grounding.
Your task is to decompose an answer into its atomic factual claims.

Rules for atomic claims:
- Each claim must be a single, self-contained, verifiable statement
- Do not include meta-statements about what the context says or doesn't say
- Do not include disclaimers, hedges, or opinions
- Do not include restated versions of the same claim
- If the answer contains no verifiable factual claims, return an empty list

Respond with ONLY valid JSON, no markdown fences:
{"claims": ["<claim 1>", "<claim 2>", ...]}"""

_VERIFY_SYSTEM = """\
You are an expert evaluator checking whether a factual claim is supported by a provided context.

A claim is SUPPORTED if it can be directly inferred from explicit statements in the context.
A claim is NOT_SUPPORTED if it:
  - Introduces information absent from the context
  - Makes a more specific assertion than the context warrants
  - Contradicts the context

Be strict: "generally true" or "common knowledge" does not count as supported.

Respond with ONLY valid JSON, no markdown fences:
{"verdict": "supported" | "not_supported", "reasoning": "<one concise sentence>"}"""


class FaithfulnessMetric(BaseMetric):
    name: ClassVar[str] = "faithfulness"

    async def score(self, sample: EvalSample, judge: LLMJudge) -> MetricScore:
        context_text = "\n\n---\n\n".join(sample.context)

        # Step 1: extract claims
        extraction = await judge.call_json(
            system=_EXTRACT_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Answer to decompose:\n\n{sample.answer}\n\n"
                        f"Extract at most {settings.max_claims_per_answer} atomic claims."
                    ),
                }
            ],
            fallback={"claims": []},
            max_tokens=settings.max_judge_tokens,
        )

        claims: List[str] = extraction.get("claims", [])
        if not claims:
            return MetricScore(
                score=1.0,
                reasoning="No verifiable factual claims found in the answer.",
                details={"claims": [], "verdicts": []},
            )

        # Step 2: verify each claim in parallel (bounded by semaphore upstream)
        async def verify(claim: str) -> ClaimVerdict:
            result = await judge.call_json(
                system=_VERIFY_SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Context:\n{context_text}\n\n"
                            f"Claim to verify: {claim}"
                        ),
                    }
                ],
                fallback={"verdict": "not_supported", "reasoning": "parse error"},
                max_tokens=200,
            )
            return ClaimVerdict(
                claim=claim,
                verdict=result.get("verdict", "not_supported"),
                reasoning=result.get("reasoning", ""),
            )

        verdicts = await asyncio.gather(*[verify(c) for c in claims])

        n_supported = sum(1 for v in verdicts if v.verdict == "supported")
        score = round(n_supported / len(verdicts), 4)

        unsupported = [v.claim for v in verdicts if v.verdict != "supported"]
        reasoning = (
            f"{n_supported}/{len(verdicts)} claims supported."
            + (f" Unsupported: {unsupported[:3]}" if unsupported else "")
        )

        return MetricScore(
            score=score,
            reasoning=reasoning,
            details={
                "total_claims": len(verdicts),
                "supported_claims": n_supported,
                "verdicts": [v.model_dump() for v in verdicts],
            },
        )
