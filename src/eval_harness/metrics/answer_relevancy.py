"""
Answer Relevancy metric — question reverse-engineering approach (RAGAS-inspired).

Pipeline:
  1. Generate N questions that the answer most directly responds to (one LLM call)
  2. Score semantic similarity between each generated question and the original (N LLM calls)
  3. score = mean similarity across N generated questions

Why this approach over a holistic "is this relevant 0-1?" score:
  - Anchors the score in concrete, interpretable artifacts (the generated questions)
  - An answer that drifts off-topic generates questions semantically distant from the original
  - Penalizes answers that are accurate but answer a different question than was asked
  - Robust to paraphrase — the score captures semantic overlap, not surface match
"""

import asyncio
import logging
from typing import ClassVar, List

from ..config import settings
from ..judge import LLMJudge
from ..schema import EvalSample, MetricScore
from .base import BaseMetric

logger = logging.getLogger(__name__)

_GENERATE_SYSTEM = """\
You are an expert evaluator analyzing AI-generated answers.
Given an answer, generate the questions that this answer most directly and completely responds to.

Rules:
- Each question should be distinct — cover different aspects of the answer
- Questions should be phrased naturally, as a user would ask them
- Do not generate trivial yes/no questions
- Focus on questions for which this answer would be a high-quality response

Respond with ONLY valid JSON, no markdown fences:
{"questions": ["<question 1>", "<question 2>", ...]}"""

_SIMILARITY_SYSTEM = """\
You are scoring semantic similarity between two questions.
Two questions are semantically similar if they are asking for the same information,
even if phrased differently. Score on a scale of 0.0 to 1.0:
  1.0 = identical meaning
  0.7-0.9 = closely related, same core information need
  0.4-0.6 = partially overlapping topics
  0.0-0.3 = different topics or unrelated information needs

Respond with ONLY valid JSON, no markdown fences:
{"similarity": <float 0.0-1.0>, "reasoning": "<one concise sentence>"}"""


class AnswerRelevancyMetric(BaseMetric):
    name: ClassVar[str] = "answer_relevancy"

    async def score(self, sample: EvalSample, judge: LLMJudge) -> MetricScore:
        # Step 1: generate reverse questions
        generation = await judge.call_json(
            system=_GENERATE_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Answer:\n{sample.answer}\n\n"
                        f"Generate {settings.relevancy_questions} questions "
                        "this answer most directly responds to."
                    ),
                }
            ],
            fallback={"questions": []},
            max_tokens=settings.max_judge_tokens,
        )

        generated_questions: List[str] = generation.get("questions", [])
        if not generated_questions:
            return MetricScore(
                score=0.0,
                reasoning="Could not generate reverse questions from the answer.",
                error=True,
            )

        # Step 2: score similarity of each generated question vs. original
        async def similarity(gen_q: str) -> float:
            result = await judge.call_json(
                system=_SIMILARITY_SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Original question: {sample.question}\n"
                            f"Generated question: {gen_q}"
                        ),
                    }
                ],
                fallback={"similarity": 0.0, "reasoning": "parse error"},
                max_tokens=200,
            )
            raw = result.get("similarity", 0.0)
            return max(0.0, min(1.0, float(raw)))

        similarities = await asyncio.gather(*[similarity(q) for q in generated_questions])
        score = round(sum(similarities) / len(similarities), 4)

        return MetricScore(
            score=score,
            reasoning=(
                f"Mean similarity of {len(generated_questions)} reverse-generated questions "
                f"to original: {score:.3f}."
            ),
            details={
                "original_question": sample.question,
                "generated_questions": generated_questions,
                "similarities": list(similarities),
            },
        )
