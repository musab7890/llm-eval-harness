"""Async LLM judge with prompt caching, retry/backoff, and structured JSON output."""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

import anthropic
from anthropic import AsyncAnthropic

from .config import settings

logger = logging.getLogger(__name__)


class JudgeError(Exception):
    pass


class LLMJudge:
    """
    Wraps AsyncAnthropic with:
      - Prompt caching on system messages (ephemeral cache_control)
      - Exponential backoff on rate-limit and transient API errors
      - Structured JSON extraction with graceful fallback
    """

    def __init__(self) -> None:
        if not settings.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example → .env and add your key."
            )
        self._client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        self._model = settings.judge_model
        self._temperature = settings.judge_temperature

    async def call(
        self,
        system: str,
        messages: List[Dict[str, str]],
        max_tokens: int = 512,
    ) -> str:
        """
        Make a judge call. Returns the raw text content.
        System prompt is marked for prompt caching — repeated calls with the
        same system string reuse the cached prefix (saves ~90% of system prompt tokens).
        """
        system_block = [
            {
                "type": "text",
                "text": system,
                "cache_control": {"type": "ephemeral"},
            }
        ]

        for attempt in range(settings.max_retries):
            try:
                resp = await self._client.messages.create(
                    model=self._model,
                    max_tokens=max_tokens,
                    temperature=self._temperature,
                    system=system_block,
                    messages=messages,
                )
                return resp.content[0].text.strip()

            except anthropic.RateLimitError:
                delay = settings.retry_base_delay * (2 ** attempt)
                logger.warning("Rate limited; retrying in %.1fs (attempt %d)", delay, attempt + 1)
                await asyncio.sleep(delay)

            except anthropic.APIStatusError as exc:
                if exc.status_code >= 500:
                    delay = settings.retry_base_delay * (2 ** attempt)
                    logger.warning("Server error %d; retrying in %.1fs", exc.status_code, delay)
                    await asyncio.sleep(delay)
                else:
                    raise JudgeError(f"API error {exc.status_code}: {exc.message}") from exc

        raise JudgeError(f"Max retries ({settings.max_retries}) exceeded")

    async def call_json(
        self,
        system: str,
        messages: List[Dict[str, str]],
        fallback: Dict[str, Any],
        max_tokens: int = 512,
    ) -> Dict[str, Any]:
        """Call the judge and parse the response as JSON. Returns fallback on parse failure."""
        raw = await self.call(system=system, messages=messages, max_tokens=max_tokens)
        raw = raw.strip()
        # Strip markdown fences if the model wraps output despite instructions
        if raw.startswith("```"):
            lines = raw.splitlines()
            raw = "\n".join(
                line for line in lines
                if not line.startswith("```")
            )
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Failed to parse judge JSON: %r — using fallback", raw[:200])
            return fallback
