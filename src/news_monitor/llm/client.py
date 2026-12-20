"""DeepSeek OpenAI-compatible client wrapper with retries and token observability."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal, TypeVar

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from news_monitor.config import AppConfig
from news_monitor.logging_utils import TokenUsageLogger, estimate_deepseek_flash_cost
from news_monitor.models import (
    LlmAuthOrBalanceError,
    LlmFatalError,
    LlmResponseValidationError,
    LlmTransientError,
    TokenUsageRecord,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_RESPONSE_SNIPPET_LIMIT = 300


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _safe_snippet(value: object, limit: int = _RESPONSE_SNIPPET_LIMIT) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    return text[:limit]


def _usage_int(usage: Any, name: str) -> int | None:
    if usage is None:
        return None
    if isinstance(usage, dict):
        value = usage.get(name)
    else:
        value = getattr(usage, name, None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _details_value(usage: Any, details_name: str, field_name: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        details = usage.get(details_name)
    else:
        details = getattr(usage, details_name, None)
    if details is None:
        return 0
    if isinstance(details, dict):
        value = details.get(field_name)
    else:
        value = getattr(details, field_name, None)
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _extract_token_counts(usage: Any) -> dict[str, int]:
    prompt_tokens = _usage_int(usage, "prompt_tokens") or 0
    completion_tokens = _usage_int(usage, "completion_tokens") or 0
    total_tokens = _usage_int(usage, "total_tokens")
    if total_tokens is None:
        total_tokens = prompt_tokens + completion_tokens

    cache_hit = _usage_int(usage, "prompt_cache_hit_tokens")
    if cache_hit is None:
        cache_hit = _details_value(usage, "prompt_tokens_details", "cached_tokens")
    cache_hit = max(0, cache_hit)

    cache_miss = _usage_int(usage, "prompt_cache_miss_tokens")
    if cache_miss is None:
        cache_miss = max(0, prompt_tokens - cache_hit)
    cache_miss = max(0, cache_miss)

    reasoning_tokens = _details_value(usage, "completion_tokens_details", "reasoning_tokens")

    return {
        "prompt_tokens": max(0, prompt_tokens),
        "completion_tokens": max(0, completion_tokens),
        "total_tokens": max(0, total_tokens),
        "prompt_cache_hit_tokens": cache_hit,
        "prompt_cache_miss_tokens": cache_miss,
        "reasoning_tokens": max(0, reasoning_tokens),
    }


class DeepSeekClient:
    """Wrapper around the official OpenAI SDK for DeepSeek JSON calls."""

    def __init__(
        self,
        config: AppConfig,
        api_key: str,
        usage_logger: TokenUsageLogger | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        client: Any | None = None,
        openai_client: Any | None = None,
    ) -> None:
        self.config = config
        self.usage_logger = usage_logger
        self._sleep = sleep_fn
        provided_client = client if client is not None else openai_client
        if provided_client is not None:
            self.client = provided_client
        else:
            self.client = OpenAI(
                api_key=api_key,
                base_url=config.llm.base_url,
                timeout=config.llm.request_timeout_seconds,
                max_retries=0,
            )

    def _extra_body(self, thinking_enabled: bool) -> dict[str, Any]:
        if thinking_enabled:
            return {
                "thinking": {"type": "enabled"},
                "reasoning_effort": "low",
            }
        return {"thinking": {"type": "disabled"}}

    def _record_usage(
        self,
        response: Any,
        *,
        stage: Literal["pass1_filter", "pass2_synthesis"],
        thinking_enabled: bool,
        batch_index: int | None,
        latency_ms: int,
    ) -> None:
        if self.usage_logger is None:
            return
        counts = _extract_token_counts(getattr(response, "usage", None))
        peak_cost, off_peak_cost = estimate_deepseek_flash_cost(
            counts["prompt_cache_hit_tokens"],
            counts["prompt_cache_miss_tokens"],
            counts["completion_tokens"],
        )
        record = TokenUsageRecord(
            timestamp=_utc_now_iso(),
            run_id=self.usage_logger.run_id,
            stage=stage,
            batch_index=batch_index,
            model=self.config.llm.model,
            thinking_enabled=thinking_enabled,
            prompt_tokens=counts["prompt_tokens"],
            prompt_cache_hit_tokens=counts["prompt_cache_hit_tokens"],
            prompt_cache_miss_tokens=counts["prompt_cache_miss_tokens"],
            completion_tokens=counts["completion_tokens"],
            reasoning_tokens=counts["reasoning_tokens"],
            total_tokens=counts["total_tokens"],
            latency_ms=max(0, latency_ms),
            estimated_cost_usd_peak=peak_cost,
            estimated_cost_usd_off_peak=off_peak_cost,
        )
        self.usage_logger.log_call(record)

    @staticmethod
    def _is_auth_or_balance_error(exc: Exception) -> bool:
        if isinstance(exc, AuthenticationError):
            return True
        if isinstance(exc, APIStatusError):
            return exc.status_code in {401, 402}
        return False

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
            return True
        if isinstance(exc, APIStatusError):
            return exc.status_code == 429 or exc.status_code >= 500
        return False

    def _create_with_retries(
        self,
        *,
        messages: list[dict[str, str]],
        max_tokens: int,
        thinking_enabled: bool,
        stage: Literal["pass1_filter", "pass2_synthesis"],
        batch_index: int | None,
    ) -> Any:
        max_retries = self.config.llm.max_retries
        extra_body = self._extra_body(thinking_enabled)

        for attempt in range(max_retries + 1):
            started = time.monotonic()
            try:
                response = self.client.chat.completions.create(
                    model=self.config.llm.model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    max_tokens=max_tokens,
                    extra_body=extra_body,
                )
            except Exception as exc:  # noqa: BLE001 - classified below
                if self._is_auth_or_balance_error(exc):
                    status_code = getattr(exc, "status_code", None)
                    logger.critical(
                        "DeepSeek authentication or balance error (HTTP %s) during %s; "
                        "failing immediately without retry",
                        status_code,
                        stage,
                    )
                    raise LlmAuthOrBalanceError(
                        f"DeepSeek authentication/balance failure (HTTP {status_code})"
                    ) from exc

                if self._is_retryable_error(exc):
                    if attempt >= max_retries:
                        logger.error(
                            "DeepSeek transient failure exhausted retries (%d) during %s%s: %s",
                            max_retries,
                            stage,
                            f" batch {batch_index}" if batch_index is not None else "",
                            exc,
                        )
                        raise LlmTransientError(
                            f"DeepSeek transient failure after {max_retries + 1} attempts: {exc}"
                        ) from exc
                    delay = 2**attempt
                    logger.warning(
                        "DeepSeek transient failure during %s%s (attempt %d/%d): %s; "
                        "retrying in %.1fs",
                        stage,
                        f" batch {batch_index}" if batch_index is not None else "",
                        attempt + 1,
                        max_retries + 1,
                        exc,
                        delay,
                    )
                    self._sleep(delay)
                    continue

                if isinstance(exc, APIError):
                    logger.error(
                        "DeepSeek non-retryable API error during %s%s: %s",
                        stage,
                        f" batch {batch_index}" if batch_index is not None else "",
                        exc,
                    )
                    raise LlmFatalError(f"DeepSeek API failure: {exc}") from exc

                logger.error(
                    "Unexpected DeepSeek client failure during %s%s: %s",
                    stage,
                    f" batch {batch_index}" if batch_index is not None else "",
                    exc,
                )
                raise LlmFatalError(f"DeepSeek client failure: {exc}") from exc

            latency_ms = int(round((time.monotonic() - started) * 1000))
            self._record_usage(
                response,
                stage=stage,
                thinking_enabled=thinking_enabled,
                batch_index=batch_index,
                latency_ms=latency_ms,
            )
            return response

        # Defensive: loop always returns or raises.
        raise LlmTransientError("DeepSeek transient failure exhausted retries")  # pragma: no cover

    @staticmethod
    def _stricter_json_reminder(response_model: type[BaseModel]) -> str:
        schema_text = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        return (
            "Your previous response was invalid, empty, truncated, or did not match the "
            "required JSON schema. Return ONLY a single valid JSON object that strictly "
            "matches this exact schema: "
            f"{schema_text}. Do not include markdown code fences, explanations, or any "
            "extra prose. Output raw JSON only."
        )

    def call_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        stage: Literal["pass1_filter", "pass2_synthesis"],
        thinking_enabled: bool = False,
        batch_index: int | None = None,
        max_tokens: int = 4096,
    ) -> T:
        """Call DeepSeek in JSON mode, validate output, and log token usage."""

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        for json_attempt in range(2):
            response = self._create_with_retries(
                messages=messages,
                max_tokens=max_tokens,
                thinking_enabled=thinking_enabled,
                stage=stage,
                batch_index=batch_index,
            )

            choices = getattr(response, "choices", None) or []
            if not choices:
                content: object = ""
                finish_reason: object = None
            else:
                choice = choices[0]
                finish_reason = getattr(choice, "finish_reason", None)
                message = getattr(choice, "message", None)
                content = getattr(message, "content", None) if message is not None else None

            invalid_reason: str | None = None
            parsed_model: T | None = None

            if finish_reason == "length":
                invalid_reason = "response truncated (finish_reason=length)"
            elif not isinstance(content, str) or not content.strip():
                invalid_reason = "empty or whitespace-only response"
            else:
                try:
                    parsed_json = json.loads(content)
                except (json.JSONDecodeError, TypeError) as exc:
                    invalid_reason = f"malformed JSON: {exc}"
                else:
                    try:
                        parsed_model = response_model.model_validate(parsed_json)
                    except ValidationError as exc:
                        invalid_reason = f"JSON schema validation failed: {exc}"
                    except TypeError as exc:
                        invalid_reason = f"JSON schema validation failed: {exc}"

            if parsed_model is not None:
                return parsed_model

            snippet = _safe_snippet(content)
            if json_attempt == 0:
                logger.warning(
                    "Invalid LLM JSON response during %s%s (%s); retrying once with a "
                    "stricter JSON reminder. Raw snippet: %.300s",
                    stage,
                    f" batch {batch_index}" if batch_index is not None else "",
                    invalid_reason,
                    snippet,
                )
                messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": self._stricter_json_reminder(response_model),
                    },
                ]
                continue

            logger.error(
                "Invalid LLM JSON response during %s%s after one retry (%s). "
                "Raw snippet: %.300s",
                stage,
                f" batch {batch_index}" if batch_index is not None else "",
                invalid_reason,
                snippet,
            )
            raise LlmResponseValidationError(
                f"LLM response failed validation after retry: {invalid_reason}"
            )

        # Defensive: loop always returns or raises.
        raise LlmResponseValidationError("LLM response failed validation")  # pragma: no cover


__all__ = ["DeepSeekClient"]
