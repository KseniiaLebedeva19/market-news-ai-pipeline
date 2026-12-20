"""Logging setup, DeepSeek cost estimation, and token usage JSONL logging."""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from news_monitor.models import RunSummaryRecord, TokenUsageRecord

MAX_LOG_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 5

# DeepSeek deepseek-flash rates in USD per 1M tokens.
_PEAK_CACHE_HIT_RATE = 0.006
_PEAK_CACHE_MISS_RATE = 0.30
_PEAK_OUTPUT_RATE = 1.20
_OFF_PEAK_CACHE_HIT_RATE = 0.003
_OFF_PEAK_CACHE_MISS_RATE = 0.15
_OFF_PEAK_OUTPUT_RATE = 0.60


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def setup_logging(log_dir: Path = Path("logs"), level: int = logging.INFO) -> logging.Logger:
    """Configure the ``news_monitor`` logger with rotating file and console handlers."""

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("news_monitor")
    logger.setLevel(level)

    # Remove previously managed handlers so repeated calls don't duplicate output.
    for handler in list(logger.handlers):
        if getattr(handler, "_news_monitor_managed", False):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:  # pragma: no cover - defensive close
                pass

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    formatter.converter = time.gmtime

    file_handler = RotatingFileHandler(
        log_dir / "pipeline.log",
        maxBytes=MAX_LOG_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    file_handler._news_monitor_managed = True  # type: ignore[attr-defined]

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    console_handler._news_monitor_managed = True  # type: ignore[attr-defined]

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def estimate_deepseek_flash_cost(
    prompt_cache_hit_tokens: int,
    prompt_cache_miss_tokens: int,
    completion_tokens: int,
) -> tuple[float, float]:
    """Return ``(peak_usd, off_peak_usd)`` cost estimates for a DeepSeek Flash call."""

    peak_usd = (
        prompt_cache_hit_tokens * _PEAK_CACHE_HIT_RATE
        + prompt_cache_miss_tokens * _PEAK_CACHE_MISS_RATE
        + completion_tokens * _PEAK_OUTPUT_RATE
    ) / 1_000_000
    off_peak_usd = (
        prompt_cache_hit_tokens * _OFF_PEAK_CACHE_HIT_RATE
        + prompt_cache_miss_tokens * _OFF_PEAK_CACHE_MISS_RATE
        + completion_tokens * _OFF_PEAK_OUTPUT_RATE
    ) / 1_000_000
    return round(peak_usd, 5), round(off_peak_usd, 5)


class TokenUsageLogger:
    """Append per-call token records and a final run summary to JSONL."""

    def __init__(self, log_dir: Path, run_id: str, model: str) -> None:
        self.log_dir = Path(log_dir)
        self.run_id = run_id
        self.model = model
        self.log_path = self.log_dir / "token_usage.jsonl"

        self._api_calls = 0
        self._prompt_tokens = 0
        self._prompt_cache_hit_tokens = 0
        self._prompt_cache_miss_tokens = 0
        self._completion_tokens = 0
        self._reasoning_tokens = 0
        self._total_tokens = 0
        self._total_latency_ms = 0
        self._estimated_cost_usd_peak = 0.0
        self._estimated_cost_usd_off_peak = 0.0

    def _append_line(self, payload: dict[str, object]) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")

    def log_call(self, record: TokenUsageRecord) -> None:
        """Append one call record and accumulate its metrics."""

        self._append_line(record.model_dump())
        self._api_calls += 1
        self._prompt_tokens += record.prompt_tokens
        self._prompt_cache_hit_tokens += record.prompt_cache_hit_tokens
        self._prompt_cache_miss_tokens += record.prompt_cache_miss_tokens
        self._completion_tokens += record.completion_tokens
        self._reasoning_tokens += record.reasoning_tokens
        self._total_tokens += record.total_tokens
        self._total_latency_ms += record.latency_ms
        self._estimated_cost_usd_peak += record.estimated_cost_usd_peak
        self._estimated_cost_usd_off_peak += record.estimated_cost_usd_off_peak

    def write_run_summary(
        self,
        articles_scanned: int = 0,
        articles_extracted_full: int = 0,
        articles_snippet_fallback: int = 0,
        articles_relevant: int = 0,
    ) -> RunSummaryRecord:
        """Append and return the aggregated run summary record."""

        summary = RunSummaryRecord(
            timestamp=_utc_now_iso(),
            run_id=self.run_id,
            model=self.model,
            api_calls=self._api_calls,
            prompt_tokens=self._prompt_tokens,
            prompt_cache_hit_tokens=self._prompt_cache_hit_tokens,
            prompt_cache_miss_tokens=self._prompt_cache_miss_tokens,
            completion_tokens=self._completion_tokens,
            reasoning_tokens=self._reasoning_tokens,
            total_tokens=self._total_tokens,
            total_latency_ms=self._total_latency_ms,
            estimated_cost_usd_peak=round(self._estimated_cost_usd_peak, 5),
            estimated_cost_usd_off_peak=round(self._estimated_cost_usd_off_peak, 5),
            articles_scanned=articles_scanned,
            articles_extracted_full=articles_extracted_full,
            articles_snippet_fallback=articles_snippet_fallback,
            articles_relevant=articles_relevant,
        )
        self._append_line(summary.model_dump())
        return summary
