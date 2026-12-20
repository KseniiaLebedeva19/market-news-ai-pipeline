import json
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest

from news_monitor.logging_utils import (
    TokenUsageLogger,
    estimate_deepseek_flash_cost,
    setup_logging,
)
from news_monitor.models import TokenUsageRecord


def _usage_record(**overrides: object) -> TokenUsageRecord:
    payload: dict[str, object] = {
        "timestamp": "2026-12-20T07:01:14Z",
        "run_id": "20261220_070000",
        "stage": "pass1_filter",
        "batch_index": 1,
        "model": "deepseek-flash",
        "thinking_enabled": False,
        "prompt_tokens": 1000,
        "prompt_cache_hit_tokens": 200,
        "prompt_cache_miss_tokens": 800,
        "completion_tokens": 100,
        "reasoning_tokens": 0,
        "total_tokens": 1100,
        "latency_ms": 500,
        "estimated_cost_usd_peak": 0.001,
        "estimated_cost_usd_off_peak": 0.0005,
    }
    payload.update(overrides)
    return TokenUsageRecord(**payload)


def test_setup_logging_creates_rotating_file_and_writes(tmp_path: Path) -> None:
    logger = setup_logging(tmp_path)
    try:
        rotating_handlers = [
            handler for handler in logger.handlers if isinstance(handler, RotatingFileHandler)
        ]
        assert len(rotating_handlers) == 1
        handler = rotating_handlers[0]
        assert handler.maxBytes == 5 * 1024 * 1024
        assert handler.backupCount == 5
        assert handler.formatter is not None
        assert handler.formatter.converter is time.gmtime
        assert Path(handler.baseFilename).resolve() == (tmp_path / "pipeline.log").resolve()

        logger.info("test log message")
        for managed in logger.handlers:
            managed.flush()

        log_content = (tmp_path / "pipeline.log").read_text(encoding="utf-8")
        assert "test log message" in log_content
    finally:
        for managed in list(logger.handlers):
            managed.flush()
            managed.close()

    # Calling again should not accumulate duplicate managed handlers.
    logger = setup_logging(tmp_path)
    try:
        assert len(logger.handlers) == 2
        rotating_handlers = [
            handler for handler in logger.handlers if isinstance(handler, RotatingFileHandler)
        ]
        assert rotating_handlers[0].formatter is not None
        assert rotating_handlers[0].formatter.converter is time.gmtime
    finally:
        for managed in list(logger.handlers):
            managed.flush()
            logger.removeHandler(managed)
            managed.close()


def test_estimate_deepseek_flash_cost_matches_spec_example() -> None:
    peak, off_peak = estimate_deepseek_flash_cost(1152, 5268, 410)
    assert peak == pytest.approx(0.00208, abs=1e-6)
    assert off_peak == pytest.approx(0.001039656, abs=1e-5)


def test_token_usage_logger_appends_jsonl_and_summary(tmp_path: Path) -> None:
    usage_logger = TokenUsageLogger(tmp_path, run_id="run-123", model="deepseek-flash")
    usage_logger.log_call(
        _usage_record(
            stage="pass1_filter",
            batch_index=1,
            prompt_tokens=1000,
            prompt_cache_hit_tokens=200,
            prompt_cache_miss_tokens=800,
            completion_tokens=100,
            reasoning_tokens=0,
            total_tokens=1100,
            latency_ms=500,
            estimated_cost_usd_peak=0.001,
            estimated_cost_usd_off_peak=0.0005,
        )
    )
    usage_logger.log_call(
        _usage_record(
            stage="pass2_synthesis",
            batch_index=None,
            prompt_tokens=2000,
            prompt_cache_hit_tokens=500,
            prompt_cache_miss_tokens=1500,
            completion_tokens=300,
            reasoning_tokens=100,
            total_tokens=2300,
            latency_ms=1500,
            estimated_cost_usd_peak=0.003,
            estimated_cost_usd_off_peak=0.0015,
        )
    )
    summary = usage_logger.write_run_summary(
        articles_scanned=12,
        articles_extracted_full=9,
        articles_snippet_fallback=3,
        articles_relevant=4,
    )

    lines = (tmp_path / "token_usage.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["stage"] == "pass1_filter"
    assert parsed[0]["batch_index"] == 1
    assert parsed[1]["stage"] == "pass2_synthesis"
    assert parsed[1]["batch_index"] is None

    run_summary = parsed[2]
    assert run_summary["stage"] == "run_summary"
    assert run_summary["run_id"] == "run-123"
    assert run_summary["model"] == "deepseek-flash"
    assert run_summary["api_calls"] == 2
    assert run_summary["prompt_tokens"] == 3000
    assert run_summary["prompt_cache_hit_tokens"] == 700
    assert run_summary["prompt_cache_miss_tokens"] == 2300
    assert run_summary["completion_tokens"] == 400
    assert run_summary["reasoning_tokens"] == 100
    assert run_summary["total_tokens"] == 3400
    assert run_summary["total_latency_ms"] == 2000
    assert run_summary["estimated_cost_usd_peak"] == pytest.approx(0.004)
    assert run_summary["estimated_cost_usd_off_peak"] == pytest.approx(0.002)
    assert run_summary["articles_scanned"] == 12
    assert run_summary["articles_extracted_full"] == 9
    assert run_summary["articles_snippet_fallback"] == 3
    assert run_summary["articles_relevant"] == 4
    assert summary.run_id == "run-123"
    assert summary.api_calls == 2
