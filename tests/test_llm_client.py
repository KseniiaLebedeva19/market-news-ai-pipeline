import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

import news_monitor.llm.client as llm_client_module
from news_monitor.config import AppConfig, load_config
from news_monitor.llm.client import DeepSeekClient
from news_monitor.logging_utils import TokenUsageLogger, estimate_deepseek_flash_cost
from news_monitor.models import (
    LlmAuthOrBalanceError,
    LlmFatalError,
    LlmResponseValidationError,
    LlmTransientError,
    Pass1BatchResponse,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


def _base_config(*, max_retries: int = 3) -> AppConfig:
    config, _ = load_config(CONFIG_PATH, env_path=Path("/nonexistent/.env"))
    llm = config.llm.model_copy(update={"max_retries": max_retries})
    return config.model_copy(update={"llm": llm})


def _valid_payload(article_id: str = "a1b2c3d4e5f6") -> dict[str, Any]:
    return {
        "results": [
            {
                "article_id": article_id,
                "is_relevant": True,
                "relevance_score": 4,
                "country": "Germany",
                "theme": "Regulation & Subsidies",
                "event_summary": "Germany announced a new home battery subsidy.",
                "reason": "Matches Regulation & Subsidies theme.",
            }
        ]
    }


def _make_usage(
    *,
    prompt_tokens: int = 1000,
    completion_tokens: int = 100,
    total_tokens: int | None = None,
    prompt_cache_hit_tokens: int | None = 200,
    prompt_cache_miss_tokens: int | None = 800,
    cached_tokens_details: int | None = None,
    reasoning_tokens: int = 0,
) -> SimpleNamespace:
    if total_tokens is None:
        total_tokens = prompt_tokens + completion_tokens
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens_details),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
    )
    if prompt_cache_hit_tokens is not None:
        usage.prompt_cache_hit_tokens = prompt_cache_hit_tokens
    if prompt_cache_miss_tokens is not None:
        usage.prompt_cache_miss_tokens = prompt_cache_miss_tokens
    return usage


def _make_response(
    content: str | None,
    *,
    finish_reason: str = "stop",
    usage: SimpleNamespace | None = None,
) -> SimpleNamespace:
    if usage is None:
        usage = _make_usage()
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ],
        usage=usage,
    )


class _FakeCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self.outcomes:
            raise AssertionError("Fake OpenAI client received an unexpected extra call")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _FakeOpenAI:
    def __init__(self, outcomes: list[Any]) -> None:
        self.completions = _FakeCompletions(outcomes)
        self.chat = SimpleNamespace(completions=self.completions)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.completions.calls


def _http_response(status_code: int) -> Any:
    request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    return httpx.Response(status_code, request=request)


def _api_status_error(
    cls: type[APIStatusError],
    status_code: int,
    message: str = "simulated error",
) -> APIStatusError:
    return cls(message, response=_http_response(status_code), body=None)


def _connection_error() -> APIConnectionError:
    request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    return APIConnectionError(request=request)


def _timeout_error() -> APITimeoutError:
    request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    return APITimeoutError(request=request)


def _call(client: DeepSeekClient, *, thinking_enabled: bool = False) -> Pass1BatchResponse:
    return client.call_json(
        system_prompt="Return JSON.",
        user_prompt="Classify this batch.",
        response_model=Pass1BatchResponse,
        stage="pass1_filter",
        thinking_enabled=thinking_enabled,
        batch_index=1,
    )


def test_thinking_toggle_and_request_shape() -> None:
    for thinking_enabled, expected_extra_body in (
        (False, {"thinking": {"type": "disabled"}}),
        (True, {"thinking": {"type": "enabled"}, "reasoning_effort": "low"}),
    ):
        fake_openai = _FakeOpenAI(
            [_make_response(json.dumps(_valid_payload()))]
        )
        client = DeepSeekClient(
            _base_config(),
            api_key="test-key",
            client=fake_openai,
        )

        result = _call(client, thinking_enabled=thinking_enabled)

        assert len(result.results) == 1
        assert len(fake_openai.calls) == 1
        call = fake_openai.calls[0]
        assert call["model"] == "deepseek-flash"
        assert call["response_format"] == {"type": "json_object"}
        assert call["extra_body"] == expected_extra_body
        assert call["max_tokens"] == 4096
        assert call["messages"][0] == {"role": "system", "content": "Return JSON."}
        assert call["messages"][1] == {"role": "user", "content": "Classify this batch."}


@pytest.mark.parametrize(
    ("error_factory", "expected_status"),
    [
        (
            lambda: _api_status_error(
                AuthenticationError, 401, message="bad key super-secret-key"
            ),
            "401",
        ),
        (
            lambda: _api_status_error(
                APIStatusError, 402, message="insufficient balance super-secret-key"
            ),
            "402",
        ),
    ],
)
def test_http_401_and_402_raise_immediately_without_retry(
    error_factory: Any,
    expected_status: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_openai = _FakeOpenAI([error_factory()])
    sleeps: list[float] = []
    client = DeepSeekClient(
        _base_config(max_retries=3),
        api_key="super-secret-key",
        sleep_fn=sleeps.append,
        client=fake_openai,
    )

    with caplog.at_level(logging.CRITICAL, logger="news_monitor.llm.client"):
        with pytest.raises(LlmAuthOrBalanceError) as exc_info:
            _call(client)

    assert exc_info.value.exit_code == 2
    assert expected_status in str(exc_info.value)
    assert sleeps == []
    assert len(fake_openai.calls) == 1
    assert "super-secret-key" not in caplog.text
    assert any(record.levelno == logging.CRITICAL for record in caplog.records)


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: _api_status_error(RateLimitError, 429),
        lambda: _api_status_error(InternalServerError, 500),
        lambda: _api_status_error(APIStatusError, 503),
        _timeout_error,
        _connection_error,
    ],
)
def test_retryable_errors_backoff_and_succeed(error_factory: Any) -> None:
    fake_openai = _FakeOpenAI(
        [error_factory(), error_factory(), _make_response(json.dumps(_valid_payload()))]
    )
    sleeps: list[float] = []
    client = DeepSeekClient(
        _base_config(max_retries=3),
        api_key="test-key",
        sleep_fn=sleeps.append,
        client=fake_openai,
    )

    result = _call(client)

    assert len(result.results) == 1
    assert len(fake_openai.calls) == 3
    assert sleeps == [1, 2]


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: _api_status_error(RateLimitError, 429),
        lambda: _api_status_error(InternalServerError, 500),
        _timeout_error,
        _connection_error,
    ],
)
def test_retryable_errors_exhausted_raise_transient_error(
    error_factory: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_openai = _FakeOpenAI(
        [error_factory(), error_factory(), error_factory()]
    )
    sleeps: list[float] = []
    client = DeepSeekClient(
        _base_config(max_retries=2),
        api_key="test-key",
        sleep_fn=sleeps.append,
        client=fake_openai,
    )

    with caplog.at_level(logging.ERROR, logger="news_monitor.llm.client"):
        with pytest.raises(LlmTransientError) as exc_info:
            _call(client)

    assert exc_info.value.exit_code == 1
    assert len(fake_openai.calls) == 3
    assert sleeps == [1, 2]
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def _invalid_outcomes() -> list[Any]:
    schema_mismatch = json.dumps({"results": [{"article_id": "a1b2c3d4e5f6"}]})
    return [
        _make_response("   \n\t  "),
        _make_response(json.dumps(_valid_payload()), finish_reason="length"),
        _make_response("{not valid json"),
        _make_response(schema_mismatch),
    ]


def _invalid_case_id(item: SimpleNamespace) -> str:
    finish_reason = item.choices[0].finish_reason
    content = str(item.choices[0].message.content)[:12]
    return f"{finish_reason}-{content}"


@pytest.mark.parametrize("invalid_response", _invalid_outcomes(), ids=_invalid_case_id)
def test_invalid_response_retries_once_with_stricter_json_reminder_and_succeeds(
    invalid_response: SimpleNamespace,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_openai = _FakeOpenAI(
        [invalid_response, _make_response(json.dumps(_valid_payload()))]
    )
    client = DeepSeekClient(_base_config(), api_key="test-key", client=fake_openai)

    with caplog.at_level(logging.WARNING, logger="news_monitor.llm.client"):
        result = _call(client)

    assert len(result.results) == 1
    assert len(fake_openai.calls) == 2
    assert len(fake_openai.calls[0]["messages"]) == 2
    retry_messages = fake_openai.calls[1]["messages"]
    assert len(retry_messages) == 3
    assert retry_messages[-1]["role"] == "user"
    reminder = retry_messages[-1]["content"]
    assert "JSON" in reminder
    assert "ONLY" in reminder
    assert "markdown" in reminder.lower()
    assert any(record.levelno == logging.WARNING for record in caplog.records)


@pytest.mark.parametrize("invalid_response", _invalid_outcomes())
def test_invalid_response_after_retry_logs_error_and_raises(
    invalid_response: SimpleNamespace,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_openai = _FakeOpenAI([invalid_response, invalid_response])
    usage_logger = TokenUsageLogger(tmp_path, run_id="run-1", model="deepseek-flash")
    client = DeepSeekClient(
        _base_config(),
        api_key="test-key",
        usage_logger=usage_logger,
        client=fake_openai,
    )

    with caplog.at_level(logging.ERROR, logger="news_monitor.llm.client"):
        with pytest.raises(LlmResponseValidationError) as exc_info:
            _call(client)

    assert exc_info.value.exit_code == 1
    assert len(fake_openai.calls) == 2
    assert any(record.levelno == logging.ERROR for record in caplog.records)
    lines = (tmp_path / "token_usage.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2


def test_token_usage_logging_records_cache_reasoning_latency_and_cost(
    tmp_path: Path,
) -> None:
    usage = _make_usage(
        prompt_tokens=6420,
        completion_tokens=410,
        total_tokens=6830,
        prompt_cache_hit_tokens=1152,
        prompt_cache_miss_tokens=5268,
        reasoning_tokens=37,
    )
    fake_openai = _FakeOpenAI([_make_response(json.dumps(_valid_payload()), usage=usage)])
    usage_logger = TokenUsageLogger(tmp_path, run_id="run-abc", model="deepseek-flash")
    client = DeepSeekClient(
        _base_config(),
        api_key="test-key",
        usage_logger=usage_logger,
        client=fake_openai,
    )

    _call(client)

    lines = (tmp_path / "token_usage.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    expected_peak, expected_off_peak = estimate_deepseek_flash_cost(1152, 5268, 410)
    assert record["run_id"] == "run-abc"
    assert record["stage"] == "pass1_filter"
    assert record["batch_index"] == 1
    assert record["model"] == "deepseek-flash"
    assert record["thinking_enabled"] is False
    assert record["prompt_tokens"] == 6420
    assert record["prompt_cache_hit_tokens"] == 1152
    assert record["prompt_cache_miss_tokens"] == 5268
    assert record["completion_tokens"] == 410
    assert record["reasoning_tokens"] == 37
    assert record["total_tokens"] == 6830
    assert isinstance(record["latency_ms"], int)
    assert record["latency_ms"] >= 0
    assert record["estimated_cost_usd_peak"] == pytest.approx(expected_peak)
    assert record["estimated_cost_usd_off_peak"] == pytest.approx(expected_off_peak)


def test_token_usage_falls_back_to_prompt_tokens_details_cache_and_miss(
    tmp_path: Path,
) -> None:
    usage = _make_usage(
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=1100,
        prompt_cache_hit_tokens=None,
        prompt_cache_miss_tokens=None,
        cached_tokens_details=256,
        reasoning_tokens=0,
    )
    fake_openai = _FakeOpenAI([_make_response(json.dumps(_valid_payload()), usage=usage)])
    usage_logger = TokenUsageLogger(tmp_path, run_id="run-fallback", model="deepseek-flash")
    client = DeepSeekClient(
        _base_config(),
        api_key="test-key",
        usage_logger=usage_logger,
        client=fake_openai,
    )

    _call(client)

    record = json.loads(
        (tmp_path / "token_usage.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert record["prompt_cache_hit_tokens"] == 256
    assert record["prompt_cache_miss_tokens"] == 744


def test_non_retryable_4xx_raises_bare_fatal_error_without_retry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_openai = _FakeOpenAI(
        [_api_status_error(BadRequestError, 400, message="invalid request parameter")]
    )
    sleeps: list[float] = []
    client = DeepSeekClient(
        _base_config(max_retries=3),
        api_key="test-key",
        sleep_fn=sleeps.append,
        client=fake_openai,
    )

    with caplog.at_level(logging.ERROR, logger="news_monitor.llm.client"):
        with pytest.raises(LlmFatalError) as exc_info:
            _call(client)

    assert type(exc_info.value) is LlmFatalError
    assert not isinstance(exc_info.value, (LlmTransientError, LlmAuthOrBalanceError))
    assert len(fake_openai.calls) == 1
    assert sleeps == []
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_default_constructor_configures_openai_client(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    fake_openai = _FakeOpenAI([])

    def fake_openai_constructor(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return fake_openai

    monkeypatch.setattr(llm_client_module, "OpenAI", fake_openai_constructor)
    config = _base_config()

    client = DeepSeekClient(config, api_key="constructor-key")

    assert client.client is fake_openai
    assert captured == {
        "api_key": "constructor-key",
        "base_url": config.llm.base_url,
        "timeout": config.llm.request_timeout_seconds,
        "max_retries": 0,
    }


def test_transient_retry_and_json_validation_retry_log_all_billed_responses(
    tmp_path: Path,
) -> None:
    usage_logger = TokenUsageLogger(tmp_path, run_id="run-combo", model="deepseek-flash")
    fake_openai = _FakeOpenAI(
        [
            _api_status_error(RateLimitError, 429),
            _make_response("{malformed"),
            _make_response(json.dumps(_valid_payload())),
        ]
    )
    sleeps: list[float] = []
    client = DeepSeekClient(
        _base_config(max_retries=3),
        api_key="test-key",
        usage_logger=usage_logger,
        sleep_fn=sleeps.append,
        client=fake_openai,
    )

    result = _call(client)

    assert len(result.results) == 1
    assert len(fake_openai.calls) == 3
    assert sleeps == [1]
    lines = (tmp_path / "token_usage.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert all(record["run_id"] == "run-combo" for record in records)
    assert all(record["stage"] == "pass1_filter" for record in records)
