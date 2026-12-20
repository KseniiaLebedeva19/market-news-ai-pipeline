import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from news_monitor.config import AppConfig, load_config
from news_monitor.llm.filter_pass import (
    FilterPassStats,
    build_pass1_system_prompt,
    build_pass1_user_prompt,
    run_filter_pass,
)
from news_monitor.models import (
    ExtractedArticle,
    LlmAuthOrBalanceError,
    LlmFatalError,
    LlmResponseValidationError,
    LlmTransientError,
    Pass1ArticleResult,
    Pass1BatchResponse,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


def _base_config(*, batch_size: int = 10) -> AppConfig:
    config, _ = load_config(CONFIG_PATH, env_path=Path("/nonexistent/.env"))
    llm = config.llm.model_copy(update={"pass1_batch_size": batch_size})
    return config.model_copy(update={"llm": llm})


def _article(index: int, *, title: str | None = None) -> ExtractedArticle:
    article_id = f"{index:012x}"
    return ExtractedArticle(
        article_id=article_id,
        title=title or f"Battery market article {index}",
        url=f"https://example.com/article-{index}",
        canonical_url=f"https://example.com/article-{index}",
        source_name="Example News",
        adapter="rss",
        published_at=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
        country_hint="DE",
        snippet="snippet",
        full_text=f"Full body text for article {index}.",
        text_source="trafilatura",
        char_count=len(f"Full body text for article {index}."),
    )


def _result(
    article_id: str,
    *,
    is_relevant: bool = True,
    score: int = 4,
    theme: str = "Regulation & Subsidies",
) -> Pass1ArticleResult:
    return Pass1ArticleResult(
        article_id=article_id,
        is_relevant=is_relevant,
        relevance_score=score,
        country="Germany",
        theme=theme,
        event_summary=f"Event for {article_id}",
        reason="Matches criteria",
    )


class _StubLlmClient:
    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def call_json(self, **kwargs: Any) -> Pass1BatchResponse:
        self.calls.append(kwargs)
        return self.handler(kwargs)


def _ids_from_user_prompt(user_prompt: str) -> list[str]:
    parsed = json.loads(user_prompt)
    return [item["article_id"] for item in parsed["articles"]]


def test_empty_articles_makes_no_calls() -> None:
    def handler(_: dict[str, Any]) -> Pass1BatchResponse:
        raise AssertionError("LLM should not be called for an empty article list")

    stub = _StubLlmClient(handler)
    filtered, stats = run_filter_pass([], _base_config(), stub)  # type: ignore[arg-type]

    assert filtered == []
    assert stats == FilterPassStats()
    assert stub.calls == []


def test_system_prompt_is_byte_identical_and_batching_honors_batch_size() -> None:
    config = _base_config(batch_size=10)
    articles = [_article(index) for index in range(1, 26)]

    def handler(kwargs: dict[str, Any]) -> Pass1BatchResponse:
        ids = _ids_from_user_prompt(kwargs["user_prompt"])
        return Pass1BatchResponse(results=[_result(article_id) for article_id in ids])

    stub = _StubLlmClient(handler)
    filtered, stats = run_filter_pass(articles, config, stub)  # type: ignore[arg-type]

    assert len(stub.calls) == 3
    assert [len(_ids_from_user_prompt(call["user_prompt"])) for call in stub.calls] == [
        10,
        10,
        5,
    ]
    assert [call["batch_index"] for call in stub.calls] == [1, 2, 3]
    system_messages = [call["system_prompt"] for call in stub.calls]
    assert system_messages[0] == system_messages[1] == system_messages[2]
    assert all(
        call["system_prompt"].encode("utf-8") == system_messages[0].encode("utf-8")
        for call in stub.calls
    )
    assert all(call["stage"] == "pass1_filter" for call in stub.calls)
    assert all(call["thinking_enabled"] is False for call in stub.calls)
    assert all(call["max_tokens"] == 4096 for call in stub.calls)
    assert all(call["response_model"] is Pass1BatchResponse for call in stub.calls)

    assert stats.total_batches == 3
    assert stats.failed_batches == 0
    assert stats.evaluated_count == 25
    assert stats.relevant_count == 25
    assert len(filtered) == 25


def test_system_prompt_and_user_prompt_content() -> None:
    config = _base_config()
    system_prompt = build_pass1_system_prompt(config)

    assert "Consumer Energy Storage & Home Batteries" in system_prompt
    assert "United Kingdom" in system_prompt
    assert "GB" in system_prompt
    assert "Germany" in system_prompt
    assert "DE" in system_prompt
    for theme in config.relevance_criteria.include_themes:
        assert theme in system_prompt
    for rule in config.relevance_criteria.exclude_rules:
        assert rule in system_prompt
    assert "JSON" in system_prompt
    for field_name in (
        "article_id",
        "is_relevant",
        "relevance_score",
        "country",
        "theme",
        "event_summary",
        "reason",
        "results",
    ):
        assert field_name in system_prompt
    assert "Never invent article_id" in system_prompt
    assert "1-5" in system_prompt

    article = _article(7, title="Home battery subsidy update")
    user_payload = json.loads(build_pass1_user_prompt([article]))
    item = user_payload["articles"][0]
    assert item["article_id"] == article.article_id
    assert item["title"] == "Home battery subsidy update"
    assert item["source_name"] == "Example News"
    assert item["published_at"] == "2026-12-18T12:00:00+00:00"
    assert item["country_hint"] == "DE"
    assert item["text_source"] == "trafilatura"
    assert item["full_text"] == article.full_text


def test_filter_keeps_only_relevant_with_score_at_least_three() -> None:
    config = _base_config()
    articles = [_article(index) for index in range(1, 5)]
    results = [
        _result(articles[0].article_id, is_relevant=True, score=3),
        _result(articles[1].article_id, is_relevant=True, score=2),
        _result(articles[2].article_id, is_relevant=False, score=4),
        _result(articles[3].article_id, is_relevant=True, score=5),
    ]

    stub = _StubLlmClient(lambda _: Pass1BatchResponse(results=results))
    filtered, stats = run_filter_pass(articles, config, stub)  # type: ignore[arg-type]

    assert [item.article_id for item in filtered] == [
        articles[0].article_id,
        articles[3].article_id,
    ]
    assert stats.total_batches == 1
    assert stats.failed_batches == 0
    assert stats.evaluated_count == 4
    assert stats.relevant_count == 2


def test_unknown_article_id_is_ignored_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = _base_config()
    articles = [_article(1)]
    results = [
        _result("ffffffffffff", is_relevant=True, score=5),
        _result(articles[0].article_id, is_relevant=True, score=4),
        _result(articles[0].article_id, is_relevant=True, score=5),
    ]

    stub = _StubLlmClient(lambda _: Pass1BatchResponse(results=results))
    with caplog.at_level(logging.WARNING, logger="news_monitor.llm.filter_pass"):
        filtered, stats = run_filter_pass(articles, config, stub)  # type: ignore[arg-type]

    assert [item.article_id for item in filtered] == [articles[0].article_id]
    assert filtered[0].relevance_score == 4
    assert stats.evaluated_count == 1
    assert stats.relevant_count == 1
    warning_text = caplog.text
    assert "ffffffffffff" in warning_text
    assert "unknown/hallucinated" in warning_text.lower()
    assert "duplicate article_id" in warning_text.lower()


@pytest.mark.parametrize(
    "failure_factory",
    [
        lambda: LlmTransientError("retries exhausted"),
        lambda: LlmResponseValidationError("invalid JSON after retry"),
    ],
)
def test_failed_batch_is_skipped_while_other_batches_succeed(
    failure_factory: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = _base_config(batch_size=2)
    articles = [_article(index) for index in range(1, 7)]

    def handler(kwargs: dict[str, Any]) -> Pass1BatchResponse:
        if kwargs["batch_index"] == 2:
            raise failure_factory()
        ids = _ids_from_user_prompt(kwargs["user_prompt"])
        return Pass1BatchResponse(results=[_result(article_id) for article_id in ids])

    stub = _StubLlmClient(handler)
    with caplog.at_level(logging.ERROR, logger="news_monitor.llm.filter_pass"):
        filtered, stats = run_filter_pass(articles, config, stub)  # type: ignore[arg-type]

    assert len(stub.calls) == 3
    assert [item.article_id for item in filtered] == [
        articles[0].article_id,
        articles[1].article_id,
        articles[4].article_id,
        articles[5].article_id,
    ]
    assert stats.total_batches == 3
    assert stats.failed_batches == 1
    assert stats.evaluated_count == 4
    assert stats.relevant_count == 4
    assert "batch 2" in caplog.text
    assert any(record.levelno == logging.ERROR for record in caplog.records)


@pytest.mark.parametrize(
    "error",
    [
        LlmAuthOrBalanceError("DeepSeek authentication/balance failure (HTTP 401)"),
        LlmAuthOrBalanceError("DeepSeek authentication/balance failure (HTTP 402)"),
    ],
)
def test_auth_or_balance_error_aborts_immediately(error: LlmAuthOrBalanceError) -> None:
    config = _base_config(batch_size=2)
    articles = [_article(index) for index in range(1, 7)]

    def handler(_: dict[str, Any]) -> Pass1BatchResponse:
        raise error

    stub = _StubLlmClient(handler)
    with pytest.raises(LlmAuthOrBalanceError) as exc_info:
        run_filter_pass(articles, config, stub)  # type: ignore[arg-type]

    assert exc_info.value is error
    assert len(stub.calls) == 1


def test_bare_fatal_error_propagates_immediately() -> None:
    config = _base_config(batch_size=2)
    articles = [_article(index) for index in range(1, 7)]

    def handler(_: dict[str, Any]) -> Pass1BatchResponse:
        raise LlmFatalError("non-retryable API failure")

    stub = _StubLlmClient(handler)
    with pytest.raises(LlmFatalError, match="non-retryable API failure") as exc_info:
        run_filter_pass(articles, config, stub)  # type: ignore[arg-type]

    assert type(exc_info.value) is LlmFatalError
    assert len(stub.calls) == 1
