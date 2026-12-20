from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from news_monitor.models import (
    EXIT_CONFIG_ERROR,
    EXIT_LLM_AUTH_OR_BALANCE,
    EXIT_OK,
    EXIT_PDF_WRITE_ERROR,
    EXIT_PIPELINE_ERROR,
    ConfigError,
    ExecutiveBrief,
    ExtractedArticle,
    FilteredArticle,
    LlmAuthOrBalanceError,
    LlmFatalError,
    NewsMonitorError,
    Pass1ArticleResult,
    Pass1BatchResponse,
    PdfWriteError,
    RawArticle,
    compute_article_id,
    format_date_label,
)


def _raw_article(**overrides: object) -> RawArticle:
    payload: dict[str, object] = {
        "article_id": "a1b2c3d4e5f6",
        "title": "Battery news",
        "url": "https://example.com/article",
        "source_name": "Example",
        "adapter": "rss",
        "published_at": datetime(2026, 12, 18, 12, 0),
        "country_hint": "GB",
    }
    payload.update(overrides)
    return RawArticle(**payload)


def test_raw_article_normalizes_naive_datetime_to_utc() -> None:
    article = _raw_article(published_at=datetime(2026, 12, 18, 12, 0))
    assert article.published_at.tzinfo == UTC
    assert article.published_at.hour == 12


def test_raw_article_converts_aware_datetime_to_utc() -> None:
    source_tz = timezone(timedelta(hours=2))
    article = _raw_article(published_at=datetime(2026, 12, 18, 14, 0, tzinfo=source_tz))
    assert article.published_at.tzinfo == UTC
    assert article.published_at.hour == 12


def test_compute_article_id_is_deterministic_and_12_hex_chars() -> None:
    url = "https://example.com/some-path?x=1"
    first = compute_article_id(url)
    second = compute_article_id(url)
    assert first == second
    assert len(first) == 12
    assert all(char in "0123456789abcdef" for char in first)


def test_pass1_batch_response_score_bounds() -> None:
    valid_result = Pass1ArticleResult(
        article_id="a1b2c3d4e5f6",
        is_relevant=True,
        relevance_score=1,
        country="Germany",
        theme="Regulation & Subsidies",
        event_summary="Summary",
        reason="Reason",
    )
    batch = Pass1BatchResponse(results=[valid_result])
    assert batch.results[0].relevance_score == 1

    for invalid_score in (0, 6):
        with pytest.raises(ValidationError):
            Pass1ArticleResult(
                article_id="a1b2c3d4e5f6",
                is_relevant=True,
                relevance_score=invalid_score,
                country="Germany",
                theme="Regulation & Subsidies",
                event_summary="Summary",
                reason="Reason",
            )


def test_executive_brief_json_round_trip() -> None:
    brief = ExecutiveBrief(
        period_label="13 Dec – 20 Dec 2026",
        executive_highlights=["Highlight one", "Highlight two"],
        sections=[
            {
                "group_title": "Germany",
                "items": [
                    {
                        "headline": "Policy update",
                        "theme": "Regulation & Subsidies",
                        "summary": "A policy changed.",
                        "source_article_ids": ["a1b2c3d4e5f6"],
                    }
                ],
            }
        ],
        watch_items=["Watch item"],
    )
    encoded = brief.model_dump_json()
    decoded = ExecutiveBrief.model_validate_json(encoded)
    assert decoded == brief


def test_filtered_article_convenience_properties() -> None:
    article = ExtractedArticle(
        **_raw_article(canonical_url="https://example.com/canonical").model_dump(),
        full_text="Full text content",
        text_source="trafilatura",
        char_count=17,
    )
    filtered = FilteredArticle(
        article=article,
        relevance_score=4,
        country="United Kingdom",
        theme="M&A & Partnerships",
        event_summary="Event",
        reason="Reason",
    )
    assert filtered.article_id == "a1b2c3d4e5f6"
    assert filtered.effective_url == "https://example.com/canonical"
    assert filtered.title == "Battery news"
    assert filtered.source_name == "Example"
    assert filtered.published_at == article.published_at

    fallback_article = article.model_copy(update={"canonical_url": None})
    fallback_filtered = filtered.model_copy(update={"article": fallback_article})
    assert fallback_filtered.effective_url == "https://example.com/article"

    with pytest.raises(ValidationError):
        ExtractedArticle(
            **_raw_article().model_dump(),
            full_text="Full text content",
            text_source="trafilatura",
            char_count=-1,
        )


def test_format_date_label() -> None:
    assert format_date_label(datetime(2026, 12, 18, tzinfo=UTC)) == "18 Dec 2026"


def test_exit_codes_and_exception_hierarchy() -> None:
    assert EXIT_OK == 0
    assert EXIT_CONFIG_ERROR == 1
    assert EXIT_PIPELINE_ERROR == 1
    assert EXIT_LLM_AUTH_OR_BALANCE == 2
    assert EXIT_PDF_WRITE_ERROR == 3

    assert ConfigError("bad").exit_code == 1
    assert LlmAuthOrBalanceError("auth").exit_code == 2
    assert LlmFatalError("fatal").exit_code == 1
    assert PdfWriteError("pdf").exit_code == 3
    assert isinstance(ConfigError("bad"), NewsMonitorError)
    assert NewsMonitorError("plain").exit_code == EXIT_PIPELINE_ERROR
    assert NewsMonitorError("custom", exit_code=9).exit_code == 9
