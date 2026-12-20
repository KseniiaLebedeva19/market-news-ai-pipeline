import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from news_monitor.config import AppConfig, load_config
from news_monitor.llm.summary_pass import (
    build_empty_brief,
    build_pass2_system_prompt,
    build_pass2_user_prompt,
    format_period_label,
    resolve_brief_citations,
    run_summary_pass,
)
from news_monitor.models import (
    BriefItem,
    BriefSection,
    ExecutiveBrief,
    ExtractedArticle,
    FilteredArticle,
    LlmAuthOrBalanceError,
    LlmFatalError,
    LlmResponseValidationError,
    LlmTransientError,
    RenderedBrief,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"

START_UTC = datetime(2026, 12, 13, 7, 0, tzinfo=UTC)
END_UTC = datetime(2026, 12, 20, 7, 0, tzinfo=UTC)


def _base_config(**monitor_updates: Any) -> AppConfig:
    config, _ = load_config(CONFIG_PATH, env_path=Path("/nonexistent/.env"))
    if not monitor_updates:
        return config
    monitor = config.monitor.model_copy(update=monitor_updates)
    return config.model_copy(update={"monitor": monitor})


def _filtered_article(
    index: int,
    *,
    published_at: datetime | None = None,
    canonical_url: str | None = None,
    full_text: str | None = None,
) -> FilteredArticle:
    article_id = f"{index:012x}"
    body = full_text if full_text is not None else f"Full body text for article {index}."
    article = ExtractedArticle(
        article_id=article_id,
        title=f"Battery market article {index}",
        url=f"https://example.com/article-{index}",
        canonical_url=canonical_url,
        source_name=f"Source {index}",
        adapter="rss",
        published_at=published_at or datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
        country_hint="DE",
        snippet="snippet",
        full_text=body,
        text_source="trafilatura",
        char_count=len(body),
    )
    return FilteredArticle(
        article=article,
        relevance_score=4,
        country="Germany",
        theme="Regulation & Subsidies",
        event_summary=f"Concrete event for article {index}",
        reason="Matches criteria",
    )


def _executive_brief(
    *,
    article_ids: list[str] | None = None,
    period_label: str = "13 Dec – 20 Dec 2026",
    sections: list[BriefSection] | None = None,
) -> ExecutiveBrief:
    if sections is None:
        ids = article_ids if article_ids is not None else ["000000000001"]
        sections = [
            BriefSection(
                group_title="Germany",
                items=[
                    BriefItem(
                        headline="Home battery subsidy update",
                        theme="Regulation & Subsidies",
                        summary="Germany announced a new subsidy. It supports demand.",
                        source_article_ids=ids,
                    )
                ],
            )
        ]
    return ExecutiveBrief(
        period_label=period_label,
        executive_highlights=["Germany announced a new home battery subsidy."],
        sections=sections,
        watch_items=["Watch implementation details."],
    )


class _StubLlmClient:
    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def call_json(self, **kwargs: Any) -> ExecutiveBrief:
        self.calls.append(kwargs)
        return self.handler(kwargs)


def _article_ids_from_user_prompt(user_prompt: str) -> list[str]:
    parsed = json.loads(user_prompt)
    return [item["article_id"] for item in parsed["articles"]]


def test_format_period_label_same_year_and_cross_year() -> None:
    assert format_period_label(START_UTC, END_UTC) == "13 Dec – 20 Dec 2026"
    assert (
        format_period_label(
            datetime(2026, 12, 28, 7, 0, tzinfo=UTC),
            datetime(2027, 1, 4, 7, 0, tzinfo=UTC),
        )
        == "28 Dec 2026 – 4 Jan 2027"
    )
    # Single-digit days do not carry a leading zero.
    assert (
        format_period_label(
            datetime(2026, 12, 5, 7, 0, tzinfo=UTC),
            datetime(2026, 12, 12, 7, 0, tzinfo=UTC),
        )
        == "5 Dec – 12 Dec 2026"
    )


def test_zero_relevant_articles_short_circuits_without_llm_call() -> None:
    config = _base_config()

    def handler(_: dict[str, Any]) -> ExecutiveBrief:
        raise AssertionError("LLM must not be called when there are no filtered articles")

    stub = _StubLlmClient(handler)
    rendered = run_summary_pass(
        [],
        config,
        stub,  # type: ignore[arg-type]
        start_utc=START_UTC,
        end_utc=END_UTC,
        articles_scanned=42,
    )

    assert stub.calls == []
    assert rendered == RenderedBrief(
        report_title=config.monitor.report_title,
        product_category=config.monitor.product_category,
        countries=[country.name for country in config.countries],
        period_label="13 Dec – 20 Dec 2026",
        generated_at=END_UTC,
        group_by=config.monitor.group_by,
        is_empty=True,
        executive_highlights=[],
        sections=[],
        watch_items=[],
        articles_scanned=42,
        relevant_events=0,
    )


def test_build_empty_brief_fields() -> None:
    config = _base_config()
    brief = build_empty_brief(
        config,
        start_utc=START_UTC,
        end_utc=END_UTC,
        articles_scanned=7,
    )
    assert brief.is_empty is True
    assert brief.relevant_events == 0
    assert brief.articles_scanned == 7
    assert brief.executive_highlights == []
    assert brief.sections == []
    assert brief.watch_items == []
    assert brief.period_label == "13 Dec – 20 Dec 2026"
    assert brief.countries == ["United Kingdom", "Germany"]
    assert brief.generated_at == END_UTC


def test_standard_run_calls_pass2_once_with_all_filtered_articles() -> None:
    config = _base_config()
    articles = [_filtered_article(index) for index in range(1, 4)]
    brief = _executive_brief(article_ids=[articles[0].article_id, articles[1].article_id])

    stub = _StubLlmClient(lambda _: brief)
    rendered = run_summary_pass(
        articles,
        config,
        stub,  # type: ignore[arg-type]
        start_utc=START_UTC,
        end_utc=END_UTC,
        articles_scanned=15,
    )

    assert len(stub.calls) == 1
    call = stub.calls[0]
    assert call["stage"] == "pass2_synthesis"
    assert call["thinking_enabled"] is config.llm.pass2_thinking is False
    assert call["batch_index"] is None
    assert call["max_tokens"] == 8192
    assert call["response_model"] is ExecutiveBrief
    assert _article_ids_from_user_prompt(call["user_prompt"]) == [
        article.article_id for article in articles
    ]
    assert rendered.is_empty is False
    assert rendered.articles_scanned == 15
    assert rendered.relevant_events == 3
    assert len(rendered.sections) == 1
    assert len(rendered.sections[0].items[0].citations) == 2


def test_pass2_thinking_true_is_forwarded() -> None:
    config, _ = load_config(CONFIG_PATH, env_path=Path("/nonexistent/.env"))
    llm = config.llm.model_copy(update={"pass2_thinking": True})
    config = config.model_copy(update={"llm": llm})
    articles = [_filtered_article(1)]

    stub = _StubLlmClient(lambda _: _executive_brief(article_ids=[articles[0].article_id]))
    run_summary_pass(
        articles,
        config,
        stub,  # type: ignore[arg-type]
        start_utc=START_UTC,
        end_utc=END_UTC,
        articles_scanned=1,
    )

    assert len(stub.calls) == 1
    assert stub.calls[0]["thinking_enabled"] is True


def test_pass2_prompts_cover_grouping_modes_language_cap_and_citations() -> None:
    base = _base_config()
    country_prompt = build_pass2_system_prompt(
        base.model_copy(
            update={"monitor": base.monitor.model_copy(update={"group_by": "country"})}
        ),
        "13 Dec – 20 Dec 2026",
    )
    theme_prompt = build_pass2_system_prompt(
        base.model_copy(
            update={"monitor": base.monitor.model_copy(update={"group_by": "theme"})}
        ),
        "13 Dec – 20 Dec 2026",
    )
    combined_prompt = build_pass2_system_prompt(
        base.model_copy(
            update={
                "monitor": base.monitor.model_copy(
                    update={"group_by": "country_then_theme", "output_language": "German"}
                )
            }
        ),
        "13 Dec – 20 Dec 2026",
    )

    assert "one section per covered country" in country_prompt
    assert "country name" in country_prompt
    assert "one section per configured event theme" in theme_prompt
    assert "theme name" in theme_prompt
    assert "Germany — Regulation & Subsidies" in combined_prompt
    assert "country_then_theme" in combined_prompt
    assert "in German" in combined_prompt

    for prompt in (country_prompt, theme_prompt, combined_prompt):
        assert "JSON" in prompt
        assert "ExecutiveBrief" in prompt
        assert "period_label" in prompt
        assert "executive_highlights" in prompt
        assert "sections" in prompt
        assert "group_title" in prompt
        assert "headline" in prompt
        assert "theme" in prompt
        assert "summary" in prompt
        assert "source_article_ids" in prompt
        assert "watch_items" in prompt
        assert "3-5" in prompt or "3–5" in prompt
        assert "8-12" in prompt and "8–12" in prompt
        assert "12 words" in prompt
        assert "2-3" in prompt or "2–3" in prompt
        assert "1-2" in prompt or "1–2" in prompt
        assert "never URLs, never fabricated IDs" in prompt
        assert "Consumer Energy Storage & Home Batteries" in prompt
        assert "United Kingdom" in prompt
        assert "Regulation & Subsidies" in prompt


def test_build_pass2_user_prompt_serializes_required_fields() -> None:
    article = _filtered_article(
        7,
        published_at=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
        canonical_url="https://canonical.example.com/article-7",
        full_text="Truncated full body text.",
    )
    payload = json.loads(build_pass2_user_prompt([article], "13 Dec – 20 Dec 2026"))

    assert payload["period_label"] == "13 Dec – 20 Dec 2026"
    item = payload["articles"][0]
    assert item["article_id"] == article.article_id
    assert item["title"] == article.title
    assert item["source_name"] == article.source_name
    assert item["published_at"] == "2026-12-18T12:00:00+00:00"
    assert item["url"] == "https://canonical.example.com/article-7"
    assert item["country"] == "Germany"
    assert item["theme"] == "Regulation & Subsidies"
    assert item["relevance_score"] == 4
    assert item["event_summary"] == article.event_summary
    assert item["full_text"] == "Truncated full body text."


def test_effective_url_falls_back_to_original_url() -> None:
    article = _filtered_article(9, canonical_url=None)
    payload = json.loads(build_pass2_user_prompt([article], "13 Dec – 20 Dec 2026"))
    assert payload["articles"][0]["url"] == "https://example.com/article-9"


def test_citation_resolution_verifies_urls_sources_dates_and_deduplicates(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = _base_config()
    canonical_article = _filtered_article(
        1,
        canonical_url="https://canonical.example.com/one",
        published_at=datetime(2026, 12, 5, 12, 0, tzinfo=UTC),
    )
    fallback_article = _filtered_article(
        2,
        canonical_url=None,
        published_at=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
    )
    articles = [canonical_article, fallback_article]
    brief = _executive_brief(
        article_ids=[
            canonical_article.article_id,
            canonical_article.article_id,
            fallback_article.article_id,
        ]
    )

    rendered, dropped = resolve_brief_citations(
        brief,
        articles,
        config,
        start_utc=START_UTC,
        end_utc=END_UTC,
        articles_scanned=12,
    )

    assert dropped == []
    assert rendered.is_empty is False
    assert rendered.period_label == "13 Dec – 20 Dec 2026"
    assert rendered.relevant_events == 2
    assert rendered.articles_scanned == 12
    citations = rendered.sections[0].items[0].citations
    assert [citation.article_id for citation in citations] == [
        canonical_article.article_id,
        fallback_article.article_id,
    ]
    assert citations[0].url == "https://canonical.example.com/one"
    assert citations[0].source_name == "Source 1"
    assert citations[0].published_at == datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    assert citations[0].date_label == "5 Dec 2026"
    assert citations[1].url == "https://example.com/article-2"
    assert citations[1].source_name == "Source 2"
    assert citations[1].date_label == "18 Dec 2026"
    assert "Dropped" not in caplog.text


def test_hallucinated_ids_are_dropped_with_warning_and_ungrounded_items_removed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = _base_config()
    article = _filtered_article(1)
    brief = ExecutiveBrief(
        period_label="",
        executive_highlights=["Highlight"],
        sections=[
            BriefSection(
                group_title="Germany",
                items=[
                    BriefItem(
                        headline="Grounded item",
                        theme="Regulation & Subsidies",
                        summary="Valid summary.",
                        source_article_ids=["ffffffffffff", article.article_id],
                    ),
                    BriefItem(
                        headline="Ungrounded item",
                        theme="M&A & Partnerships",
                        summary="No valid citation.",
                        source_article_ids=["eeeeeeeeeeee"],
                    ),
                ],
            ),
            BriefSection(
                group_title="United Kingdom",
                items=[
                    BriefItem(
                        headline="All unknown section item",
                        theme="Supply Chain & Tariffs",
                        summary="Unknown citations only.",
                        source_article_ids=["dddddddddddd"],
                    )
                ],
            ),
        ],
        watch_items=["Watch something"],
    )

    with caplog.at_level(logging.WARNING, logger="news_monitor.llm.summary_pass"):
        rendered, dropped = resolve_brief_citations(
            brief,
            [article],
            config,
            start_utc=START_UTC,
            end_utc=END_UTC,
            articles_scanned=5,
        )

    assert dropped == ["ffffffffffff", "eeeeeeeeeeee", "dddddddddddd"]
    assert rendered.period_label == "13 Dec – 20 Dec 2026"
    assert rendered.is_empty is False
    assert [section.group_title for section in rendered.sections] == ["Germany"]
    items = rendered.sections[0].items
    assert [item.headline for item in items] == ["Grounded item"]
    assert [citation.article_id for citation in items[0].citations] == [article.article_id]
    assert "ffffffffffff" in caplog.text
    assert "Dropped hallucinated/unknown article_id" in caplog.text
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_all_ungrounded_items_produce_empty_rendered_brief_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = _base_config()
    article = _filtered_article(1)
    brief = _executive_brief(article_ids=["ffffffffffff"])

    with caplog.at_level(logging.WARNING, logger="news_monitor.llm.summary_pass"):
        rendered, dropped = resolve_brief_citations(
            brief,
            [article],
            config,
            start_utc=START_UTC,
            end_utc=END_UTC,
            articles_scanned=3,
        )

    assert dropped == ["ffffffffffff"]
    assert rendered.is_empty is True
    assert rendered.sections == []
    assert rendered.relevant_events == 1
    assert any(record.levelno == logging.WARNING for record in caplog.records)


@pytest.mark.parametrize(
    "error",
    [
        LlmAuthOrBalanceError("DeepSeek authentication/balance failure (HTTP 401)"),
        LlmAuthOrBalanceError("DeepSeek authentication/balance failure (HTTP 402)"),
        LlmFatalError("non-retryable API failure"),
        LlmTransientError("retries exhausted"),
        LlmResponseValidationError("invalid JSON after retry"),
    ],
)
def test_fatal_llm_errors_propagate_from_summary_pass(error: Exception) -> None:
    config = _base_config()
    articles = [_filtered_article(1)]

    def handler(_: dict[str, Any]) -> ExecutiveBrief:
        raise error

    stub = _StubLlmClient(handler)
    with pytest.raises(type(error)) as exc_info:
        run_summary_pass(
            articles,
            config,
            stub,  # type: ignore[arg-type]
            start_utc=START_UTC,
            end_utc=END_UTC,
            articles_scanned=1,
        )

    assert exc_info.value is error
    assert len(stub.calls) == 1
