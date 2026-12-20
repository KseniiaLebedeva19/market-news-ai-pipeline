"""Stage 4 Pass 2 executive synthesis and deterministic citation resolution."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

from news_monitor.config import AppConfig
from news_monitor.llm.client import DeepSeekClient
from news_monitor.models import (
    ExecutiveBrief,
    FilteredArticle,
    RenderedBrief,
    ResolvedBriefItem,
    ResolvedBriefSection,
    ResolvedCitation,
)

logger = logging.getLogger(__name__)


def _format_day_month(dt: datetime) -> str:
    return dt.strftime("%d %b").lstrip("0")


def format_period_label(start_utc: datetime, end_utc: datetime) -> str:
    """Format a UTC reporting window like ``13 Dec – 20 Dec 2026``."""

    start = start_utc.replace(tzinfo=UTC) if start_utc.tzinfo is None else start_utc.astimezone(UTC)
    end = end_utc.replace(tzinfo=UTC) if end_utc.tzinfo is None else end_utc.astimezone(UTC)

    start_label = _format_day_month(start)
    end_label = _format_day_month(end)

    if start.year != end.year:
        return f"{start_label} {start.year} – {end_label} {end.year}"
    return f"{start_label} – {end_label} {end.year}"


def build_empty_brief(
    config: AppConfig,
    *,
    start_utc: datetime,
    end_utc: datetime,
    articles_scanned: int,
) -> RenderedBrief:
    """Build the deterministic zero-relevant-events brief without calling Pass 2."""

    return RenderedBrief(
        report_title=config.monitor.report_title,
        product_category=config.monitor.product_category,
        countries=[country.name for country in config.countries],
        period_label=format_period_label(start_utc, end_utc),
        generated_at=end_utc,
        group_by=config.monitor.group_by,
        is_empty=True,
        executive_highlights=[],
        sections=[],
        watch_items=[],
        articles_scanned=articles_scanned,
        relevant_events=0,
    )


def _grouping_instruction(config: AppConfig) -> str:
    group_by = config.monitor.group_by
    if group_by == "country":
        return (
            "Grouping mode 'country': create one section per covered country "
            "(group_title MUST be the country name)."
        )
    if group_by == "theme":
        return (
            "Grouping mode 'theme': create one section per configured event theme "
            "(group_title MUST be the configured theme name)."
        )
    return (
        "Grouping mode 'country_then_theme': group sections by country and then by event "
        "theme (for example group_title 'Germany — Regulation & Subsidies', ordered by "
        "country and then theme)."
    )


def build_pass2_system_prompt(config: AppConfig, period_label: str) -> str:
    """Build the Pass 2 executive-synthesis system prompt."""

    countries = "\n".join(f"- {country.name}" for country in config.countries)
    themes = "\n".join(f"- {theme}" for theme in config.relevance_criteria.include_themes)
    example_country = config.countries[0].name
    example_theme = config.relevance_criteria.include_themes[0]
    schema_example = json.dumps(
        {
            "period_label": period_label,
            "executive_highlights": [
                "3-5 concise bullet points capturing the week's highest-impact developments."
            ],
            "sections": [
                {
                    "group_title": example_country,
                    "items": [
                        {
                            "headline": "Short management headline (max 12 words)",
                            "theme": example_theme,
                            "summary": (
                                "2-3 crisp sentences covering what happened and why it matters."
                            ),
                            "source_article_ids": ["a1b2c3d4e5f6"],
                        }
                    ],
                }
            ],
            "watch_items": [
                "Optional 1-2 short forward-looking items to monitor next week."
            ],
        },
        ensure_ascii=False,
        indent=2,
    )

    return (
        "You are a senior market intelligence analyst writing an executive weekly brief "
        f"in {config.monitor.output_language} for the product category: "
        f"{config.monitor.product_category}.\n\n"
        f"Reporting period: {period_label}\n\n"
        "Covered countries:\n"
        f"{countries}\n\n"
        "Configured event themes:\n"
        f"{themes}\n\n"
        f"{_grouping_instruction(config)}\n\n"
        "Synthesize all relevant articles in the input payload into a concise, "
        "management-ready brief.\n\n"
        "Length control (to fit the rendered PDF within "
        f"{config.pdf.target_pages} pages):\n"
        "- executive_highlights: 3-5 (3–5) concise bullet points capturing the week's "
        "highest-impact developments.\n"
        "- Cap the total number of news items across all sections at 8-12 (8–12) "
        "highest-impact developments. Merge duplicate stories that cover the same "
        "underlying event into a single item that cites multiple source_article_ids.\n"
        "- headline: a short management headline of max 12 words.\n"
        "- summary: 2-3 (2–3) crisp sentences covering what happened and why it matters.\n"
        "- watch_items: optional 1-2 (1–2) short forward-looking items to monitor next week.\n\n"
        "Strict Citation Rule:\n"
        "- source_article_ids MUST contain ONLY exact article_id strings present in the "
        "user input payload — never URLs, never fabricated IDs.\n"
        "- Every source_article_ids entry must be copied exactly from an input article_id.\n\n"
        "Return ONLY a single valid JSON object matching the ExecutiveBrief schema exactly, "
        "with no markdown fences and no extra prose:\n"
        f"{schema_example}\n\n"
        "The top-level JSON object MUST contain the keys 'period_label', "
        "'executive_highlights', 'sections', and 'watch_items'. Each section contains "
        "'group_title' and 'items', and each item contains 'headline', 'theme', "
        "'summary', and 'source_article_ids'.\n"
    )


def build_pass2_user_prompt(
    filtered_articles: list[FilteredArticle], period_label: str
) -> str:
    """Serialize all Pass 1 relevant articles as JSON for Pass 2 synthesis."""

    payload = {
        "period_label": period_label,
        "articles": [
            {
                "article_id": filtered.article_id,
                "title": filtered.title,
                "source_name": filtered.source_name,
                "published_at": filtered.published_at.astimezone(UTC).isoformat(),
                "url": filtered.effective_url,
                "country": filtered.country,
                "theme": filtered.theme,
                "relevance_score": filtered.relevance_score,
                "event_summary": filtered.event_summary,
                "full_text": filtered.article.full_text,
            }
            for filtered in filtered_articles
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def resolve_brief_citations(
    brief: ExecutiveBrief,
    filtered_articles: list[FilteredArticle],
    config: AppConfig,
    *,
    start_utc: datetime,
    end_utc: datetime,
    articles_scanned: int,
) -> tuple[RenderedBrief, list[str]]:
    """Deterministically resolve cited article_ids to verified metadata and URLs."""

    article_map = {article.article_id: article for article in filtered_articles}
    dropped_ids: list[str] = []
    resolved_sections: list[ResolvedBriefSection] = []

    for section in brief.sections:
        resolved_items: list[ResolvedBriefItem] = []
        for item in section.items:
            seen_ids: set[str] = set()
            citations: list[ResolvedCitation] = []
            for aid in item.source_article_ids:
                if aid in seen_ids:
                    continue
                seen_ids.add(aid)
                article = article_map.get(aid)
                if article is None:
                    logger.warning(
                        "Dropped hallucinated/unknown article_id %r from section %r item %r",
                        aid,
                        section.group_title,
                        item.headline,
                    )
                    dropped_ids.append(aid)
                    continue
                citations.append(
                    ResolvedCitation(
                        article_id=aid,
                        source_name=article.source_name,
                        url=article.effective_url,
                        published_at=article.published_at,
                        date_label=article.published_at.strftime("%d %b %Y").lstrip("0"),
                    )
                )

            if not citations:
                logger.warning(
                    "Dropped ungrounded brief item %r in section %r: no verified citations "
                    "remained",
                    item.headline,
                    section.group_title,
                )
                continue

            resolved_items.append(
                ResolvedBriefItem(
                    headline=item.headline,
                    theme=item.theme,
                    summary=item.summary,
                    citations=citations,
                )
            )

        if not resolved_items:
            logger.warning(
                "Dropped empty brief section %r after citation resolution",
                section.group_title,
            )
            continue

        resolved_sections.append(
            ResolvedBriefSection(group_title=section.group_title, items=resolved_items)
        )

    is_empty = len(resolved_sections) == 0
    if is_empty:
        logger.warning(
            "All brief items were ungrounded/dropped; returning an empty rendered brief"
        )

    rendered = RenderedBrief(
        report_title=config.monitor.report_title,
        product_category=config.monitor.product_category,
        countries=[country.name for country in config.countries],
        period_label=brief.period_label or format_period_label(start_utc, end_utc),
        generated_at=end_utc,
        group_by=config.monitor.group_by,
        is_empty=is_empty,
        executive_highlights=brief.executive_highlights,
        sections=resolved_sections,
        watch_items=brief.watch_items,
        articles_scanned=articles_scanned,
        relevant_events=len(filtered_articles),
    )
    return rendered, dropped_ids


def run_summary_pass(
    filtered_articles: list[FilteredArticle],
    config: AppConfig,
    llm_client: DeepSeekClient,
    *,
    start_utc: datetime,
    end_utc: datetime,
    articles_scanned: int,
) -> RenderedBrief:
    """Run Stage 4 Pass 2 synthesis, short-circuiting when no articles are relevant."""

    if len(filtered_articles) == 0:
        return build_empty_brief(
            config,
            start_utc=start_utc,
            end_utc=end_utc,
            articles_scanned=articles_scanned,
        )

    period_label = format_period_label(start_utc, end_utc)
    system_prompt = build_pass2_system_prompt(config, period_label)
    user_prompt = build_pass2_user_prompt(filtered_articles, period_label)

    brief = llm_client.call_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=ExecutiveBrief,
        stage="pass2_synthesis",
        thinking_enabled=config.llm.pass2_thinking,
        batch_index=None,
        max_tokens=8192,
    )

    rendered, _ = resolve_brief_citations(
        brief,
        filtered_articles,
        config,
        start_utc=start_utc,
        end_utc=end_utc,
        articles_scanned=articles_scanned,
    )
    return rendered


__all__ = [
    "build_empty_brief",
    "build_pass2_system_prompt",
    "build_pass2_user_prompt",
    "format_period_label",
    "resolve_brief_citations",
    "run_summary_pass",
]
