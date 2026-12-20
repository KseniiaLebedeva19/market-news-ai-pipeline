"""Stage 3 Pass 1 relevance filtering and tagging."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC

from news_monitor.config import AppConfig
from news_monitor.llm.client import DeepSeekClient
from news_monitor.models import (
    ExtractedArticle,
    FilteredArticle,
    LlmAuthOrBalanceError,
    LlmResponseValidationError,
    LlmTransientError,
    Pass1BatchResponse,
)

logger = logging.getLogger(__name__)

MIN_RELEVANCE_SCORE = 3


@dataclass
class FilterPassStats:
    """Counters describing one Pass 1 relevance filtering run."""

    total_batches: int = 0
    failed_batches: int = 0
    evaluated_count: int = 0
    relevant_count: int = 0


def build_pass1_system_prompt(config: AppConfig) -> str:
    """Build the byte-stable Pass 1 system prompt shared by every batch."""

    countries = "\n".join(
        f"- {country.name} (code: {country.code})" for country in config.countries
    )
    include_themes = "\n".join(
        f"- {theme}" for theme in config.relevance_criteria.include_themes
    )
    exclude_rules = (
        "\n".join(f"- {rule}" for rule in config.relevance_criteria.exclude_rules)
        or "- None"
    )

    example_country = config.countries[0].name
    example_theme = config.relevance_criteria.include_themes[0]
    schema_example = json.dumps(
        {
            "results": [
                {
                    "article_id": "a1b2c3d4e5f6",
                    "is_relevant": True,
                    "relevance_score": 4,
                    "country": example_country,
                    "theme": example_theme,
                    "event_summary": "One-sentence factual summary of the concrete market event.",
                    "reason": "Brief justification tied to config criteria.",
                }
            ]
        },
        ensure_ascii=False,
        indent=2,
    )

    return (
        "You are a precise market news relevance analyst. Evaluate each provided news "
        f"article against the target product category: {config.monitor.product_category}.\n\n"
        "Covered countries:\n"
        f"{countries}\n\n"
        "Include themes / relevance criteria:\n"
        f"{include_themes}\n\n"
        "Exclude rules (mark matching articles as not relevant):\n"
        f"{exclude_rules}\n\n"
        "For each article, decide whether it describes a concrete, material market event "
        "relevant to the target product category and covered countries. Tag the most "
        "appropriate country and one of the configured include themes.\n\n"
        "Relevance score rubric (integer 1-5):\n"
        "- 1: Completely irrelevant or excluded.\n"
        "- 2: Tangential mention with no material market event.\n"
        "- 3: Relevant market event with moderate significance.\n"
        "- 4: Clearly relevant, impactful market event.\n"
        "- 5: Highly material, high-impact market event.\n\n"
        "Return ONLY a single valid JSON object matching the Pass1BatchResponse schema "
        "exactly, with no markdown fences and no extra prose:\n"
        f"{schema_example}\n\n"
        "Rules:\n"
        "- The top-level JSON object MUST contain a 'results' array.\n"
        "- Return exactly one result entry for every input article_id.\n"
        "- Never invent article_id values and never omit an input article_id.\n"
        "- Use the exact configured theme names when assigning theme.\n"
        "- Use the country name from the covered countries list when assigning country.\n"
        "- event_summary must be one factual sentence; reason must briefly tie back to criteria.\n"
    )


def build_pass1_user_prompt(batch: list[ExtractedArticle]) -> str:
    """Serialize a batch of extracted articles as clean JSON for Pass 1."""

    payload = {
        "articles": [
            {
                "article_id": article.article_id,
                "title": article.title,
                "source_name": article.source_name,
                "published_at": article.published_at.astimezone(UTC).isoformat(),
                "country_hint": article.country_hint,
                "text_source": article.text_source,
                "full_text": article.full_text,
            }
            for article in batch
        ]
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def run_filter_pass(
    articles: list[ExtractedArticle],
    config: AppConfig,
    llm_client: DeepSeekClient,
) -> tuple[list[FilteredArticle], FilterPassStats]:
    """Run Stage 3 Pass 1 over all articles, isolating failed batches."""

    stats = FilterPassStats()
    if not articles:
        return [], stats

    batch_size = config.llm.pass1_batch_size
    system_prompt = build_pass1_system_prompt(config)
    filtered_articles: list[FilteredArticle] = []

    batches = [
        articles[index : index + batch_size]
        for index in range(0, len(articles), batch_size)
    ]

    for batch_index, batch in enumerate(batches, start=1):
        stats.total_batches += 1
        user_prompt = build_pass1_user_prompt(batch)
        try:
            response = llm_client.call_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=Pass1BatchResponse,
                stage="pass1_filter",
                thinking_enabled=config.llm.pass1_thinking,
                batch_index=batch_index,
                max_tokens=4096,
            )
        except LlmAuthOrBalanceError:
            raise
        except (LlmTransientError, LlmResponseValidationError) as exc:
            stats.failed_batches += 1
            logger.error(
                "Pass 1 batch %d/%d failed and was skipped: %s",
                batch_index,
                len(batches),
                exc,
            )
            continue

        article_map = {article.article_id: article for article in batch}
        seen_ids: set[str] = set()

        for result in response.results:
            if result.article_id not in article_map:
                logger.warning(
                    "Ignoring unknown/hallucinated article_id %r from Pass 1 batch %d",
                    result.article_id,
                    batch_index,
                )
                continue
            if result.article_id in seen_ids:
                logger.warning(
                    "Ignoring duplicate article_id %r from Pass 1 batch %d",
                    result.article_id,
                    batch_index,
                )
                continue
            seen_ids.add(result.article_id)
            stats.evaluated_count += 1

            if result.is_relevant is True and result.relevance_score >= MIN_RELEVANCE_SCORE:
                source_article = article_map[result.article_id]
                filtered_articles.append(
                    FilteredArticle(
                        article=source_article,
                        relevance_score=result.relevance_score,
                        country=result.country,
                        theme=result.theme,
                        event_summary=result.event_summary,
                        reason=result.reason,
                    )
                )
                stats.relevant_count += 1

    return filtered_articles, stats


__all__ = [
    "FilterPassStats",
    "MIN_RELEVANCE_SCORE",
    "build_pass1_system_prompt",
    "build_pass1_user_prompt",
    "run_filter_pass",
]
