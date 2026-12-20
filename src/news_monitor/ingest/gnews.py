"""Optional GNews API v4 ingestion adapter."""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

import httpx

from news_monitor.config import AppConfig, RuntimeSecrets
from news_monitor.ingest import (
    IngestionStats,
    fetch_with_retries,
    normalize_utc,
    parse_utc_datetime,
    strip_html_tags,
)
from news_monitor.models import RawArticle, compute_article_id

logger = logging.getLogger(__name__)

GNEWS_SEARCH_ENDPOINT = "https://gnews.io/api/v4/search"
GNEWS_MAX_ARTICLES = 10


def _increment_date_discard(stats: IngestionStats | None) -> None:
    if stats is not None:
        stats.discarded_by_date += 1


def _increment_failure(stats: IngestionStats | None) -> None:
    if stats is not None:
        stats.failed_sources += 1


def _resolve_api_key(secrets: RuntimeSecrets | None) -> str | None:
    if secrets is not None and secrets.gnews_api_key:
        value = secrets.gnews_api_key.strip()
        if value:
            return value
    env_value = os.environ.get("GNEWS_API_KEY", "").strip()
    return env_value or None


def _redact_secret(text: str, api_key: str) -> str:
    """Remove API keys and apikey query parameter values from text."""
    redacted = re.sub(r"(?i)apikey=[^&\s'\"]+", "apikey=***", text)
    if api_key:
        redacted = redacted.replace(api_key, "***")
    return redacted


def build_gnews_params(
    config: AppConfig,
    country_code: str,
    language: str,
    cutoff_utc: datetime,
    api_key: str,
) -> dict[str, str | int]:
    """Build query parameters for a GNews search request."""
    keywords: list[str] = []
    for keyword in config.search.keywords:
        normalized = str(keyword).strip().replace('"', "").strip()
        if normalized:
            keywords.append(normalized)
    query = " OR ".join(f'"{kw}"' for kw in keywords)
    return {
        "q": query,
        "country": country_code.lower(),
        "lang": language,
        "from": normalize_utc(cutoff_utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "max": GNEWS_MAX_ARTICLES,
        "apikey": api_key,
    }


def _extract_source_name(article: dict[str, Any]) -> str:
    source = article.get("source")
    if isinstance(source, dict):
        name = source.get("name")
        if name and str(name).strip():
            return strip_html_tags(str(name))
    elif isinstance(source, str) and source.strip():
        return strip_html_tags(source)
    return "GNews"


def fetch_gnews(
    config: AppConfig,
    cutoff_utc: datetime,
    *,
    http_client: httpx.Client,
    secrets: RuntimeSecrets | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    stats: IngestionStats | None = None,
) -> list[RawArticle]:
    """Fetch GNews articles when enabled and an API key is available."""
    if not config.sources.gnews.enabled:
        return []

    api_key = _resolve_api_key(secrets)
    if not api_key:
        logger.error(
            "GNEWS_API_KEY is required when sources.gnews.enabled=true; skipping GNews ingestion"
        )
        _increment_failure(stats)
        return []

    cutoff = normalize_utc(cutoff_utc)
    articles: list[RawArticle] = []

    for country in config.countries:
        params = build_gnews_params(
            config,
            country.code,
            country.language,
            cutoff,
            api_key,
        )
        try:
            response = fetch_with_retries(
                http_client,
                GNEWS_SEARCH_ENDPOINT,
                params=params,
                max_retries=3,
                base_delay=1.0,
                sleep_fn=sleep_fn,
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as exc:
            logger.error(
                "Failed to fetch GNews for %s: HTTP %d; skipping",
                country.code,
                exc.response.status_code,
            )
            _increment_failure(stats)
            continue
        except Exception as exc:  # noqa: BLE001
            safe_message = _redact_secret(str(exc), api_key)
            logger.error("Failed to fetch GNews for %s: %s", country.code, safe_message)
            _increment_failure(stats)
            continue

        if not isinstance(payload, dict):
            logger.error("Unexpected GNews response payload for %s; skipping", country.code)
            _increment_failure(stats)
            continue

        raw_articles = payload.get("articles", [])
        if not isinstance(raw_articles, list):
            logger.error("Unexpected GNews articles field for %s; skipping", country.code)
            _increment_failure(stats)
            continue

        for article in raw_articles:
            if not isinstance(article, dict):
                continue
            url = str(article.get("url") or "").strip()
            if not url:
                continue

            published_at = parse_utc_datetime(article.get("publishedAt"))
            if published_at is None:
                logger.warning(
                    "Discarding GNews article with missing/unparseable publishedAt: %s",
                    url,
                )
                _increment_date_discard(stats)
                continue
            if published_at < cutoff:
                _increment_date_discard(stats)
                continue

            title = strip_html_tags(str(article.get("title") or "")) or url
            snippet = strip_html_tags(
                str(article.get("description") or article.get("content") or "")
            )
            articles.append(
                RawArticle(
                    article_id=compute_article_id(url),
                    title=title,
                    url=url,
                    source_name=_extract_source_name(article),
                    adapter="gnews",
                    published_at=published_at,
                    country_hint=country.code,
                    snippet=snippet,
                )
            )

    return articles


__all__ = [
    "GNEWS_SEARCH_ENDPOINT",
    "build_gnews_params",
    "fetch_gnews",
]
