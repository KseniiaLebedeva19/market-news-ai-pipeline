"""Custom trade RSS/Atom feed and Google News RSS ingestion adapters."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime

import feedparser
import httpx

from news_monitor.config import AppConfig, CountryConfig
from news_monitor.ingest import (
    IngestionStats,
    fetch_with_retries,
    normalize_utc,
    parse_utc_datetime,
    strip_html_tags,
)
from news_monitor.models import RawArticle, compute_article_id

logger = logging.getLogger(__name__)

GOOGLE_NEWS_RSS_ENDPOINT = "https://news.google.com/rss/search"
DEFAULT_PUBLISHER = "Google News"


def _increment_date_discard(stats: IngestionStats | None) -> None:
    if stats is not None:
        stats.discarded_by_date += 1


def _increment_failure(stats: IngestionStats | None) -> None:
    if stats is not None:
        stats.failed_sources += 1


def _entry_date(entry: object) -> datetime | None:
    """Extract a UTC published datetime from a feedparser entry."""
    getter = getattr(entry, "get", None)
    if getter is None:
        return None

    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        value = getter(key)
        if value:
            parsed = parse_utc_datetime(value)
            if parsed is not None:
                return parsed

    for key in ("published", "updated", "created", "pubDate", "dc_date"):
        value = getter(key)
        if value:
            parsed = parse_utc_datetime(value)
            if parsed is not None:
                return parsed
    return None


def _entry_snippet(entry: object) -> str:
    getter = getattr(entry, "get", None)
    if getter is None:
        return ""

    for key in ("summary", "description"):
        value = getter(key)
        if isinstance(value, str) and value.strip():
            return strip_html_tags(value)

    content = getter("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                value = item.get("value")
                if isinstance(value, str) and value.strip():
                    return strip_html_tags(value)
    elif isinstance(content, str) and content.strip():
        return strip_html_tags(content)

    return ""


def _extract_google_publisher(entry: object) -> str:
    getter = getattr(entry, "get", None)
    source = getter("source") if getter is not None else None
    if source is not None:
        title: object = None
        if hasattr(source, "get"):
            title = source.get("title")
        if not title:
            title = getattr(source, "title", None)
        if title and str(title).strip():
            return strip_html_tags(str(title))
        if isinstance(source, str) and source.strip():
            return strip_html_tags(source)
    return DEFAULT_PUBLISHER


def _clean_google_title(title: str, source_name: str) -> str:
    cleaned = strip_html_tags(title)
    suffix = f" - {source_name}"
    if source_name and cleaned.endswith(suffix) and len(cleaned) > len(suffix):
        cleaned = cleaned[: -len(suffix)].strip()
    return cleaned


def _parse_feed(response: httpx.Response, source_label: str) -> feedparser.FeedParserDict | None:
    parsed = feedparser.parse(response.text)
    entries = parsed.get("entries") or []
    if getattr(parsed, "bozo", False) and not entries:
        logger.error(
            "Failed to parse feed XML for %s: %s",
            source_label,
            parsed.get("bozo_exception"),
        )
        return None
    if not entries and not parsed.get("version"):
        logger.warning(
            "Response for %s does not look like an RSS/Atom feed (no version or entries)",
            source_label,
        )
    return parsed


def fetch_rss_feeds(
    config: AppConfig,
    cutoff_utc: datetime,
    *,
    http_client: httpx.Client,
    sleep_fn: Callable[[float], None] = time.sleep,
    stats: IngestionStats | None = None,
) -> list[RawArticle]:
    """Fetch and normalize all configured custom RSS/Atom feeds."""
    if not config.sources.rss_feeds:
        return []

    cutoff = normalize_utc(cutoff_utc)
    articles: list[RawArticle] = []
    for feed_cfg in config.sources.rss_feeds:
        try:
            response = fetch_with_retries(
                http_client,
                feed_cfg.url,
                max_retries=3,
                base_delay=1.0,
                sleep_fn=sleep_fn,
            )
            response.raise_for_status()
            parsed = _parse_feed(response, feed_cfg.name)
            if parsed is None:
                _increment_failure(stats)
                continue
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to fetch RSS feed %s (%s): %s", feed_cfg.name, feed_cfg.url, exc)
            _increment_failure(stats)
            continue

        for entry in parsed.get("entries") or []:
            link = str(entry.get("link") or "").strip()
            if not link:
                logger.debug("Skipping RSS entry without link in feed %s", feed_cfg.name)
                continue

            published_at = _entry_date(entry)
            if published_at is None:
                logger.warning(
                    "Discarding RSS entry with missing/unparseable date from %s: %s",
                    feed_cfg.name,
                    link,
                )
                _increment_date_discard(stats)
                continue
            if published_at < cutoff:
                _increment_date_discard(stats)
                continue

            title = strip_html_tags(str(entry.get("title") or "")) or link
            articles.append(
                RawArticle(
                    article_id=compute_article_id(link),
                    title=title,
                    url=link,
                    source_name=feed_cfg.name,
                    adapter="rss",
                    published_at=published_at,
                    country_hint=feed_cfg.country,
                    snippet=_entry_snippet(entry),
                )
            )

    return articles


def build_google_news_params(
    country: CountryConfig, keyword: str, lookback_days: int
) -> dict[str, str]:
    """Build query parameters for one Google News RSS search request."""
    return {
        "q": f'"{keyword}" when:{lookback_days}d',
        "hl": country.language,
        "gl": country.code,
        "ceid": f"{country.code}:{country.language}",
    }


def fetch_google_news_rss(
    config: AppConfig,
    cutoff_utc: datetime,
    *,
    http_client: httpx.Client,
    sleep_fn: Callable[[float], None] = time.sleep,
    stats: IngestionStats | None = None,
) -> list[RawArticle]:
    """Fetch Google News RSS results per configured country and keyword."""
    if not config.sources.google_news_rss.enabled:
        return []

    cutoff = normalize_utc(cutoff_utc)
    articles: list[RawArticle] = []
    lookback_days = config.monitor.lookback_days

    for country in config.countries:
        for keyword in config.search.keywords:
            params = build_google_news_params(country, keyword, lookback_days)
            label = f"{country.code}/{keyword}"
            try:
                response = fetch_with_retries(
                    http_client,
                    GOOGLE_NEWS_RSS_ENDPOINT,
                    params=params,
                    max_retries=3,
                    base_delay=1.0,
                    sleep_fn=sleep_fn,
                )
                response.raise_for_status()
                parsed = _parse_feed(response, f"Google News {label}")
                if parsed is None:
                    _increment_failure(stats)
                    continue
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Failed to fetch Google News RSS query %s: %s",
                    label,
                    exc,
                )
                _increment_failure(stats)
                continue

            for entry in parsed.get("entries") or []:
                link = str(entry.get("link") or "").strip()
                if not link:
                    logger.debug("Skipping Google News entry without link for %s", label)
                    continue

                published_at = _entry_date(entry)
                if published_at is None:
                    logger.warning(
                        "Discarding Google News entry with missing/unparseable date: %s",
                        link,
                    )
                    _increment_date_discard(stats)
                    continue
                if published_at < cutoff:
                    _increment_date_discard(stats)
                    continue

                source_name = _extract_google_publisher(entry)
                raw_title = str(entry.get("title") or "")
                title = _clean_google_title(raw_title, source_name) or link

                articles.append(
                    RawArticle(
                        article_id=compute_article_id(link),
                        title=title,
                        url=link,
                        source_name=source_name,
                        adapter="google_news_rss",
                        published_at=published_at,
                        country_hint=country.code,
                        snippet=_entry_snippet(entry),
                    )
                )

    return articles


__all__ = [
    "GOOGLE_NEWS_RSS_ENDPOINT",
    "build_google_news_params",
    "fetch_google_news_rss",
    "fetch_rss_feeds",
]
