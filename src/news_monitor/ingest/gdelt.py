"""GDELT DOC 2.0 API ingestion adapter with polite pacing and retries."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

import httpx

from news_monitor.config import AppConfig, CountryConfig
from news_monitor.ingest import (
    DEFAULT_USER_AGENT,
    IngestionStats,
    normalize_utc,
    parse_utc_datetime,
    strip_html_tags,
)
from news_monitor.models import RawArticle, compute_article_id

logger = logging.getLogger(__name__)

GDELT_DOC_ENDPOINT = "https://api.gdeltproject.org/api/v2/doc/doc"
MAX_GDELT_RECORDS = 250


def _increment_date_discard(stats: IngestionStats | None) -> None:
    if stats is not None:
        stats.discarded_by_date += 1


def _increment_failure(stats: IngestionStats | None) -> None:
    if stats is not None:
        stats.failed_sources += 1


def build_gdelt_query(keywords: list[str], source_country: str) -> str:
    """Build a GDELT DOC query combining keyword OR clauses and source country."""
    cleaned: list[str] = []
    for keyword in keywords:
        normalized = str(keyword).strip().replace('"', "").strip()
        if normalized:
            cleaned.append(normalized)

    if len(cleaned) > 1:
        keyword_clause = "(" + " OR ".join(f'"{kw}"' for kw in cleaned) + ")"
    elif len(cleaned) == 1:
        keyword_clause = f'"{cleaned[0]}"'
    else:
        keyword_clause = ""

    country_clause = f"sourcecountry:{source_country}"
    if keyword_clause:
        return f"{keyword_clause} {country_clause}"
    return country_clause


def build_gdelt_params(
    config: AppConfig, country: CountryConfig
) -> dict[str, str | int]:
    """Build query parameters for one GDELT DOC 2.0 ArtList request."""
    gdelt_cfg = config.sources.gdelt
    max_records = min(max(1, gdelt_cfg.max_records_per_query), MAX_GDELT_RECORDS)
    return {
        "query": build_gdelt_query(
            config.search.keywords,
            country.gdelt_source_country,
        ),
        "mode": "ArtList",
        "format": "json",
        "timespan": f"{config.monitor.lookback_days}d",
        "maxrecords": max_records,
        "sort": "DateDesc",
    }


def _extract_articles_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        raw_items = payload.get("articles", [])
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raw_items = []
    if not isinstance(raw_items, list):
        return []
    return [item for item in raw_items if isinstance(item, dict)]


def fetch_gdelt(
    config: AppConfig,
    cutoff_utc: datetime,
    *,
    http_client: httpx.Client,
    sleep_fn: Callable[[float], None] = time.sleep,
    stats: IngestionStats | None = None,
    monotonic_fn: Callable[[], float] | None = None,
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> list[RawArticle]:
    """Fetch GDELT DOC 2.0 articles per configured country with pacing and retries."""
    gdelt_cfg = config.sources.gdelt
    if not gdelt_cfg.enabled:
        return []

    clock = time.monotonic if monotonic_fn is None else monotonic_fn
    cutoff = normalize_utc(cutoff_utc)
    delay_seconds = gdelt_cfg.request_delay_seconds
    attempts = max(0, int(max_retries))
    retry_base = max(delay_seconds, base_delay) if delay_seconds > 0 else base_delay
    articles: list[RawArticle] = []

    last_request_at: float | None = None
    retry_wait: float | None = None

    for country in config.countries:
        params = build_gdelt_params(config, country)
        payload: Any = None
        failed = False

        for attempt in range(attempts + 1):
            now = clock()
            wait = retry_wait if retry_wait is not None else 0.0
            if last_request_at is not None and delay_seconds > 0:
                pace_remaining = delay_seconds - (now - last_request_at)
                if pace_remaining > wait:
                    wait = pace_remaining
            if wait > 0:
                sleep_fn(wait)
            last_request_at = clock()
            retry_wait = None

            try:
                response = http_client.get(
                    GDELT_DOC_ENDPOINT,
                    params=params,
                    headers={"User-Agent": DEFAULT_USER_AGENT},
                )
            except httpx.RequestError as exc:
                if attempt < attempts:
                    wait = retry_base * (2**attempt)
                    logger.warning(
                        "GDELT request error for %s (%s); retrying in %.1fs",
                        country.code,
                        exc,
                        wait,
                    )
                    retry_wait = wait
                    continue
                logger.error(
                    "GDELT request failed for %s after retries: %s",
                    country.code,
                    exc,
                )
                failed = True
                break

            status = response.status_code
            if status == 429 or 500 <= status < 600:
                if attempt < attempts:
                    wait = retry_base * (2**attempt)
                    logger.warning(
                        "GDELT HTTP %d for %s; retrying in %.1fs",
                        status,
                        country.code,
                        wait,
                    )
                    retry_wait = wait
                    continue
                logger.error(
                    "GDELT HTTP %d for %s after retries; skipping",
                    status,
                    country.code,
                )
                failed = True
                break

            if status >= 400:
                logger.error(
                    "GDELT HTTP %d for %s; skipping query",
                    status,
                    country.code,
                )
                failed = True
                break

            try:
                parsed = response.json()
            except ValueError:
                parsed = None

            if parsed is None or not isinstance(parsed, (dict, list)):
                text_preview = response.text.strip()[:200]
                if attempt < attempts:
                    wait = retry_base * (2**attempt)
                    logger.warning(
                        "GDELT returned non-JSON response for %s (%r); retrying in %.1fs",
                        country.code,
                        text_preview,
                        wait,
                    )
                    retry_wait = wait
                    continue
                logger.error(
                    "GDELT returned non-JSON response for %s after retries; skipping (%r)",
                    country.code,
                    text_preview,
                )
                failed = True
                break

            if isinstance(parsed, dict) and parsed.get("error"):
                if attempt < attempts:
                    wait = retry_base * (2**attempt)
                    logger.warning(
                        "GDELT error payload for %s (%s); retrying in %.1fs",
                        country.code,
                        parsed.get("error"),
                        wait,
                    )
                    retry_wait = wait
                    continue
                logger.error(
                    "GDELT error payload for %s after retries: %s",
                    country.code,
                    parsed.get("error"),
                )
                failed = True
                break

            payload = parsed
            break

        if failed:
            _increment_failure(stats)
            continue

        for item in _extract_articles_payload(payload):
            url = str(item.get("url") or item.get("url_mobile") or "").strip()
            if not url:
                continue

            published_at = parse_utc_datetime(item.get("seendate"))
            if published_at is None:
                logger.warning(
                    "Discarding GDELT item with missing/unparseable seendate: %s",
                    url,
                )
                _increment_date_discard(stats)
                continue
            if published_at < cutoff:
                _increment_date_discard(stats)
                continue

            title = strip_html_tags(str(item.get("title") or "")) or url
            domain = str(item.get("domain") or "").strip()
            source_name = domain or "GDELT"
            articles.append(
                RawArticle(
                    article_id=compute_article_id(url),
                    title=title,
                    url=url,
                    source_name=source_name,
                    adapter="gdelt",
                    published_at=published_at,
                    country_hint=country.code,
                    snippet="",
                )
            )

    return articles


__all__ = [
    "GDELT_DOC_ENDPOINT",
    "build_gdelt_params",
    "build_gdelt_query",
    "fetch_gdelt",
]
