"""Stage 1 deterministic news ingestion adapters and unified collector."""

from __future__ import annotations

import calendar
import html
import logging
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from news_monitor.config import AppConfig, RuntimeSecrets
from news_monitor.models import RawArticle

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "MarketNewsMonitor/0.1 (deterministic weekly market news brief; "
    "+https://github.com/market-news-monitor)"
)

RETRYABLE_STATUSES: tuple[int, ...] = (429, 500, 502, 503, 504)


@dataclass
class IngestionStats:
    """Counters describing the outcome of a Stage 1 ingestion run."""

    articles_by_adapter: dict[str, int] = field(default_factory=dict)
    discarded_by_date: int = 0
    discarded_by_exclude_keyword: int = 0
    failed_sources: int = 0

    @property
    def total_articles(self) -> int:
        """Total accepted article count across all adapters."""
        return sum(self.articles_by_adapter.values())

    # Convenience aliases for alternate naming used by callers.
    @property
    def per_adapter_counts(self) -> dict[str, int]:
        return self.articles_by_adapter

    @property
    def adapter_counts(self) -> dict[str, int]:
        return self.articles_by_adapter

    @property
    def counts_by_adapter(self) -> dict[str, int]:
        return self.articles_by_adapter

    @property
    def discarded_by_exclude_keywords(self) -> int:
        return self.discarded_by_exclude_keyword

    @property
    def failed_source_count(self) -> int:
        return self.failed_sources


def normalize_utc(value: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC, assuming UTC when naive."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def parse_utc_datetime(value: Any) -> datetime | None:
    """Best-effort conversion of common feed/API/struct_time values to UTC datetime."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return normalize_utc(value)

    # feedparser parsed_* / time.struct_time / 9-item tuple.
    if isinstance(value, (time.struct_time, tuple, list)):
        try:
            if len(value) >= 9:
                timestamp = calendar.timegm(tuple(value[:9]))
                return datetime.fromtimestamp(timestamp, tz=UTC)
            if len(value) >= 6:
                return datetime(
                    int(value[0]),
                    int(value[1]),
                    int(value[2]),
                    int(value[3]),
                    int(value[4]),
                    int(value[5]),
                    tzinfo=UTC,
                )
        except (TypeError, ValueError, OverflowError, OSError):
            return None
        return None

    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=UTC)
        except (ValueError, OverflowError, OSError):
            return None

    text = str(value).strip()
    if not text:
        return None

    # ISO-8601 forms (with trailing Z or explicit offset).
    iso_candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        return normalize_utc(datetime.fromisoformat(iso_candidate))
    except ValueError:
        pass

    # GDELT seendate compact form.
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y%m%dT%H%M%S", "%Y%m%d%H%M%S"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue

    # RFC 2822 / HTTP date forms.
    try:
        parsed = parsedate_to_datetime(text)
        if parsed is not None:
            return normalize_utc(parsed)
    except (TypeError, ValueError, IndexError, OverflowError):
        pass

    # A few common textual variants.
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y/%m/%d %H:%M:%S",
        "%d %b %Y %H:%M:%S",
    ):
        try:
            return normalize_utc(datetime.strptime(text, fmt))
        except ValueError:
            continue

    return None


def strip_html_tags(text: str | None) -> str:
    """Strip HTML tags, unescape entities, and collapse whitespace."""
    if not text:
        return ""
    cleaned = str(text)
    cleaned = re.sub(
        r"(?is)<(script|style)\b[^>]*>.*?</\1\s*>",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return cleaned.strip()


# Alias for callers that prefer a shorter name.
clean_html = strip_html_tags


def fetch_with_retries(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    max_retries: int = 3,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    retry_on_statuses: Iterable[int] = RETRYABLE_STATUSES,
) -> httpx.Response:
    """GET ``url`` with retries and exponential backoff on transient failures.

    Retries up to ``max_retries`` times after the initial request. Network and
    timeout errors are re-raised once retries are exhausted; retryable HTTP
    statuses return the final response so callers can call ``raise_for_status``.
    """
    retryable = set(retry_on_statuses)
    request_headers: dict[str, str] = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        request_headers.update(headers)

    attempts = max(0, int(max_retries))
    last_response: httpx.Response | None = None

    for attempt in range(attempts + 1):
        try:
            response = client.get(url, params=params, headers=request_headers)
        except httpx.RequestError:
            if attempt >= attempts:
                raise
            sleep_fn(base_delay * (2**attempt))
            continue

        last_response = response
        if response.status_code in retryable:
            if attempt >= attempts:
                return response
            sleep_fn(base_delay * (2**attempt))
            continue
        return response

    # Defensive fallback; the loop always returns or raises.
    if last_response is not None:  # pragma: no cover
        return last_response
    raise RuntimeError(f"Request to {url} failed without a response")  # pragma: no cover


def _increment_date_discard(stats: IngestionStats | None) -> None:
    if stats is not None:
        stats.discarded_by_date += 1


def _increment_failure(stats: IngestionStats | None) -> None:
    if stats is not None:
        stats.failed_sources += 1


def collect_articles(
    config: AppConfig,
    *,
    secrets: RuntimeSecrets | None = None,
    now_utc: datetime | None = None,
    http_client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[RawArticle], IngestionStats]:
    """Run all enabled Stage 1 adapters and apply defense-in-depth filtering."""
    reference_now = normalize_utc(now_utc) if now_utc is not None else datetime.now(UTC)
    cutoff_utc = reference_now - timedelta(days=config.monitor.lookback_days)
    future_limit_utc = reference_now + timedelta(days=1)

    stats = IngestionStats()
    candidates: list[RawArticle] = []

    owns_client = http_client is None
    client = http_client or httpx.Client(
        timeout=15.0,
        follow_redirects=True,
        headers={"User-Agent": DEFAULT_USER_AGENT},
    )

    # Import lazily to avoid circular imports with helper definitions above.
    from news_monitor.ingest.gdelt import fetch_gdelt
    from news_monitor.ingest.gnews import fetch_gnews
    from news_monitor.ingest.rss import fetch_google_news_rss, fetch_rss_feeds

    def _run_adapter(name: str, fn: Callable[[], list[RawArticle]]) -> None:
        try:
            items = fn()
        except Exception:  # noqa: BLE001 - isolate any adapter failure per spec §6
            logger.error("Stage 1 adapter %s failed unexpectedly; skipping", name, exc_info=True)
            _increment_failure(stats)
            return
        candidates.extend(items)

    try:
        _run_adapter(
            "rss",
            lambda: fetch_rss_feeds(
                config,
                cutoff_utc,
                http_client=client,
                sleep_fn=sleep_fn,
                stats=stats,
            ),
        )
        _run_adapter(
            "google_news_rss",
            lambda: fetch_google_news_rss(
                config,
                cutoff_utc,
                http_client=client,
                sleep_fn=sleep_fn,
                stats=stats,
            ),
        )
        _run_adapter(
            "gdelt",
            lambda: fetch_gdelt(
                config,
                cutoff_utc,
                http_client=client,
                sleep_fn=sleep_fn,
                stats=stats,
            ),
        )
        _run_adapter(
            "gnews",
            lambda: fetch_gnews(
                config,
                cutoff_utc,
                secrets=secrets,
                http_client=client,
                sleep_fn=sleep_fn,
                stats=stats,
            ),
        )
    finally:
        if owns_client:
            client.close()

    exclude_terms = [
        term.strip().lower() for term in config.search.exclude_keywords if term and term.strip()
    ]

    accepted: list[RawArticle] = []
    for article in candidates:
        published_at = article.published_at
        if published_at is None:
            logger.warning("Discarding article with missing published_at: %s", article.url)
            _increment_date_discard(stats)
            continue
        normalized_published = normalize_utc(published_at)
        if normalized_published < cutoff_utc:
            _increment_date_discard(stats)
            continue
        if normalized_published > future_limit_utc:
            logger.warning(
                "Discarding article with implausibly future published_at (%s): %s",
                normalized_published.isoformat(),
                article.url,
            )
            _increment_date_discard(stats)
            continue

        searchable = f"{article.title} {article.snippet}".lower()
        if exclude_terms and any(term in searchable for term in exclude_terms):
            stats.discarded_by_exclude_keyword += 1
            continue

        accepted.append(article)
        stats.articles_by_adapter[article.adapter] = (
            stats.articles_by_adapter.get(article.adapter, 0) + 1
        )

    logger.info(
        "Stage 1 ingestion complete: %d articles kept across %s; "
        "discarded_by_date=%d, discarded_by_exclude=%d, failed_sources=%d",
        len(accepted),
        stats.articles_by_adapter,
        stats.discarded_by_date,
        stats.discarded_by_exclude_keyword,
        stats.failed_sources,
    )
    return accepted, stats


__all__ = [
    "DEFAULT_USER_AGENT",
    "IngestionStats",
    "RETRYABLE_STATUSES",
    "clean_html",
    "collect_articles",
    "fetch_with_retries",
    "normalize_utc",
    "parse_utc_datetime",
    "strip_html_tags",
]
