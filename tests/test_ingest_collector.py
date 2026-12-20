from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from news_monitor.config import AppConfig, RuntimeSecrets
from news_monitor.ingest import IngestionStats, collect_articles, parse_utc_datetime
from news_monitor.models import RawArticle

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
CUTOFF = NOW - timedelta(days=7)


def _make_config(
    *,
    rss_feeds: list[dict[str, str]] | None = None,
    google_enabled: bool = False,
    gdelt_enabled: bool = False,
    gnews_enabled: bool = False,
    gdelt_delay: float = 0.0,
    exclude_keywords: list[str] | None = None,
) -> AppConfig:
    return AppConfig.model_validate(
        {
            "monitor": {
                "report_title": "Weekly Market News Brief",
                "product_category": "Home Batteries",
                "lookback_days": 7,
                "output_language": "English",
                "group_by": "country",
                "max_articles_to_extract": 150,
            },
            "countries": [
                {
                    "code": "GB",
                    "name": "United Kingdom",
                    "language": "en",
                    "gdelt_source_country": "UK",
                }
            ],
            "search": {
                "keywords": ["home battery"],
                "exclude_keywords": exclude_keywords
                if exclude_keywords is not None
                else ["stock tip", "sponsored"],
            },
            "relevance_criteria": {
                "include_themes": ["Regulation & Subsidies"],
                "exclude_rules": [],
            },
            "sources": {
                "google_news_rss": {"enabled": google_enabled},
                "rss_feeds": rss_feeds or [],
                "gdelt": {
                    "enabled": gdelt_enabled,
                    "max_records_per_query": 75,
                    "request_delay_seconds": gdelt_delay,
                },
                "gnews": {"enabled": gnews_enabled},
            },
            "llm": {},
            "pdf": {},
        }
    )


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


RSS_XML = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>Trade Feed</title>
  <item>
    <title>Home battery subsidy expands</title>
    <link>https://feeds.example.com/rss-fresh</link>
    <pubDate>Fri, 18 Dec 2026 10:00:00 GMT</pubDate>
    <description>Fresh RSS summary</description>
  </item>
</channel></rss>"""

GOOGLE_XML = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>Google News</title>
  <item>
    <title>Sponsored battery offer - Publisher</title>
    <link>https://news.google.com/rss/articles/google-sponsored</link>
    <pubDate>Fri, 18 Dec 2026 11:00:00 GMT</pubDate>
    <source url="https://publisher.example">Publisher</source>
  </item>
  <item>
    <title>Old Google story - Publisher</title>
    <link>https://news.google.com/rss/articles/google-stale</link>
    <pubDate>Tue, 01 Dec 2026 11:00:00 GMT</pubDate>
    <source url="https://publisher.example">Publisher</source>
  </item>
  <item>
    <title>Missing date story - Publisher</title>
    <link>https://news.google.com/rss/articles/google-missing</link>
    <source url="https://publisher.example">Publisher</source>
  </item>
</channel></rss>"""


def test_collect_articles_runs_all_adapters_isolates_failures_and_filters() -> None:
    requests_by_host: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        requests_by_host[host] = requests_by_host.get(host, 0) + 1
        if host == "feeds.example.com":
            if request.url.path == "/good.xml":
                return httpx.Response(200, text=RSS_XML)
            if request.url.path == "/bad.xml":
                return httpx.Response(503, text="feed down")
        if host == "news.google.com":
            return httpx.Response(200, text=GOOGLE_XML)
        if host == "api.gdeltproject.org":
            return httpx.Response(
                200,
                json={
                    "articles": [
                        {
                            "url": "https://news.example.com/gdelt-fresh",
                            "title": "Residential energy storage market grows",
                            "seendate": "20261218T143000Z",
                            "domain": "news.example.com",
                        },
                        {
                            "url": "https://news.example.com/gdelt-stale",
                            "title": "Old GDELT story",
                            "seendate": "20261201T120000Z",
                            "domain": "news.example.com",
                        },
                    ]
                },
            )
        if host == "gnews.io":
            return httpx.Response(
                200,
                json={
                    "articles": [
                        {
                            "title": "Home battery launch",
                            "url": "https://news.example.com/gnews-fresh",
                            "publishedAt": "2026-12-19T09:00:00Z",
                            "description": "Launch details",
                            "source": {"name": "Example GNews"},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    config = _make_config(
        rss_feeds=[
            {
                "name": "Good Feed",
                "url": "https://feeds.example.com/good.xml",
                "country": "GLOBAL",
            },
            {
                "name": "Bad Feed",
                "url": "https://feeds.example.com/bad.xml",
                "country": "GLOBAL",
            },
        ],
        google_enabled=True,
        gdelt_enabled=True,
        gnews_enabled=True,
    )
    secrets = RuntimeSecrets(gnews_api_key="test-key")

    with _client(handler) as client:
        articles, stats = collect_articles(
            config,
            secrets=secrets,
            now_utc=NOW,
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert {article.url for article in articles} == {
        "https://feeds.example.com/rss-fresh",
        "https://news.example.com/gdelt-fresh",
        "https://news.example.com/gnews-fresh",
    }
    assert {article.adapter for article in articles} == {"rss", "gdelt", "gnews"}
    assert all(article.published_at >= CUTOFF for article in articles)

    assert isinstance(stats, IngestionStats)
    assert stats.articles_by_adapter == {"rss": 1, "gdelt": 1, "gnews": 1}
    assert stats.total_articles == 3
    # Google stale + Google missing-date + GDELT stale.
    assert stats.discarded_by_date == 3
    # Google fresh article contains "sponsored".
    assert stats.discarded_by_exclude_keyword == 1
    # Bad RSS feed exhausts retries.
    assert stats.failed_sources == 1

    # Good RSS feed (1 request) + bad RSS feed (initial + 3 retries).
    assert requests_by_host["feeds.example.com"] == 5
    assert requests_by_host["news.google.com"] == 1
    assert requests_by_host["api.gdeltproject.org"] == 1
    assert requests_by_host["gnews.io"] == 1


def test_collect_articles_isolates_unexpected_adapter_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: Any,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=RSS_XML)

    def _boom(*args: Any, **kwargs: Any) -> list[RawArticle]:
        raise RuntimeError("unexpected adapter crash")

    monkeypatch.setattr("news_monitor.ingest.gdelt.fetch_gdelt", _boom)

    config = _make_config(
        rss_feeds=[
            {
                "name": "Good Feed",
                "url": "https://feeds.example.com/good.xml",
                "country": "GLOBAL",
            }
        ],
        gdelt_enabled=True,
    )

    with caplog.at_level(logging.ERROR, logger="news_monitor"):
        with _client(handler) as client:
            articles, stats = collect_articles(
                config,
                now_utc=NOW,
                http_client=client,
                sleep_fn=lambda _: None,
            )

    assert [article.url for article in articles] == ["https://feeds.example.com/rss-fresh"]
    assert stats.failed_sources == 1
    assert any(
        "Stage 1 adapter gdelt failed unexpectedly" in record.message
        for record in caplog.records
    )


def test_collect_articles_defense_in_depth_date_and_exclude_filtering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good = RawArticle(
        article_id="a1b2c3d4e5f6",
        title="Home battery policy update",
        url="https://example.com/good",
        source_name="Example",
        adapter="rss",
        published_at=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
        country_hint="GLOBAL",
        snippet="Details",
    )
    stale = good.model_copy(
        update={
            "article_id": "b1b2c3d4e5f6",
            "url": "https://example.com/stale",
            "published_at": CUTOFF - timedelta(seconds=1),
        }
    )
    missing_date = good.model_copy(
        update={
            "article_id": "c1b2c3d4e5f6",
            "url": "https://example.com/missing-date",
            "published_at": None,
        }
    )
    future = good.model_copy(
        update={
            "article_id": "e1b2c3d4e5f6",
            "url": "https://example.com/future",
            "published_at": datetime(2099, 1, 1, tzinfo=UTC),
        }
    )
    excluded = good.model_copy(
        update={
            "article_id": "d1b2c3d4e5f6",
            "url": "https://example.com/excluded",
            "title": "SPONSORED home battery deal",
        }
    )
    excluded_snippet = good.model_copy(
        update={
            "article_id": "f1b2c3d4e5f6",
            "url": "https://example.com/excluded-snippet",
            "title": "Home battery deal",
            "snippet": "Includes a STOCK TIP section",
        }
    )

    def _fake_fetch(*args: Any, **kwargs: Any) -> list[RawArticle]:
        return [good, stale, missing_date, future, excluded, excluded_snippet]

    monkeypatch.setattr("news_monitor.ingest.rss.fetch_rss_feeds", _fake_fetch)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("No HTTP requests should be made in this test")

    config = _make_config()

    with _client(handler) as client:
        articles, stats = collect_articles(
            config,
            now_utc=NOW,
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert [article.url for article in articles] == ["https://example.com/good"]
    assert stats.articles_by_adapter == {"rss": 1}
    assert stats.discarded_by_date == 3
    assert stats.discarded_by_exclude_keyword == 2
    assert stats.failed_sources == 0


def test_parse_utc_datetime_rejects_booleans() -> None:
    assert parse_utc_datetime(False) is None
    assert parse_utc_datetime(True) is None
