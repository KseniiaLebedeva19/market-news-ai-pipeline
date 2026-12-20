from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from news_monitor.config import AppConfig
from news_monitor.ingest import IngestionStats
from news_monitor.ingest.rss import (
    GOOGLE_NEWS_RSS_ENDPOINT,
    fetch_google_news_rss,
    fetch_rss_feeds,
)
from news_monitor.models import compute_article_id

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
CUTOFF = NOW - timedelta(days=7)


def _make_config(
    *,
    countries: list[dict[str, str]] | None = None,
    keywords: list[str] | None = None,
    rss_feeds: list[dict[str, str]] | None = None,
    google_enabled: bool = False,
    lookback_days: int = 7,
) -> AppConfig:
    return AppConfig.model_validate(
        {
            "monitor": {
                "report_title": "Weekly Market News Brief",
                "product_category": "Home Batteries",
                "lookback_days": lookback_days,
                "output_language": "English",
                "group_by": "country",
                "max_articles_to_extract": 150,
            },
            "countries": countries
            or [
                {
                    "code": "GB",
                    "name": "United Kingdom",
                    "language": "en",
                    "gdelt_source_country": "UK",
                }
            ],
            "search": {
                "keywords": keywords or ["home battery"],
                "exclude_keywords": [],
            },
            "relevance_criteria": {
                "include_themes": ["Regulation & Subsidies"],
                "exclude_rules": [],
            },
            "sources": {
                "google_news_rss": {"enabled": google_enabled},
                "rss_feeds": rss_feeds or [],
                "gdelt": {
                    "enabled": False,
                    "max_records_per_query": 75,
                    "request_delay_seconds": 5.0,
                },
                "gnews": {"enabled": False},
            },
            "llm": {},
            "pdf": {},
        }
    )


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Trade Feed</title>
    <link>https://feeds.example.com/trade</link>
    <item>
      <title>Battery subsidy &amp; rebates expand</title>
      <link>https://feeds.example.com/story-one</link>
      <pubDate>Fri, 18 Dec 2026 10:00:00 GMT</pubDate>
      <description>&lt;p&gt;New &amp;amp; expanded
      &lt;b&gt;support&lt;/b&gt;.&lt;/p&gt;</description>
    </item>
  </channel>
</rss>
"""

ATOM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Trade Atom</title>
  <id>https://feeds.example.com/atom</id>
  <updated>2026-12-19T08:30:00Z</updated>
  <entry>
    <title>Atom battery factory news</title>
    <link rel="alternate" href="https://feeds.example.com/atom-story"/>
    <id>https://feeds.example.com/atom-story</id>
    <updated>2026-12-19T08:30:00Z</updated>
    <summary type="html">&lt;p&gt;Atom &amp;amp; summary&lt;/p&gt;</summary>
  </entry>
</feed>
"""

GOOGLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Google News</title>
    <item>
      <title>Battery subsidy approved - Example Publisher</title>
      <link>https://news.google.com/rss/articles/gb-fresh</link>
      <pubDate>Fri, 18 Dec 2026 09:00:00 GMT</pubDate>
      <description><![CDATA[<p>Subsidy &amp; details</p>]]></description>
      <source url="https://example.com">Example Publisher</source>
    </item>
    <item>
      <title>Old battery news - Example Publisher</title>
      <link>https://news.google.com/rss/articles/gb-stale</link>
      <pubDate>Tue, 01 Dec 2026 09:00:00 GMT</pubDate>
      <source url="https://example.com">Example Publisher</source>
    </item>
  </channel>
</rss>
"""

GOOGLE_DE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Google News DE</title>
    <item>
      <title>Storage funding grows - Handelsblatt</title>
      <link>https://news.google.com/rss/articles/de-fresh</link>
      <pubDate>Sat, 19 Dec 2026 11:00:00 GMT</pubDate>
      <source url="https://handelsblatt.example">Handelsblatt</source>
    </item>
  </channel>
</rss>
"""


def test_rss_and_atom_feeds_parse_into_raw_articles() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("trade.xml"):
            return httpx.Response(
                200, text=RSS_XML, headers={"content-type": "application/rss+xml"}
            )
        if request.url.path.endswith("atom.xml"):
            return httpx.Response(
                200, text=ATOM_XML, headers={"content-type": "application/atom+xml"}
            )
        return httpx.Response(404)

    config = _make_config(
        rss_feeds=[
            {
                "name": "Trade RSS",
                "url": "https://feeds.example.com/trade.xml",
                "country": "GLOBAL",
            },
            {
                "name": "Trade Atom",
                "url": "https://feeds.example.com/atom.xml",
                "country": "GB",
            },
        ]
    )

    with _client(handler) as client:
        articles = fetch_rss_feeds(config, CUTOFF, http_client=client, sleep_fn=lambda _: None)

    assert len(articles) == 2
    assert len(requests) == 2
    assert "MarketNewsMonitor" in requests[0].headers["User-Agent"]

    first = next(a for a in articles if a.adapter == "rss" and a.source_name == "Trade RSS")
    assert first.title == "Battery subsidy & rebates expand"
    assert first.url == "https://feeds.example.com/story-one"
    assert first.article_id == compute_article_id(first.url)
    assert first.country_hint == "GLOBAL"
    assert first.published_at == datetime(2026, 12, 18, 10, 0, tzinfo=UTC)
    assert first.snippet == "New & expanded support."

    second = next(a for a in articles if a.source_name == "Trade Atom")
    assert second.title == "Atom battery factory news"
    assert second.url == "https://feeds.example.com/atom-story"
    assert second.country_hint == "GB"
    assert second.published_at == datetime(2026, 12, 19, 8, 30, tzinfo=UTC)
    assert second.snippet == "Atom & summary"


def test_rss_discards_articles_older_than_lookback() -> None:
    xml = """<?xml version="1.0"?>
    <rss version="2.0"><channel><title>Feed</title>
      <item>
        <title>Fresh story</title>
        <link>https://feeds.example.com/fresh</link>
        <pubDate>Fri, 18 Dec 2026 10:00:00 GMT</pubDate>
      </item>
      <item>
        <title>Stale story</title>
        <link>https://feeds.example.com/stale</link>
        <pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate>
      </item>
    </channel></rss>"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=xml)

    config = _make_config(
        lookback_days=7,
        rss_feeds=[
            {"name": "Feed", "url": "https://feeds.example.com/feed.xml", "country": "GLOBAL"}
        ],
    )
    stats = IngestionStats()
    with _client(handler) as client:
        articles = fetch_rss_feeds(
            config,
            CUTOFF,
            http_client=client,
            sleep_fn=lambda _: None,
            stats=stats,
        )

    assert [article.title for article in articles] == ["Fresh story"]
    assert stats.discarded_by_date == 1


def test_rss_retries_http_500_and_skips_failed_feed() -> None:
    bad_calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal bad_calls
        if request.url.host == "bad.example.com":
            bad_calls += 1
            return httpx.Response(500, text="server error")
        return httpx.Response(200, text=RSS_XML)

    config = _make_config(
        rss_feeds=[
            {
                "name": "Bad Feed",
                "url": "https://bad.example.com/feed.xml",
                "country": "GLOBAL",
            },
            {
                "name": "Good Feed",
                "url": "https://good.example.com/feed.xml",
                "country": "GLOBAL",
            },
        ]
    )
    stats = IngestionStats()
    with _client(handler) as client:
        articles = fetch_rss_feeds(
            config,
            CUTOFF,
            http_client=client,
            sleep_fn=sleeps.append,
            stats=stats,
        )

    assert bad_calls == 4  # initial attempt + 3 retries
    assert sleeps == [1.0, 2.0, 4.0]
    assert stats.failed_sources == 1
    assert len(articles) == 1
    assert articles[0].source_name == "Good Feed"


def test_rss_retries_timeout_and_skips_failed_feed(
    caplog: Any,
) -> None:
    timeout_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal timeout_calls
        if request.url.host == "slow.example.com":
            timeout_calls += 1
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(200, text=RSS_XML)

    config = _make_config(
        rss_feeds=[
            {
                "name": "Slow Feed",
                "url": "https://slow.example.com/feed.xml",
                "country": "GLOBAL",
            },
            {
                "name": "Good Feed",
                "url": "https://good.example.com/feed.xml",
                "country": "GLOBAL",
            },
        ]
    )
    stats = IngestionStats()
    with caplog.at_level(logging.ERROR, logger="news_monitor"):
        with _client(handler) as client:
            articles = fetch_rss_feeds(
                config,
                CUTOFF,
                http_client=client,
                sleep_fn=lambda _: None,
                stats=stats,
            )

    assert timeout_calls == 4
    assert stats.failed_sources == 1
    assert len(articles) == 1
    assert any("Failed to fetch RSS feed Slow Feed" in rec.message for rec in caplog.records)


def test_google_news_rss_builds_urls_parses_publisher_and_discards_stale() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url.host == "news.google.com"
        assert request.url.path == "/rss/search"
        gl = request.url.params.get("gl")
        if gl == "GB":
            return httpx.Response(200, text=GOOGLE_XML)
        return httpx.Response(200, text=GOOGLE_DE_XML)

    config = _make_config(
        countries=[
            {
                "code": "GB",
                "name": "United Kingdom",
                "language": "en",
                "gdelt_source_country": "UK",
            },
            {
                "code": "DE",
                "name": "Germany",
                "language": "de",
                "gdelt_source_country": "GM",
            },
        ],
        keywords=["home battery"],
        google_enabled=True,
        lookback_days=7,
    )
    stats = IngestionStats()

    with _client(handler) as client:
        articles = fetch_google_news_rss(
            config,
            CUTOFF,
            http_client=client,
            sleep_fn=lambda _: None,
            stats=stats,
        )

    assert len(requests) == 2
    params_by_gl = {req.url.params["gl"]: dict(req.url.params) for req in requests}
    assert params_by_gl["GB"]["q"] == '"home battery" when:7d'
    assert params_by_gl["GB"]["hl"] == "en"
    assert params_by_gl["GB"]["ceid"] == "GB:en"
    assert params_by_gl["DE"]["q"] == '"home battery" when:7d'
    assert params_by_gl["DE"]["hl"] == "de"
    assert params_by_gl["DE"]["ceid"] == "DE:de"
    assert requests[0].url.path == "/rss/search"
    assert str(requests[0].url).startswith(GOOGLE_NEWS_RSS_ENDPOINT)

    assert stats.discarded_by_date == 1
    assert len(articles) == 2
    gb = next(article for article in articles if article.country_hint == "GB")
    assert gb.source_name == "Example Publisher"
    assert gb.title == "Battery subsidy approved"
    assert gb.adapter == "google_news_rss"
    assert gb.url == "https://news.google.com/rss/articles/gb-fresh"
    assert gb.article_id == compute_article_id(gb.url)
    assert gb.snippet == "Subsidy & details"
    assert gb.published_at == datetime(2026, 12, 18, 9, 0, tzinfo=UTC)

    de = next(article for article in articles if article.country_hint == "DE")
    assert de.source_name == "Handelsblatt"
    assert de.title == "Storage funding grows"


def test_fetch_rss_feeds_accepts_naive_cutoff_utc() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=RSS_XML)

    config = _make_config(
        rss_feeds=[
            {
                "name": "Trade RSS",
                "url": "https://feeds.example.com/trade.xml",
                "country": "GLOBAL",
            }
        ]
    )
    naive_cutoff = datetime(2026, 12, 13, 12, 0)
    with _client(handler) as client:
        articles = fetch_rss_feeds(
            config,
            naive_cutoff,
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert len(articles) == 1
    assert articles[0].url == "https://feeds.example.com/story-one"


def test_fetch_google_news_rss_accepts_naive_cutoff_utc() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=GOOGLE_XML)

    config = _make_config(google_enabled=True)
    stats = IngestionStats()
    naive_cutoff = datetime(2026, 12, 13, 12, 0)
    with _client(handler) as client:
        articles = fetch_google_news_rss(
            config,
            naive_cutoff,
            http_client=client,
            sleep_fn=lambda _: None,
            stats=stats,
        )

    assert len(articles) == 1
    assert articles[0].url == "https://news.google.com/rss/articles/gb-fresh"
    assert stats.discarded_by_date == 1


def test_google_news_rss_retries_and_skips_failed_query(caplog: Any) -> None:
    calls_by_gl: dict[str, int] = {}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        gl = request.url.params["gl"]
        calls_by_gl[gl] = calls_by_gl.get(gl, 0) + 1
        if gl == "GB":
            return httpx.Response(503, text="google news down")
        return httpx.Response(200, text=GOOGLE_DE_XML)

    config = _make_config(
        countries=[
            {
                "code": "GB",
                "name": "United Kingdom",
                "language": "en",
                "gdelt_source_country": "UK",
            },
            {
                "code": "DE",
                "name": "Germany",
                "language": "de",
                "gdelt_source_country": "GM",
            },
        ],
        keywords=["home battery"],
        google_enabled=True,
    )
    stats = IngestionStats()
    with caplog.at_level(logging.ERROR, logger="news_monitor"):
        with _client(handler) as client:
            articles = fetch_google_news_rss(
                config,
                CUTOFF,
                http_client=client,
                sleep_fn=sleeps.append,
                stats=stats,
            )

    assert calls_by_gl == {"GB": 4, "DE": 1}
    assert sleeps == [1.0, 2.0, 4.0]
    assert stats.failed_sources == 1
    assert [article.url for article in articles] == [
        "https://news.google.com/rss/articles/de-fresh"
    ]
    assert any(
        "Failed to fetch Google News RSS query GB/home battery" in rec.message
        for rec in caplog.records
    )


def test_google_news_rss_defaults_publisher_when_source_absent() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Google News</title>
      <item>
        <title>Battery policy update</title>
        <link>https://news.google.com/rss/articles/no-source</link>
        <pubDate>Fri, 18 Dec 2026 09:00:00 GMT</pubDate>
      </item>
    </channel></rss>"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=xml)

    config = _make_config(google_enabled=True)
    with _client(handler) as client:
        articles = fetch_google_news_rss(
            config,
            CUTOFF,
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert len(articles) == 1
    assert articles[0].source_name == "Google News"
    assert articles[0].title == "Battery policy update"
