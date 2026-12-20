from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from news_monitor.config import AppConfig
from news_monitor.ingest import IngestionStats
from news_monitor.ingest.gdelt import GDELT_DOC_ENDPOINT, build_gdelt_query, fetch_gdelt
from news_monitor.models import compute_article_id

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
CUTOFF = NOW - timedelta(days=7)


def _make_config(
    *,
    countries: list[dict[str, str]] | None = None,
    keywords: list[str] | None = None,
    gdelt_enabled: bool = True,
    max_records: int = 75,
    request_delay: float = 5.0,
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
                "keywords": keywords
                or [
                    "home battery",
                    "residential energy storage",
                    "solar storage subsidy",
                ],
                "exclude_keywords": [],
            },
            "relevance_criteria": {
                "include_themes": ["Regulation & Subsidies"],
                "exclude_rules": [],
            },
            "sources": {
                "google_news_rss": {"enabled": False},
                "rss_feeds": [],
                "gdelt": {
                    "enabled": gdelt_enabled,
                    "max_records_per_query": max_records,
                    "request_delay_seconds": request_delay,
                },
                "gnews": {"enabled": False},
            },
            "llm": {},
            "pdf": {},
        }
    )


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_gdelt_sends_expected_params_and_parses_cutoff() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url.host == "api.gdeltproject.org"
        assert request.url.path == "/api/v2/doc/doc"
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "url": "https://news.example.com/gdelt-fresh",
                        "title": "<b>Battery</b> &amp; storage news",
                        "seendate": "20261218T143000Z",
                        "domain": "news.example.com",
                    },
                    {
                        "url": "https://news.example.com/gdelt-stale",
                        "title": "Old battery story",
                        "seendate": "20261201T120000Z",
                        "domain": "news.example.com",
                    },
                ]
            },
        )

    config = _make_config(max_records=75, request_delay=5.0)
    stats = IngestionStats()
    sleeps: list[float] = []

    with _client(handler) as client:
        articles = fetch_gdelt(
            config,
            CUTOFF,
            http_client=client,
            sleep_fn=sleeps.append,
            stats=stats,
        )

    assert len(requests) == 1
    assert sleeps == []
    params = requests[0].url.params
    assert "sourcecountry:UK" in params["query"]
    assert '"home battery"' in params["query"]
    assert " OR " in params["query"]
    assert params["mode"] == "ArtList"
    assert params["format"] == "json"
    assert params["timespan"] == "7d"
    assert params["maxrecords"] == "75"
    assert params["sort"] == "DateDesc"

    assert stats.discarded_by_date == 1
    assert len(articles) == 1
    article = articles[0]
    assert article.adapter == "gdelt"
    assert article.title == "Battery & storage news"
    assert article.url == "https://news.example.com/gdelt-fresh"
    assert article.article_id == compute_article_id(article.url)
    assert article.source_name == "news.example.com"
    assert article.country_hint == "GB"
    assert article.snippet == ""
    assert article.published_at == datetime(2026, 12, 18, 14, 30, tzinfo=UTC)


def test_gdelt_enforces_polite_pacing_between_country_queries() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"articles": []})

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
        request_delay=5.0,
    )

    clock = [1000.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    with _client(handler) as client:
        articles = fetch_gdelt(
            config,
            CUTOFF,
            http_client=client,
            sleep_fn=fake_sleep,
            monotonic_fn=fake_monotonic,
        )

    assert articles == []
    assert len(requests) == 2
    assert sleeps == [5.0]
    query = requests[1].url.params["query"]
    assert "sourcecountry:GM" in query
    assert requests[0].url.params["timespan"] == "7d"
    assert requests[0].url.path == "/api/v2/doc/doc"
    assert GDELT_DOC_ENDPOINT.endswith("/api/v2/doc/doc")


def test_gdelt_retries_429_and_busy_text_then_succeeds() -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, text="rate limited")
        if calls == 2:
            return httpx.Response(200, text="Please limit requests...")
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "url": "https://news.example.com/recovered",
                        "title": "Recovered story",
                        "seendate": "20261219T090000Z",
                        "domain": "news.example.com",
                    }
                ]
            },
        )

    config = _make_config(request_delay=0.0)
    stats = IngestionStats()
    with _client(handler) as client:
        articles = fetch_gdelt(
            config,
            CUTOFF,
            http_client=client,
            sleep_fn=sleeps.append,
            stats=stats,
        )

    assert calls == 3
    assert sleeps == [1.0, 2.0]
    assert stats.failed_sources == 0
    assert [article.url for article in articles] == ["https://news.example.com/recovered"]


def test_gdelt_skips_gracefully_when_busy_retries_exhausted(caplog: Any) -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, text="busy")

    config = _make_config(request_delay=0.0)
    stats = IngestionStats()
    with caplog.at_level(logging.ERROR, logger="news_monitor"):
        with _client(handler) as client:
            articles = fetch_gdelt(
                config,
                CUTOFF,
                http_client=client,
                sleep_fn=sleeps.append,
                stats=stats,
            )

    assert calls == 4
    assert sleeps == [1.0, 2.0, 4.0]
    assert articles == []
    assert stats.failed_sources == 1
    assert any("GDELT returned non-JSON response" in rec.message for rec in caplog.records)


def test_build_gdelt_query_single_multi_and_quote_only_keywords() -> None:
    assert (
        build_gdelt_query(["home battery"], "UK")
        == '"home battery" sourcecountry:UK'
    )
    assert (
        build_gdelt_query(["home battery", "residential energy storage"], "GM")
        == '("home battery" OR "residential energy storage") sourcecountry:GM'
    )
    assert (
        build_gdelt_query([' "home battery" ', '""', "   "], "UK")
        == '"home battery" sourcecountry:UK'
    )
    assert build_gdelt_query(['""', "   "], "UK") == "sourcecountry:UK"


def test_gdelt_retry_backoff_exceeds_request_delay_without_double_sleep(
    caplog: Any,
) -> None:
    calls = 0
    clock = [1000.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, text="rate limited")
        if calls == 2:
            return httpx.Response(200, text="busy")
        return httpx.Response(200, json={"articles": []})

    config = _make_config(request_delay=5.0)
    with caplog.at_level(logging.WARNING, logger="news_monitor"):
        with _client(handler) as client:
            articles = fetch_gdelt(
                config,
                CUTOFF,
                http_client=client,
                sleep_fn=fake_sleep,
                monotonic_fn=lambda: clock[0],
            )

    assert calls == 3
    assert articles == []
    assert sleeps == [5.0, 10.0]
    assert any("retrying in 5.0s" in rec.message for rec in caplog.records)
    assert any("retrying in 10.0s" in rec.message for rec in caplog.records)


def test_gdelt_retries_json_scalar_busy_payload() -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json="Please limit requests...")
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "url": "https://news.example.com/scalar-recovered",
                        "title": "Scalar recovered story",
                        "seendate": "20261219T090000Z",
                        "domain": "news.example.com",
                    }
                ]
            },
        )

    config = _make_config(request_delay=0.0)
    with _client(handler) as client:
        articles = fetch_gdelt(
            config,
            CUTOFF,
            http_client=client,
            sleep_fn=sleeps.append,
        )

    assert calls == 2
    assert sleeps == [1.0]
    assert [article.url for article in articles] == [
        "https://news.example.com/scalar-recovered"
    ]
