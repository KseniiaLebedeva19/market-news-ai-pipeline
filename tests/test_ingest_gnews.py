from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from news_monitor.config import AppConfig, RuntimeSecrets
from news_monitor.ingest import IngestionStats
from news_monitor.ingest.gnews import GNEWS_SEARCH_ENDPOINT, build_gnews_params, fetch_gnews
from news_monitor.models import compute_article_id

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
CUTOFF = NOW - timedelta(days=7)


def _make_config(
    *,
    gnews_enabled: bool,
    keywords: list[str] | None = None,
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
            "countries": [
                {
                    "code": "GB",
                    "name": "United Kingdom",
                    "language": "en",
                    "gdelt_source_country": "UK",
                }
            ],
            "search": {
                "keywords": keywords
                or ["home battery", "residential energy storage"],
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
                    "enabled": False,
                    "max_records_per_query": 75,
                    "request_delay_seconds": 5.0,
                },
                "gnews": {"enabled": gnews_enabled},
            },
            "llm": {},
            "pdf": {},
        }
    )


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_gnews_skipped_when_disabled() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"articles": []})

    config = _make_config(gnews_enabled=False)
    with _client(handler) as client:
        articles = fetch_gnews(
            config,
            CUTOFF,
            secrets=RuntimeSecrets(gnews_api_key="unused-key"),
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert articles == []
    assert calls == []


@pytest.mark.parametrize("secret_value", [None, "", "   "])
def test_gnews_enabled_without_key_logs_error_and_returns_empty(
    secret_value: str | None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: Any,
) -> None:
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"articles": []})

    config = _make_config(gnews_enabled=True)
    stats = IngestionStats()
    with caplog.at_level(logging.ERROR, logger="news_monitor"):
        with _client(handler) as client:
            articles = fetch_gnews(
                config,
                CUTOFF,
                secrets=RuntimeSecrets(gnews_api_key=secret_value),
                http_client=client,
                sleep_fn=lambda _: None,
                stats=stats,
            )

    assert articles == []
    assert calls == []
    assert stats.failed_sources == 1
    assert any(
        "GNEWS_API_KEY" in rec.message and "sources.gnews.enabled" in rec.message
        for rec in caplog.records
    )


def test_gnews_parses_payload_builds_params_and_enforces_cutoff() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url.host == "gnews.io"
        assert request.url.path == "/api/v4/search"
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "title": "New home battery &amp; rebate",
                        "url": "https://news.example.com/gnews-fresh",
                        "publishedAt": "2026-12-18T09:15:00Z",
                        "description": "<p>Great &amp; news</p>",
                        "content": "truncated",
                        "source": {"name": "Example News"},
                    },
                    {
                        "title": "Content only snippet",
                        "url": "https://news.example.com/gnews-content",
                        "publishedAt": "2026-12-19T10:00:00Z",
                        "description": "",
                        "content": "<p>Content fallback</p>",
                        "source": {"name": "Second Source"},
                    },
                    {
                        "title": "Stale battery story",
                        "url": "https://news.example.com/gnews-stale",
                        "publishedAt": "2026-12-01T09:00:00Z",
                        "description": "old",
                        "source": {"name": "Old Source"},
                    },
                ]
            },
        )

    config = _make_config(gnews_enabled=True)
    stats = IngestionStats()
    sleeps: list[float] = []

    with _client(handler) as client:
        articles = fetch_gnews(
            config,
            CUTOFF,
            secrets=RuntimeSecrets(gnews_api_key="secret-key"),
            http_client=client,
            sleep_fn=sleeps.append,
            stats=stats,
        )

    assert len(requests) == 1
    assert sleeps == []
    params = requests[0].url.params
    assert params["q"] == '"home battery" OR "residential energy storage"'
    assert params["country"] == "gb"
    assert params["lang"] == "en"
    assert params["from"] == "2026-12-13T12:00:00Z"
    assert params["max"] == "10"
    assert params["apikey"] == "secret-key"
    assert str(requests[0].url).startswith(GNEWS_SEARCH_ENDPOINT)

    assert stats.discarded_by_date == 1
    assert len(articles) == 2
    fresh = next(a for a in articles if a.url == "https://news.example.com/gnews-fresh")
    assert fresh.adapter == "gnews"
    assert fresh.title == "New home battery & rebate"
    assert fresh.source_name == "Example News"
    assert fresh.country_hint == "GB"
    assert fresh.article_id == compute_article_id(fresh.url)
    assert fresh.snippet == "Great & news"
    assert fresh.published_at == datetime(2026, 12, 18, 9, 15, tzinfo=UTC)

    content_only = next(a for a in articles if a.url == "https://news.example.com/gnews-content")
    assert content_only.snippet == "Content fallback"
    assert content_only.source_name == "Second Source"


def test_gnews_uses_env_api_key_when_secrets_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GNEWS_API_KEY", "env-key")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"articles": []})

    config = _make_config(gnews_enabled=True)
    with _client(handler) as client:
        articles = fetch_gnews(
            config,
            CUTOFF,
            secrets=None,
            http_client=client,
            sleep_fn=lambda _: None,
        )

    assert articles == []
    assert len(requests) == 1
    assert requests[0].url.params["apikey"] == "env-key"


def test_gnews_retries_429_5xx_timeout_with_backoff_then_succeeds() -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, text="rate limited")
        if calls == 2:
            return httpx.Response(503, text="service unavailable")
        if calls == 3:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "title": "Recovered GNews story",
                        "url": "https://news.example.com/gnews-recovered",
                        "publishedAt": "2026-12-19T10:00:00Z",
                        "description": "Recovered",
                        "source": {"name": "Example News"},
                    }
                ]
            },
        )

    config = _make_config(gnews_enabled=True)
    stats = IngestionStats()
    with _client(handler) as client:
        articles = fetch_gnews(
            config,
            CUTOFF,
            secrets=RuntimeSecrets(gnews_api_key="retry-secret-key"),
            http_client=client,
            sleep_fn=sleeps.append,
            stats=stats,
        )

    assert calls == 4
    assert sleeps == [1.0, 2.0, 4.0]
    assert stats.failed_sources == 0
    assert [article.url for article in articles] == ["https://news.example.com/gnews-recovered"]


@pytest.mark.parametrize(
    ("status", "expected_calls", "expected_sleeps"),
    [
        (403, 1, []),
        (429, 4, [1.0, 2.0, 4.0]),
        (503, 4, [1.0, 2.0, 4.0]),
    ],
)
def test_gnews_http_failure_skips_and_never_logs_api_key(
    status: int,
    expected_calls: int,
    expected_sleeps: list[float],
    caplog: Any,
) -> None:
    secret_key = "top-secret-gnews-key"
    calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, text="failure")

    config = _make_config(gnews_enabled=True)
    stats = IngestionStats()
    with caplog.at_level(logging.ERROR, logger="news_monitor"):
        with _client(handler) as client:
            articles = fetch_gnews(
                config,
                CUTOFF,
                secrets=RuntimeSecrets(gnews_api_key=secret_key),
                http_client=client,
                sleep_fn=sleeps.append,
                stats=stats,
            )

    assert calls == expected_calls
    assert sleeps == expected_sleeps
    assert articles == []
    assert stats.failed_sources == 1
    assert f"HTTP {status}" in caplog.text
    assert secret_key not in caplog.text


def test_gnews_network_exception_logs_redacted_message(caplog: Any) -> None:
    secret_key = "network-secret-gnews-key"
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectTimeout(
            "connection failed for https://gnews.io/api/v4/search?q=x&"
            f"apikey={secret_key}"
        )

    config = _make_config(gnews_enabled=True)
    stats = IngestionStats()
    with caplog.at_level(logging.ERROR, logger="news_monitor"):
        with _client(handler) as client:
            articles = fetch_gnews(
                config,
                CUTOFF,
                secrets=RuntimeSecrets(gnews_api_key=secret_key),
                http_client=client,
                sleep_fn=lambda _: None,
                stats=stats,
            )

    assert calls == 4
    assert articles == []
    assert stats.failed_sources == 1
    assert secret_key not in caplog.text
    assert "apikey=***" in caplog.text


def test_gnews_params_strip_embedded_quotes_and_blank_keywords() -> None:
    config = _make_config(
        gnews_enabled=True,
        keywords=['  "home battery" ', '""', "   ", "solar storage subsidy"],
    )
    params = build_gnews_params(config, "GB", "en", CUTOFF, "test-key")
    assert params["q"] == '"home battery" OR "solar storage subsidy"'
