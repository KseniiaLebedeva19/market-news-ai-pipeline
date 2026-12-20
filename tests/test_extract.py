from __future__ import annotations

import base64
import logging
import threading
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from typing import Any

import httpx
import pytest

import news_monitor.extract as extract_module
from news_monitor.config import AppConfig
from news_monitor.extract import (
    ExtractionStats,
    extract_articles,
    normalize_title,
    normalize_url,
    resolve_article_url,
)
from news_monitor.models import RawArticle, compute_article_id

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)

REAL_ARTICLE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Germany approves home battery subsidy</title>
  <meta name="description" content="Cabinet backs 500 million euro storage programme.">
</head>
<body>
  <header class="site-header">
    <div class="logo">Daily Energy Gazette</div>
    <nav class="main-nav">
      <a href="/">Home</a>
      <a href="/news">News</a>
      <a href="/markets">Markets</a>
      <a href="/subscribe">Subscribe</a>
    </nav>
  </header>
  <main>
    <article>
      <h1>Germany approves home battery subsidy</h1>
      <p class="byline">By Anna Muller | 18 December 2026</p>
      <p>The German cabinet approved a new subsidy programme for residential battery
      storage on Thursday, setting aside 500 million euros over three years for
      households that pair rooftop solar panels with home batteries.</p>
      <p>Under the plan, homeowners will receive a grant covering up to 30 percent of
      the installation cost, capped at 4,000 euros per property. The economy ministry
      said the scheme is designed to stabilise the electricity grid during evening
      peak demand.</p>
      <p>Industry groups welcomed the decision, saying it would accelerate adoption of
      solar storage systems in smaller towns. Consumer advocates called for a simple
      application process and clear rules on eligible equipment.</p>
      <p>The programme is expected to open for applications in the second quarter of
      2027, with details on eligible domestic and imported battery systems to be
      published in a separate ordinance.</p>
    </article>
  </main>
  <aside class="sidebar">
    <h2>Most read</h2>
    <ul><li>Weekly market wrap</li></ul>
  </aside>
  <footer class="site-footer">
    <p>Copyright 2026 Daily Energy Gazette. All rights reserved.</p>
  </footer>
</body>
</html>
"""

SHORT_PAYWALL_HTML = """<!DOCTYPE html>
<html>
<head><title>Premium article</title></head>
<body>
  <header><nav><a href="/">Home</a><a href="/subscribe">Subscribe</a></nav></header>
  <main>
    <article>
      <h1>Premium market analysis</h1>
      <p>Subscribe to continue reading this premium article.</p>
    </article>
  </main>
  <footer><p>Copyright 2026 Example News</p></footer>
</body>
</html>
"""

CONSENT_WALL_HTML = """<!DOCTYPE html>
<html>
<head><title>Before you continue to Google</title></head>
<body>
  <main>
    <h1>Before you continue to Google</h1>
    <p>We use cookies and data to deliver and maintain Google services, track outages,
    measure traffic and performance, and improve the quality of our services. This
    privacy consent wall requires acceptance before content can be displayed to visitors
    in the European Economic Area and the United Kingdom.</p>
    <button>Accept all</button>
    <button>Reject all</button>
    <p>Manage cookies and privacy preferences for personalized advertising.</p>
  </main>
</body>
</html>
"""


def _make_config(
    *,
    max_articles_to_extract: int = 150,
    max_article_chars: int = 4000,
) -> AppConfig:
    return AppConfig.model_validate(
        {
            "monitor": {
                "report_title": "Weekly Market News Brief",
                "product_category": "Home Batteries",
                "lookback_days": 7,
                "output_language": "English",
                "group_by": "country",
                "max_articles_to_extract": max_articles_to_extract,
            },
            "countries": [
                {
                    "code": "DE",
                    "name": "Germany",
                    "language": "de",
                    "gdelt_source_country": "GM",
                }
            ],
            "search": {"keywords": ["home battery"], "exclude_keywords": []},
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
                "gnews": {"enabled": False},
            },
            "llm": {"max_article_chars": max_article_chars},
            "pdf": {},
        }
    )


def _raw_article(
    *,
    url: str = "https://example.com/story",
    title: str = "Battery storage market update",
    source_name: str = "Example News",
    adapter: str = "rss",
    published_at: datetime | None = None,
    snippet: str = "Short RSS summary about battery storage.",
    canonical_url: str | None = None,
    article_id: str | None = None,
    country_hint: str = "DE",
) -> RawArticle:
    published = published_at or NOW
    return RawArticle(
        article_id=article_id or compute_article_id(canonical_url or url),
        title=title,
        url=url,
        canonical_url=canonical_url,
        source_name=source_name,
        adapter=adapter,  # type: ignore[arg-type]
        published_at=published,
        country_hint=country_hint,
        snippet=snippet,
    )


def _long_extractor(html: str, url: str) -> str | None:
    return (
        f"Extracted body for {url}. " + "Residential battery storage policy details. " * 12
    )


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_normalize_url_strips_tracking_fragments_and_orders_query() -> None:
    raw = (
        "HTTPS://Example.COM:443/News/Storage/?utm_source=rss&utm_medium=email"
        "&fbclid=abc&gclid=xyz&b=2&a=1&id=42#comments"
    )
    normalized = normalize_url(raw)
    assert normalized == "https://example.com/News/Storage?a=1&b=2&id=42"

    assert normalize_url(
        "http://Example.com:80/path///?UTM_Campaign=spring&ref=home&article=7"
    ) == "http://example.com/path?article=7"
    assert normalize_url("HTTPS://Example.COM:bad/Path/") == (
        "https://example.com:bad/Path"
    )
    assert (
        normalize_url(
            "https://example.com/story?msclkid=1&mc_cid=2&mc_eid=3&ref_src=tw"
            "&ref_url=x&igshid=4&oc=5&ved=6&usg=7&si=8&keep=yes"
        )
        == "https://example.com/story?keep=yes"
    )


def test_normalize_title_strips_publisher_suffix_and_punctuation() -> None:
    normalized = normalize_title(
        "Germany approves home battery subsidy! - Handelsblatt",
        "Handelsblatt",
    )
    assert normalized == "germany approves home battery subsidy"
    assert normalize_title("Storage fire rules update | Clean Energy Wire") == (
        "storage fire rules update"
    )


def test_resolve_google_news_legacy_base64_decodes_without_network() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise AssertionError("local base64 decoding must not perform an HTTP request")

    embedded = "https://publisher.example/news/storage-subsidy?utm_source=google"
    payload = b"\x08\x13\x12\x1f" + embedded.encode("utf-8")
    token = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    google_url = f"https://news.google.com/rss/articles/{token}?oc=5"

    with _client(handler) as client:
        resolved = resolve_article_url(google_url, client)

    assert resolved == "https://publisher.example/news/storage-subsidy"
    assert requests == []


def test_resolve_http_redirect_and_fallback_on_failures() -> None:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        if request.url.path == "/rss/articles/unresolvable":
            return httpx.Response(
                302,
                headers={
                    "location": (
                        "https://publisher.example/redirected-story?utm_medium=email"
                    )
                },
            )
        if request.url.path == "/redirected-story":
            return httpx.Response(200, text="<html>ok</html>")
        if request.url.path == "/rss/articles/forbidden":
            return httpx.Response(403, text="forbidden")
        if request.url.path == "/rss/articles/timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        if request.url.path == "/rss/articles/consent":
            return httpx.Response(200, text="consent wall")
        return httpx.Response(404)

    with _client(handler) as client:
        assert (
            resolve_article_url(
                "https://news.google.com/rss/articles/forbidden?oc=5",
                client,
            )
            == "https://news.google.com/rss/articles/forbidden"
        )
        assert (
            resolve_article_url(
                "https://news.google.com/rss/articles/timeout?oc=5",
                client,
            )
            == "https://news.google.com/rss/articles/timeout"
        )
        assert (
            resolve_article_url(
                "https://news.google.com/rss/articles/unresolvable?oc=5",
                client,
            )
            == "https://publisher.example/redirected-story"
        )
        assert (
            resolve_article_url(
                "https://news.google.com/rss/articles/consent?oc=5",
                client,
            )
            == "https://news.google.com/rss/articles/consent"
        )


def test_google_news_redirect_updates_canonical_url_and_article_id() -> None:
    token = base64.urlsafe_b64encode(b"\x08\x13\x12\x04NEWS").decode("ascii").rstrip("=")
    google_url = f"https://news.google.com/rss/articles/{token}?oc=5"
    final_url = "https://publisher.example/storage-brief"
    article = _raw_article(url=google_url, title="Storage brief", adapter="google_news_rss")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/rss/articles/"):
            return httpx.Response(
                301,
                headers={"location": f"{final_url}?utm_source=google-news"},
            )
        if request.url.path == "/storage-brief":
            return httpx.Response(
                200,
                text=REAL_ARTICLE_HTML,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        return httpx.Response(404)

    with _client(handler) as client:
        results, stats = extract_articles(
            [article],
            _make_config(),
            http_client=client,
            extractor_fn=_long_extractor,
        )

    assert len(results) == 1
    enriched = results[0]
    assert enriched.url == google_url
    assert enriched.canonical_url == final_url
    assert enriched.article_id == compute_article_id(final_url)
    assert enriched.text_source == "trafilatura"
    assert stats.extracted_full_count == 1


def test_canonical_url_dedup_prefers_direct_publisher_adapter() -> None:
    direct = _raw_article(
        url="https://example.com/news/storage?utm_source=feed",
        title="Battery subsidy approved",
        adapter="rss",
        published_at=NOW - timedelta(hours=2),
        snippet="Direct RSS summary.",
    )
    google = _raw_article(
        url="https://EXAMPLE.com/news/storage/",
        title="Battery subsidy approved - Example News",
        adapter="google_news_rss",
        published_at=NOW - timedelta(hours=6),
        snippet="Longer Google News summary about the battery subsidy.",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=REAL_ARTICLE_HTML,
            headers={"content-type": "text/html"},
        )

    with _client(handler) as client:
        results, stats = extract_articles(
            [google, direct],
            _make_config(),
            http_client=client,
            extractor_fn=_long_extractor,
        )

    assert len(results) == 1
    assert results[0].adapter == "rss"
    assert results[0].canonical_url == "https://example.com/news/storage"
    assert stats.input_count == 2
    assert stats.deduped_url_count == 1
    assert stats.extracted_full_count == 1


def test_near_duplicate_syndicated_titles_collapse_but_distinct_remain() -> None:
    first = _raw_article(
        url="https://publisher-a.example/germany-subsidy",
        title="Germany approves home battery subsidy - Handelsblatt",
        source_name="Handelsblatt",
        adapter="rss",
        published_at=NOW - timedelta(hours=5),
        snippet="First syndicated version.",
    )
    second = _raw_article(
        url="https://publisher-b.example/germany-battery-grant",
        title="Germany approves home battery subsidy | Clean Energy Wire",
        source_name="Clean Energy Wire",
        adapter="google_news_rss",
        published_at=NOW - timedelta(hours=4),
        snippet="Second syndicated version with longer snippet text.",
    )
    distinct = _raw_article(
        url="https://publisher-c.example/france-storage-tax-credits",
        title="France expands solar storage tax credits",
        source_name="Le Finance",
        adapter="gdelt",
        published_at=NOW - timedelta(hours=3),
        snippet="Distinct story.",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=REAL_ARTICLE_HTML,
            headers={"content-type": "text/html"},
        )

    with _client(handler) as client:
        results, stats = extract_articles(
            [first, second, distinct],
            _make_config(),
            http_client=client,
            extractor_fn=_long_extractor,
        )

    assert len(results) == 2
    assert {item.url for item in results} == {first.url, distinct.url}
    assert next(item for item in results if item.url == first.url).source_name == (
        "Handelsblatt"
    )
    assert stats.deduped_title_count == 1
    assert stats.deduped_url_count == 0


def test_max_articles_to_extract_cap_is_enforced_newest_first() -> None:
    articles = [
        _raw_article(
            url=f"https://example.com/story-{index}",
            title=title,
            published_at=NOW - timedelta(hours=index),
            snippet=f"Snippet {index}",
        )
        for index, title in enumerate(
            [
                "Grid tariff ruling in Germany",
                "Battery maker opens new plant",
                "Solar rebate scheme expanded",
                "Storage fire safety standards",
            ]
        )
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=REAL_ARTICLE_HTML,
            headers={"content-type": "text/html"},
        )

    with _client(handler) as client:
        results, stats = extract_articles(
            articles,
            _make_config(max_articles_to_extract=2),
            http_client=client,
            extractor_fn=_long_extractor,
        )

    assert len(results) == 2
    assert {item.url for item in results} == {
        "https://example.com/story-0",
        "https://example.com/story-1",
    }
    assert stats.input_count == 4
    assert stats.capped_count == 2


def test_real_trafilatura_extracts_clean_article_body() -> None:
    article = _raw_article(
        url="https://news.example.com/germany-battery-subsidy",
        title="Germany approves home battery subsidy",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=REAL_ARTICLE_HTML,
            headers={"content-type": "text/html; charset=utf-8"},
        )

    with _client(handler) as client:
        results, stats = extract_articles(
            [article],
            _make_config(),
            http_client=client,
        )

    assert len(results) == 1
    enriched = results[0]
    assert enriched.text_source == "trafilatura"
    assert enriched.char_count == len(enriched.full_text)
    assert enriched.char_count > 200
    assert "German cabinet approved a new subsidy programme" in enriched.full_text
    assert "homeowners will receive a grant covering up to 30 percent" in enriched.full_text
    assert "Subscribe" not in enriched.full_text
    assert "Copyright 2026 Daily Energy Gazette" not in enriched.full_text
    assert stats.extracted_full_count == 1
    assert stats.snippet_fallback_count == 0


def test_failed_and_short_fetches_fall_back_with_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    articles = [
        _raw_article(
            url="https://example.com/forbidden",
            title="Forbidden story",
            snippet="RSS summary for forbidden article.",
        ),
        _raw_article(
            url="https://example.com/missing",
            title="Missing story",
            snippet="RSS summary for missing article.",
        ),
        _raw_article(
            url="https://example.com/timeout",
            title="Timeout story title fallback",
            snippet="",
        ),
        _raw_article(
            url="https://example.com/paywall",
            title="Paywall story",
            snippet="Subscribe to read the paywall story.",
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/forbidden":
            return httpx.Response(403, text="Forbidden")
        if request.url.path == "/missing":
            return httpx.Response(404, text="Not found")
        if request.url.path == "/timeout":
            raise httpx.ReadTimeout("read timed out", request=request)
        if request.url.path == "/paywall":
            return httpx.Response(
                200,
                text=SHORT_PAYWALL_HTML,
                headers={"content-type": "text/html"},
            )
        return httpx.Response(500)

    with (
        caplog.at_level(logging.WARNING, logger="news_monitor.extract"),
        _client(handler) as client,
    ):
        results, stats = extract_articles(
            articles,
            _make_config(),
            http_client=client,
        )

    assert len(results) == 4
    assert stats.extracted_full_count == 0
    assert stats.snippet_fallback_count == 4
    assert all(item.text_source == "snippet_fallback" for item in results)

    by_url = {item.url: item for item in results}
    assert by_url["https://example.com/forbidden"].full_text == (
        "RSS summary for forbidden article."
    )
    assert by_url["https://example.com/missing"].full_text == (
        "RSS summary for missing article."
    )
    assert by_url["https://example.com/timeout"].full_text == "Timeout story title fallback"
    assert by_url["https://example.com/paywall"].full_text == (
        "Subscribe to read the paywall story."
    )
    assert all(item.char_count == len(item.full_text) for item in results)

    warning_records = [
        record for record in caplog.records if record.name == "news_monitor.extract"
    ]
    assert len(warning_records) == 4
    combined_logs = "\n".join(record.getMessage() for record in warning_records)
    for article in articles:
        assert article.article_id in combined_logs
    assert "HTTP 403" in combined_logs
    assert "HTTP 404" in combined_logs
    assert "timeout" in combined_logs.lower()


def test_long_article_text_is_truncated_to_max_article_chars() -> None:
    article = _raw_article(url="https://example.com/long-story", title="Long story")
    long_text = "A" * 5000

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=REAL_ARTICLE_HTML,
            headers={"content-type": "text/html"},
        )

    with _client(handler) as client:
        results, stats = extract_articles(
            [article],
            _make_config(max_article_chars=4000),
            http_client=client,
            extractor_fn=lambda html, url: long_text,
        )

    assert len(results) == 1
    enriched = results[0]
    assert len(enriched.full_text) == 4000
    assert enriched.char_count == 4000
    assert enriched.text_source == "trafilatura"
    assert stats.extracted_full_count == 1


def test_post_fetch_redirect_collision_collapses_duplicates() -> None:
    first = _raw_article(
        url="https://wire.example.com/alias-one",
        title="Storage incentive approved in Germany",
        source_name="Wire One",
        adapter="rss",
        published_at=NOW - timedelta(hours=1),
    )
    second = _raw_article(
        url="https://wire.example.com/alias-two",
        title="Cabinet backs new battery grant programme",
        source_name="Wire Two",
        adapter="gdelt",
        published_at=NOW - timedelta(hours=2),
    )
    final_url = "https://publisher.example.com/final-incentive-story"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/alias-one":
            return httpx.Response(
                301,
                headers={"location": f"{final_url}?utm_source=alias-one"},
            )
        if request.url.path == "/alias-two":
            return httpx.Response(
                302,
                headers={"location": f"{final_url}?utm_source=alias-two"},
            )
        if request.url.path == "/final-incentive-story":
            return httpx.Response(
                200,
                text=REAL_ARTICLE_HTML,
                headers={"content-type": "text/html"},
            )
        return httpx.Response(404)

    with _client(handler) as client:
        results, stats = extract_articles(
            [first, second],
            _make_config(),
            http_client=client,
            extractor_fn=_long_extractor,
        )

    assert len(results) == 1
    assert results[0].canonical_url == final_url
    assert results[0].article_id == compute_article_id(final_url)
    assert stats.post_fetch_deduped_count == 1
    assert stats.extracted_full_count == 2



def test_resolve_rejects_consent_wall_and_accepts_redirected_paywall_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "news.google.com":
            if request.url.path.endswith("/consent-story"):
                return httpx.Response(
                    302,
                    headers={
                        "location": (
                            "https://consent.google.com/m?continue=https://news.google.com"
                        )
                    },
                )
            if request.url.path.endswith("/paywall-story"):
                return httpx.Response(
                    302,
                    headers={"location": "https://publisher.example/premium-story?utm_source=gn"},
                )
        if request.url.host == "consent.google.com":
            return httpx.Response(
                200,
                text=CONSENT_WALL_HTML,
                headers={"content-type": "text/html"},
            )
        if request.url.host == "publisher.example" and request.url.path == "/premium-story":
            return httpx.Response(403, text="paywall")
        return httpx.Response(404)

    consent_url = "https://news.google.com/rss/articles/consent-story?oc=5"
    paywall_url = "https://news.google.com/rss/articles/paywall-story?oc=5"

    with _client(handler) as client:
        assert resolve_article_url(consent_url, client) == (
            "https://news.google.com/rss/articles/consent-story"
        )
        assert resolve_article_url(paywall_url, client) == (
            "https://publisher.example/premium-story"
        )


def test_extract_rejects_consent_wall_redirect_and_keeps_original_url(
    caplog: pytest.LogCaptureFixture,
) -> None:
    google_url = "https://news.google.com/rss/articles/consent-story?oc=5"
    article = _raw_article(
        url=google_url,
        title="EU consent story",
        source_name="Google News",
        adapter="google_news_rss",
        snippet="RSS summary for consent story.",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "news.google.com":
            return httpx.Response(
                302,
                headers={
                    "location": (
                        "https://consent.google.com/m?continue=https://news.google.com"
                    )
                },
            )
        if request.url.host == "consent.google.com":
            return httpx.Response(
                200,
                text=CONSENT_WALL_HTML,
                headers={"content-type": "text/html"},
            )
        return httpx.Response(404)

    with (
        caplog.at_level(logging.WARNING, logger="news_monitor.extract"),
        _client(handler) as client,
    ):
        results, stats = extract_articles(
            [article],
            _make_config(),
            http_client=client,
        )

    expected_canonical = "https://news.google.com/rss/articles/consent-story"
    assert len(results) == 1
    enriched = results[0]
    assert enriched.canonical_url == expected_canonical
    assert enriched.article_id == compute_article_id(expected_canonical)
    assert enriched.text_source == "snippet_fallback"
    assert enriched.full_text == "RSS summary for consent story."
    assert "privacy" not in enriched.full_text.lower()
    assert stats.snippet_fallback_count == 1
    assert any("consent" in record.getMessage().lower() for record in caplog.records)


def test_normalize_title_does_not_double_strip_or_remove_headline_clauses() -> None:
    first = normalize_title(
        "Germany battery subsidy - new 500M grant announced - Reuters",
        "Reuters",
    )
    second = normalize_title(
        "Germany battery subsidy - opposition criticizes cost - Bloomberg",
        "Bloomberg",
    )
    assert first == "germany battery subsidy new 500m grant announced"
    assert second == "germany battery subsidy opposition criticizes cost"
    assert SequenceMatcher(None, first, second).ratio() < 0.90
    assert normalize_title("UK battery policy - installer group raises alarm") == (
        "uk battery policy installer group raises alarm"
    )


def test_internal_dash_headlines_are_not_falsely_deduplicated() -> None:
    first = _raw_article(
        url="https://example.com/subsidy-grant",
        title="Germany battery subsidy - new 500M grant announced - Reuters",
        source_name="Reuters",
        adapter="rss",
    )
    second = _raw_article(
        url="https://example.com/subsidy-criticism",
        title="Germany battery subsidy - opposition criticizes cost - Bloomberg",
        source_name="Bloomberg",
        adapter="rss",
        published_at=NOW - timedelta(hours=1),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=REAL_ARTICLE_HTML,
            headers={"content-type": "text/html"},
        )

    with _client(handler) as client:
        results, stats = extract_articles(
            [first, second],
            _make_config(),
            http_client=client,
            extractor_fn=_long_extractor,
        )

    assert len(results) == 2
    assert stats.deduped_title_count == 0


def test_near_duplicate_title_similarity_above_threshold_but_below_one_collapses() -> None:
    first = _raw_article(
        url="https://example.com/programme",
        title="Germany approves new home battery subsidy programme - Handelsblatt",
        source_name="Handelsblatt",
        adapter="rss",
        published_at=NOW - timedelta(hours=2),
    )
    second = _raw_article(
        url="https://example.com/program",
        title="Germany approves new home battery subsidy program | Clean Energy Wire",
        source_name="Clean Energy Wire",
        adapter="google_news_rss",
        published_at=NOW - timedelta(hours=1),
    )
    first_title = normalize_title(first.title, first.source_name)
    second_title = normalize_title(second.title, second.source_name)
    ratio = SequenceMatcher(None, first_title, second_title).ratio()
    assert 0.90 < ratio < 1.0

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=REAL_ARTICLE_HTML,
            headers={"content-type": "text/html"},
        )

    with _client(handler) as client:
        results, stats = extract_articles(
            [first, second],
            _make_config(),
            http_client=client,
            extractor_fn=_long_extractor,
        )

    assert len(results) == 1
    assert results[0].url == first.url
    assert stats.deduped_title_count == 1


def test_post_fetch_dedup_prefers_trafilatura_over_snippet_fallback() -> None:
    fallback_article = _raw_article(
        url="https://wire.example.com/alias-fallback",
        title="Storage incentive approved in Germany",
        source_name="Wire Fallback",
        adapter="rss",
        published_at=NOW - timedelta(hours=1),
    )
    full_article = _raw_article(
        url="https://wire.example.com/alias-full",
        title="Cabinet backs new battery grant programme",
        source_name="Wire Full",
        adapter="google_news_rss",
        published_at=NOW - timedelta(hours=2),
    )
    final_url = "https://publisher.example.com/final-story"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/alias-fallback":
            return httpx.Response(
                301,
                headers={"location": f"{final_url}?utm_source=short"},
            )
        if request.url.path == "/alias-full":
            return httpx.Response(
                301,
                headers={"location": f"{final_url}?utm_source=full"},
            )
        if request.url.path == "/final-story":
            if request.url.params.get("utm_source") == "short":
                return httpx.Response(
                    200,
                    text=SHORT_PAYWALL_HTML,
                    headers={"content-type": "text/html"},
                )
            return httpx.Response(
                200,
                text=REAL_ARTICLE_HTML,
                headers={"content-type": "text/html"},
            )
        return httpx.Response(404)

    with _client(handler) as client:
        results, stats = extract_articles(
            [fallback_article, full_article],
            _make_config(),
            http_client=client,
        )

    assert len(results) == 1
    winner = results[0]
    assert winner.canonical_url == final_url
    assert winner.text_source == "trafilatura"
    assert "German cabinet approved a new subsidy programme" in winner.full_text
    assert winner.source_name == "Wire Full"
    assert stats.post_fetch_deduped_count == 1
    assert stats.snippet_fallback_count == 1
    assert stats.extracted_full_count == 1


def test_binary_content_types_fall_back_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pdf_article = _raw_article(
        url="https://example.com/report.pdf",
        title="PDF report",
        snippet="PDF snippet fallback.",
    )
    image_article = _raw_article(
        url="https://example.com/chart.png",
        title="PNG chart",
        snippet="PNG snippet fallback.",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".pdf"):
            return httpx.Response(
                200,
                text="%PDF-1.7 binary payload",
                headers={"content-type": "application/pdf"},
            )
        if request.url.path.endswith(".png"):
            return httpx.Response(
                200,
                text="\x89PNG binary payload",
                headers={"content-type": "image/png"},
            )
        return httpx.Response(404)

    with (
        caplog.at_level(logging.WARNING, logger="news_monitor.extract"),
        _client(handler) as client,
    ):
        results, stats = extract_articles(
            [pdf_article, image_article],
            _make_config(),
            http_client=client,
        )

    assert len(results) == 2
    assert all(item.text_source == "snippet_fallback" for item in results)
    assert {item.full_text for item in results} == {
        "PDF snippet fallback.",
        "PNG snippet fallback.",
    }
    assert stats.snippet_fallback_count == 2
    logs = "\n".join(record.getMessage() for record in caplog.records)
    assert "unsupported content type" in logs
    assert "application/pdf" in logs
    assert "image/png" in logs


def test_canonical_url_dedupe_tiebreaks_earliest_then_longest_snippet() -> None:
    late_long = _raw_article(
        url="https://example.com/tie-earliest?utm_source=a",
        title="Storage grid tariff ruling",
        adapter="rss",
        published_at=NOW - timedelta(hours=1),
        snippet="A much longer snippet that should lose to the earlier article.",
    )
    early_short = _raw_article(
        url="https://EXAMPLE.com/tie-earliest/",
        title="Storage grid tariff decision",
        adapter="rss",
        published_at=NOW - timedelta(hours=3),
        snippet="Short.",
    )
    empty_snippet = _raw_article(
        url="https://example.com/tie-snippet?utm_medium=b",
        title="Battery factory investment news",
        adapter="gdelt",
        published_at=NOW - timedelta(hours=2),
        snippet="",
    )
    longer_snippet = _raw_article(
        url="https://EXAMPLE.com/tie-snippet",
        title="Battery factory investment update",
        adapter="gdelt",
        published_at=NOW - timedelta(hours=2),
        snippet="Longer non-empty snippet wins the final tie-break.",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=REAL_ARTICLE_HTML,
            headers={"content-type": "text/html"},
        )

    with _client(handler) as client:
        results, stats = extract_articles(
            [late_long, early_short, empty_snippet, longer_snippet],
            _make_config(),
            http_client=client,
            extractor_fn=_long_extractor,
        )

    assert len(results) == 2
    by_url = {item.canonical_url: item for item in results}
    assert by_url["https://example.com/tie-earliest"].url == early_short.url
    assert by_url["https://example.com/tie-snippet"].url == longer_snippet.url
    assert stats.deduped_url_count == 2


def test_extract_articles_propagates_timeout_seconds_to_all_requests() -> None:
    token = base64.urlsafe_b64encode(b"\x08\x13\x12\x04NEWS").decode("ascii").rstrip("=")
    google_url = f"https://news.google.com/rss/articles/{token}?oc=5"
    article = _raw_article(
        url=google_url,
        title="Timeout propagation story",
        adapter="google_news_rss",
    )
    observed_timeouts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeout = request.extensions.get("timeout")
        if isinstance(timeout, dict) and "read" in timeout:
            observed_timeouts.append(float(timeout["read"]))
        if request.url.path.startswith("/rss/articles/"):
            return httpx.Response(
                302,
                headers={"location": "https://publisher.example/timeout-target"},
            )
        if request.url.path == "/timeout-target":
            return httpx.Response(
                200,
                text=REAL_ARTICLE_HTML,
                headers={"content-type": "text/html"},
            )
        return httpx.Response(404)

    with _client(handler) as client:
        results, _ = extract_articles(
            [article],
            _make_config(),
            timeout_seconds=2.5,
            http_client=client,
            extractor_fn=_long_extractor,
        )

    assert len(results) == 1
    assert observed_timeouts
    assert all(value == 2.5 for value in observed_timeouts)


def test_extract_articles_uses_per_worker_clients_and_closes_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_client_cls = httpx.Client
    created_clients: list[httpx.Client] = []
    barrier = threading.Barrier(2)

    def handler(request: httpx.Request) -> httpx.Response:
        barrier.wait(timeout=5)
        return httpx.Response(
            200,
            text=REAL_ARTICLE_HTML,
            headers={"content-type": "text/html"},
        )

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        client = real_client_cls(
            *args,
            transport=httpx.MockTransport(handler),
            **kwargs,
        )
        created_clients.append(client)
        return client

    monkeypatch.setattr(extract_module.httpx, "Client", client_factory)
    articles = [
        _raw_article(
            url="https://example.com/worker-one",
            title="Grid tariff ruling in Germany",
        ),
        _raw_article(
            url="https://example.com/worker-two",
            title="Battery maker opens new plant",
            published_at=NOW - timedelta(hours=1),
        ),
    ]

    results, stats = extract_articles(
        articles,
        _make_config(),
        max_workers=2,
        extractor_fn=_long_extractor,
    )

    assert len(results) == 2
    assert stats.extracted_full_count == 2
    assert len(created_clients) == 2
    assert all(client.is_closed for client in created_clients)


def test_non_2xx_redirect_to_error_page_keeps_original_canonical_urls() -> None:
    first = _raw_article(
        url="https://publisher.example/story-one",
        title="Grid tariff ruling in Germany",
        snippet="First failed story snippet.",
    )
    second = _raw_article(
        url="https://publisher.example/story-two",
        title="Battery maker opens new plant",
        snippet="Second failed story snippet.",
        published_at=NOW - timedelta(hours=1),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path in {"/story-one", "/story-two"}:
            return httpx.Response(302, headers={"location": "/error/404"})
        if request.url.path == "/error/404":
            return httpx.Response(
                404,
                text="<html><body>Page not found</body></html>",
                headers={"content-type": "text/html"},
            )
        return httpx.Response(500)

    with _client(handler) as client:
        results, stats = extract_articles(
            [first, second],
            _make_config(),
            http_client=client,
        )

    assert len(results) == 2
    by_url = {item.url: item for item in results}
    assert by_url[first.url].canonical_url == first.url
    assert by_url[first.url].article_id == compute_article_id(first.url)
    assert by_url[second.url].canonical_url == second.url
    assert by_url[second.url].article_id == compute_article_id(second.url)
    assert all(item.text_source == "snippet_fallback" for item in results)
    assert stats.post_fetch_deduped_count == 0

def test_extract_articles_empty_input_returns_zero_stats() -> None:
    results, stats = extract_articles([], _make_config())
    assert results == []
    assert stats == ExtractionStats()
