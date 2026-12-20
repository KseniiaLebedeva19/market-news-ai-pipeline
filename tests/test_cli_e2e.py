"""Offline end-to-end CLI integration tests for the complete pipeline."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit
from xml.sax.saxutils import escape

import httpx
import pytest
import yaml
from openai import APIStatusError, AuthenticationError, InternalServerError
from pypdf import PdfReader

import news_monitor.cli as cli_module
import news_monitor.llm.client as llm_client_module
import news_monitor.pdf.renderer as renderer_module
from news_monitor.cli import main, run_pipeline
from news_monitor.config import RuntimeSecrets, load_config
from news_monitor.extract import ExtractionStats
from news_monitor.ingest import IngestionStats
from news_monitor.llm.client import DeepSeekClient
from news_monitor.models import ConfigError, ExtractedArticle, RawArticle, compute_article_id

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_HTTPX_CLIENT = httpx.Client

NOW = datetime(2026, 12, 20, 7, 0, tzinfo=UTC)

HAPPY_CANONICAL = {
    "germany_subsidy": "https://publisher.example/de/home-battery-subsidy",
    "uk_vat": "https://publisher.example/uk/vat-relief",
    "paywall": "https://paywall.example/eu-tariff-probe",
    "octopus": "https://publisher.example/uk/octopus-tariff",
    "bavaria": "https://publisher.example/de/balcony-solar-permits",
}

HAPPY_CITED_DATES = {
    "germany_subsidy": datetime(2026, 12, 18, 9, 0, tzinfo=UTC),
    "uk_vat": datetime(2026, 12, 17, 10, 0, tzinfo=UTC),
    "octopus": datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
    "bavaria": datetime(2026, 12, 19, 10, 0, tzinfo=UTC),
}


@dataclass
class _FeedItem:
    title: str
    link: str
    published_at: datetime
    description: str = ""
    source_name: str | None = None


def _rss_xml(items: list[_FeedItem], *, feed_title: str = "Test Feed") -> str:
    parts = [
        '<?xml version="1.0"?>',
        '<rss version="2.0"><channel>',
        f"<title>{escape(feed_title)}</title>",
    ]
    for item in items:
        parts.append("<item>")
        parts.append(f"<title>{escape(item.title)}</title>")
        parts.append(f"<link>{escape(item.link)}</link>")
        parts.append(
            f"<pubDate>{item.published_at.strftime('%a, %d %b %Y %H:%M:%S GMT')}</pubDate>"
        )
        parts.append(f"<description>{escape(item.description)}</description>")
        if item.source_name:
            parts.append(
                f'<source url="https://publisher.example">'
                f"{escape(item.source_name)}</source>"
            )
        parts.append("</item>")
    parts.append("</channel></rss>")
    return "".join(parts)


def _article_paragraphs(title: str) -> list[str]:
    return [
        f"{title} marks a significant development for the residential energy storage market.",
        (
            "The announcement sets out concrete measures covering home batteries, solar "
            "storage incentives, and grid connection rules for households across the region."
        ),
        (
            "Industry participants said the changes would affect installation pricing, "
            "supplier partnerships, and near-term demand across multiple markets."
        ),
        (
            "Analysts expect further detail on eligibility and implementation timing to be "
            "published in the coming weeks."
        ),
    ]


def _article_html(title: str, paragraphs: list[str]) -> str:
    body = "".join(f"<p>{escape(paragraph)}</p>" for paragraph in paragraphs)
    escaped_title = escape(title)
    return (
        "<!DOCTYPE html>"
        '<html lang="en"><head><meta charset="utf-8">'
        f"<title>{escaped_title}</title>"
        f'<meta name="description" content="{escaped_title}">'
        "</head><body>"
        '<header class="site-header"><nav><a href="/">Home</a>'
        '<a href="/subscribe">Subscribe</a></nav></header>'
        "<main><article>"
        f"<h1>{escaped_title}</h1>"
        f"{body}"
        "</article></main>"
        '<footer><p>Copyright 2026 Daily Energy Gazette.</p></footer>'
        "</body></html>"
    )


def _html_response(title: str) -> httpx.Response:
    return httpx.Response(
        200,
        text=_article_html(title, _article_paragraphs(title)),
        headers={"content-type": "text/html; charset=utf-8"},
    )


def _write_config(
    path: Path,
    *,
    output_dir: Path,
    rss_feeds: list[dict[str, str]] | None = None,
    google: bool = False,
    gdelt: bool = False,
    batch_size: int = 3,
    max_retries: int = 3,
    lookback_days: int = 7,
    generate_empty_report: bool = True,
) -> Path:
    if rss_feeds is None:
        rss_feeds = [
            {
                "name": "Test Feed",
                "url": "https://feeds.example.com/one.xml",
                "country": "GLOBAL",
            }
        ]
    data = {
        "monitor": {
            "report_title": "Weekly Market News Brief",
            "product_category": "Consumer Energy Storage & Home Batteries",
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
            },
            {
                "code": "DE",
                "name": "Germany",
                "language": "de",
                "gdelt_source_country": "GM",
            },
        ],
        "search": {
            "keywords": ["home battery"],
            "exclude_keywords": ["stock tip", "sponsored"],
        },
        "relevance_criteria": {
            "include_themes": [
                "Regulation & Subsidies",
                "Competitor Launches & Pricing",
                "M&A & Partnerships",
                "Supply Chain & Tariffs",
            ],
            "exclude_rules": [
                "Generic consumer buying guides or product reviews",
                "Routine daily stock price fluctuations",
            ],
        },
        "sources": {
            "google_news_rss": {"enabled": google},
            "rss_feeds": rss_feeds,
            "gdelt": {
                "enabled": gdelt,
                "max_records_per_query": 75,
                "request_delay_seconds": 0.0,
            },
            "gnews": {"enabled": False},
        },
        "llm": {
            "model": "deepseek-flash",
            "base_url": "https://api.deepseek.com",
            "pass1_thinking": False,
            "pass2_thinking": False,
            "pass1_batch_size": batch_size,
            "max_article_chars": 4000,
            "request_timeout_seconds": 60,
            "max_retries": max_retries,
        },
        "pdf": {
            "output_dir": str(output_dir),
            "filename_pattern": "market_brief_{date}.pdf",
            "target_pages": 2,
            "generate_empty_report": generate_empty_report,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _load_config(path: Path):
    return load_config(path, env_path=Path("/nonexistent/.env"))


def _make_usage(
    *,
    prompt_tokens: int,
    prompt_cache_hit_tokens: int,
    prompt_cache_miss_tokens: int,
    completion_tokens: int,
    reasoning_tokens: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_cache_hit_tokens=prompt_cache_hit_tokens,
        prompt_cache_miss_tokens=prompt_cache_miss_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=prompt_cache_hit_tokens),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
    )


def _make_response(
    content: str,
    *,
    usage: SimpleNamespace | None = None,
    finish_reason: str = "stop",
) -> SimpleNamespace:
    if usage is None:
        usage = _make_usage(
            prompt_tokens=1000,
            prompt_cache_hit_tokens=200,
            prompt_cache_miss_tokens=800,
            completion_tokens=100,
        )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ],
        usage=usage,
    )


class _FakeOpenAI:
    def __init__(self, responder: Callable[[dict[str, Any], int], Any]) -> None:
        self._responder = responder
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._responder(kwargs, len(self.calls))


def _http_error_response(status_code: int) -> httpx.Response:
    request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    return httpx.Response(status_code, request=request)


def _api_status_error(
    cls: type[APIStatusError],
    status_code: int,
    message: str = "simulated error",
) -> APIStatusError:
    return cls(message, response=_http_error_response(status_code), body=None)


def _make_site_handler(
    articles: list[tuple[str, str, datetime]],
    *,
    feed_path: str = "/one.xml",
) -> Callable[[httpx.Request], httpx.Response]:
    feed_items: list[_FeedItem] = []
    titles_by_path: dict[str, str] = {}
    for title, canonical_url, published_at in articles:
        link = f"{canonical_url}?utm_source=rss&fbclid=test"
        feed_items.append(
            _FeedItem(
                title=title,
                link=link,
                published_at=published_at,
                description=f"RSS snippet for {title} with enough context for fallback.",
            )
        )
        titles_by_path[urlsplit(canonical_url).path] = title

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "feeds.example.com" and request.url.path == feed_path:
            return httpx.Response(
                200,
                text=_rss_xml(feed_items),
                headers={"content-type": "application/rss+xml"},
            )
        if request.url.host == "publisher.example":
            title = titles_by_path.get(request.url.path)
            if title is not None:
                return _html_response(title)
        return httpx.Response(404, text="not found")

    return handler


def _recent_article(title: str, slug: str) -> tuple[str, str, datetime]:
    published = datetime.now(UTC) - timedelta(days=1)
    return title, f"https://publisher.example/{slug}", published


def _pass1_results(payload: dict[str, Any], *, relevant: bool = True) -> dict[str, Any]:
    results = []
    for article in payload["articles"]:
        results.append(
            {
                "article_id": article["article_id"],
                "is_relevant": relevant,
                "relevance_score": 4 if relevant else 1,
                "country": "United Kingdom",
                "theme": "Regulation & Subsidies",
                "event_summary": f"Concrete market event: {article['title']}.",
                "reason": "Matches configured market news criteria." if relevant else "Excluded.",
            }
        )
    return {"results": results}


def _grounded_responder(kwargs: dict[str, Any], call_index: int) -> Any:
    system_prompt = kwargs["messages"][0]["content"]
    payload = json.loads(kwargs["messages"][1]["content"])
    if "senior market intelligence analyst" in system_prompt:
        groups: dict[str, list[dict[str, Any]]] = {}
        for article in payload["articles"]:
            groups.setdefault(article["country"], []).append(
                {
                    "headline": article["title"],
                    "theme": article["theme"],
                    "summary": article["event_summary"],
                    "source_article_ids": [article["article_id"]],
                }
            )
        brief = {
            "period_label": payload["period_label"],
            "executive_highlights": ["Grounded executive highlight."],
            "sections": [
                {"group_title": country, "items": items}
                for country, items in groups.items()
            ],
            "watch_items": ["Monitor implementation details next week."],
        }
        usage = _make_usage(
            prompt_tokens=1500,
            prompt_cache_hit_tokens=500,
            prompt_cache_miss_tokens=1000,
            completion_tokens=200,
        )
        return _make_response(json.dumps(brief), usage=usage)

    usage = _make_usage(
        prompt_tokens=1000,
        prompt_cache_hit_tokens=200,
        prompt_cache_miss_tokens=800,
        completion_tokens=100,
    )
    return _make_response(json.dumps(_pass1_results(payload, relevant=True)), usage=usage)


def _irrelevant_responder(kwargs: dict[str, Any], call_index: int) -> Any:
    system_prompt = kwargs["messages"][0]["content"]
    if "senior market intelligence analyst" in system_prompt:
        raise AssertionError("Pass 2 must be skipped when Pass 1 finds 0 relevant articles")
    payload = json.loads(kwargs["messages"][1]["content"])
    usage = _make_usage(
        prompt_tokens=1000,
        prompt_cache_hit_tokens=200,
        prompt_cache_miss_tokens=800,
        completion_tokens=100,
    )
    return _make_response(json.dumps(_pass1_results(payload, relevant=False)), usage=usage)


def _forbid_llm_call(kwargs: dict[str, Any], call_index: int) -> Any:
    raise AssertionError("DeepSeek must not be called in this scenario")


def _happy_handler(request: httpx.Request) -> httpx.Response:
    host = request.url.host
    path = request.url.path

    if host == "feeds.example.com":
        if path == "/good.xml":
            items = [
                _FeedItem(
                    title="Germany approves home battery subsidy",
                    link=(
                        "https://publisher.example/de/home-battery-subsidy"
                        "?utm_source=rss&fbclid=abc"
                    ),
                    published_at=datetime(2026, 12, 18, 9, 0, tzinfo=UTC),
                    description="German cabinet approves a new residential battery grant scheme.",
                ),
                _FeedItem(
                    title="UK confirms home battery VAT relief",
                    link="https://publisher.example/uk/vat-relief?utm_source=rss",
                    published_at=datetime(2026, 12, 17, 10, 0, tzinfo=UTC),
                    description="Treasury confirms zero-rate VAT continues for home batteries.",
                ),
                _FeedItem(
                    title="EU tariff probe targets home battery imports",
                    link="https://paywall.example/eu-tariff-probe?utm_source=rss",
                    published_at=datetime(2026, 12, 18, 14, 0, tzinfo=UTC),
                    description=(
                        "European officials signalled an investigation into imported "
                        "lithium-ion cells used in stationary storage systems."
                    ),
                ),
            ]
            return httpx.Response(
                200,
                text=_rss_xml(items, feed_title="Energy Storage News"),
                headers={"content-type": "application/rss+xml"},
            )
        if path == "/bad.xml":
            return httpx.Response(503, text="feed unavailable")

    if host == "news.google.com":
        if path == "/rss/search":
            gl = (request.url.params.get("gl") or "").lower()
            if gl == "gb":
                items = [
                    _FeedItem(
                        title="Octopus and Tesla expand home battery tariff - Publisher One",
                        link="https://news.google.com/rss/articles/opaque-token-c",
                        published_at=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
                        description="Octopus Energy launched a combined solar and storage tariff.",
                        source_name="Publisher One",
                    ),
                    _FeedItem(
                        title="Old battery story - Publisher One",
                        link="https://news.google.com/rss/articles/old-token",
                        published_at=datetime(2026, 12, 1, 12, 0, tzinfo=UTC),
                        description="Stale story outside the seven day lookback window.",
                        source_name="Publisher One",
                    ),
                    _FeedItem(
                        title="UK confirms home battery VAT relief - Partner Wire",
                        link="https://publisher.example/uk/vat-relief-syndicated",
                        published_at=datetime(2026, 12, 17, 10, 30, tzinfo=UTC),
                        description="Syndicated duplicate of the UK VAT relief headline.",
                        source_name="Partner Wire",
                    ),
                ]
            else:
                items = [
                    _FeedItem(
                        title="Germany approves home battery subsidy - Partner Wire",
                        link=(
                            "https://publisher.example/de/home-battery-subsidy"
                            "?utm_campaign=google&fbclid=dup"
                        ),
                        published_at=datetime(2026, 12, 18, 9, 30, tzinfo=UTC),
                        description="Duplicate URL of the German subsidy story.",
                        source_name="Partner Wire",
                    )
                ]
            return httpx.Response(
                200,
                text=_rss_xml(items, feed_title="Google News"),
                headers={"content-type": "application/rss+xml"},
            )
        if path == "/rss/articles/opaque-token-c":
            return httpx.Response(
                302,
                headers={
                    "Location": (
                        "https://publisher.example/uk/octopus-tariff"
                        "?utm_source=google&gclid=track"
                    )
                },
            )

    if host == "api.gdeltproject.org":
        query = request.url.params.get("query", "")
        if "sourcecountry:UK" in query:
            gdelt_articles = [
                {
                    "url": "https://publisher.example/de/stale-old",
                    "title": "Old stale GDELT item",
                    "seendate": "20261201T120000Z",
                    "domain": "publisher.example",
                },
                {
                    "url": (
                        "https://publisher.example/uk/octopus-tariff"
                        "?utm_medium=gdelt"
                    ),
                    "title": "Octopus and Tesla expand home battery tariff",
                    "seendate": "20261218T120000Z",
                    "domain": "publisher.example",
                },
            ]
        else:
            gdelt_articles = [
                {
                    "url": (
                        "https://publisher.example/de/balcony-solar-permits"
                        "?utm_source=gdelt"
                    ),
                    "title": "Bavaria simplifies balcony solar battery permits",
                    "seendate": "20261219T100000Z",
                    "domain": "publisher.example",
                }
            ]
        return httpx.Response(200, json={"articles": gdelt_articles})

    if host == "publisher.example":
        titles_by_path = {
            "/de/home-battery-subsidy": "Germany approves home battery subsidy",
            "/uk/vat-relief": "UK confirms home battery VAT relief",
            "/uk/octopus-tariff": "Octopus and Tesla expand home battery tariff",
            "/de/balcony-solar-permits": "Bavaria simplifies balcony solar battery permits",
        }
        title = titles_by_path.get(path)
        if title is not None:
            return _html_response(title)

    if host == "paywall.example" and path == "/eu-tariff-probe":
        return httpx.Response(403, text="Forbidden")

    return httpx.Response(404, text="not found")


def _happy_responder(kwargs: dict[str, Any], call_index: int) -> Any:
    system_prompt = kwargs["messages"][0]["content"]
    payload = json.loads(kwargs["messages"][1]["content"])

    if "senior market intelligence analyst" in system_prompt:
        groups: dict[str, list[dict[str, Any]]] = {}
        injected_hallucination = False
        for article in payload["articles"]:
            source_ids = [article["article_id"]]
            if not injected_hallucination:
                source_ids.append("deadbeefcafe")
                injected_hallucination = True
            groups.setdefault(article["country"], []).append(
                {
                    "headline": article["title"],
                    "theme": article["theme"],
                    "summary": article["event_summary"],
                    "source_article_ids": source_ids,
                }
            )
        brief = {
            "period_label": payload["period_label"],
            "executive_highlights": [
                "Germany expands home battery subsidies.",
                "UK retains VAT relief and Octopus launches a storage tariff.",
                "Bavaria simplifies balcony solar battery permitting.",
            ],
            "sections": [
                {"group_title": country, "items": items}
                for country, items in groups.items()
            ],
            "watch_items": ["Monitor implementation details next week."],
        }
        usage = _make_usage(
            prompt_tokens=2000,
            prompt_cache_hit_tokens=1000,
            prompt_cache_miss_tokens=1000,
            completion_tokens=300,
        )
        return _make_response(json.dumps(brief), usage=usage)

    results = []
    for article in payload["articles"]:
        title = article["title"]
        relevant = "EU tariff probe" not in title
        is_germany = "Germany" in title or "Bavaria" in title
        country = "Germany" if is_germany else "United Kingdom"
        theme = (
            "M&A & Partnerships" if "Octopus" in title else "Regulation & Subsidies"
        )
        results.append(
            {
                "article_id": article["article_id"],
                "is_relevant": relevant,
                "relevance_score": 4 if relevant else 1,
                "country": country,
                "theme": theme,
                "event_summary": f"Concrete market event: {title}.",
                "reason": "Matches configured criteria." if relevant else "Excluded.",
            }
        )

    if call_index == 1:
        usage = _make_usage(
            prompt_tokens=1000,
            prompt_cache_hit_tokens=200,
            prompt_cache_miss_tokens=800,
            completion_tokens=100,
        )
    else:
        usage = _make_usage(
            prompt_tokens=1000,
            prompt_cache_hit_tokens=900,
            prompt_cache_miss_tokens=100,
            completion_tokens=80,
        )
    return _make_response(json.dumps({"results": results}), usage=usage)


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _pdf_text(reader: PdfReader) -> str:
    return _normalize_text(" ".join(page.extract_text() or "" for page in reader.pages))


def _pdf_link_uris(reader: PdfReader) -> list[str]:
    uris: list[str] = []
    for page in reader.pages:
        annotations = page.get("/Annots") or []
        for annot_ref in annotations:
            annot = annot_ref.get_object() if hasattr(annot_ref, "get_object") else annot_ref
            if annot.get("/Subtype") != "/Link":
                continue
            action_ref = annot.get("/A")
            if action_ref is None:
                continue
            action = (
                action_ref.get_object() if hasattr(action_ref, "get_object") else action_ref
            )
            uri = action.get("/URI")
            if uri is not None:
                uris.append(str(uri))
    return uris


def _patch_http(monkeypatch: pytest.MonkeyPatch, handler: Callable[..., Any]) -> None:
    def _factory(*args: Any, **kwargs: Any) -> httpx.Client:
        client_kwargs = dict(kwargs)
        client_kwargs.pop("transport", None)
        return REAL_HTTPX_CLIENT(
            transport=httpx.MockTransport(handler),
            **client_kwargs,
        )

    monkeypatch.setattr(httpx, "Client", _factory)


def _patch_openai(monkeypatch: pytest.MonkeyPatch, fake_openai: _FakeOpenAI) -> None:
    monkeypatch.setattr(
        llm_client_module,
        "OpenAI",
        lambda **kwargs: fake_openai,
    )


def test_happy_path_full_e2e_pipeline(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    config_path = _write_config(
        tmp_path / "config.yaml",
        output_dir=tmp_path / "output",
        rss_feeds=[
            {
                "name": "Energy Storage News",
                "url": "https://feeds.example.com/good.xml",
                "country": "GLOBAL",
            },
            {
                "name": "Bad Feed",
                "url": "https://feeds.example.com/bad.xml",
                "country": "GLOBAL",
            },
        ],
        google=True,
        gdelt=True,
        batch_size=3,
    )
    config, secrets = _load_config(config_path)
    log_dir = tmp_path / "logs"
    seen_requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(str(request.url))
        return _happy_handler(request)

    fake_openai = _FakeOpenAI(_happy_responder)
    llm_client = DeepSeekClient(
        config,
        api_key="test-key",
        client=fake_openai,
        sleep_fn=lambda _: None,
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with caplog.at_level(logging.INFO, logger="news_monitor"):
            result = run_pipeline(
                config,
                secrets,
                log_dir=log_dir,
                now_utc=NOW,
                http_client=http_client,
                llm_client=llm_client,
                sleep_fn=lambda _: None,
            )

    assert result.exit_code == 0
    assert result.articles_collected == 8
    assert result.articles_extracted == 5
    assert result.articles_full_text == 4
    assert result.articles_snippet_fallback == 1
    assert result.articles_relevant == 4
    assert result.deduplicated_count == 3
    assert result.pdf_path == tmp_path / "output" / "market_brief_2026-12-20.pdf"
    assert result.pdf_path is not None
    assert result.pdf_path.exists()
    assert any(
        "news.google.com/rss/articles/opaque-token-c" in url for url in seen_requests
    )

    # Two Pass 1 batches + one Pass 2 synthesis call.
    assert len(fake_openai.calls) == 3
    pass1_calls = fake_openai.calls[:2]
    assert pass1_calls[0]["messages"][0]["content"] == pass1_calls[1]["messages"][0]["content"]
    assert len({call["messages"][0]["content"] for call in fake_openai.calls}) == 2
    for call in fake_openai.calls:
        assert call["model"] == "deepseek-flash"
        assert call["response_format"] == {"type": "json_object"}
        assert call["extra_body"] == {"thinking": {"type": "disabled"}}

    # Token usage call records plus summed run_summary.
    token_lines = (log_dir / "token_usage.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in token_lines]
    assert [record["stage"] for record in records] == [
        "pass1_filter",
        "pass1_filter",
        "pass2_synthesis",
        "run_summary",
    ]
    call_records = records[:-1]
    summary = records[-1]
    assert summary["model"] == "deepseek-flash"
    assert summary["api_calls"] == 3
    for key in (
        "prompt_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "total_tokens",
    ):
        assert summary[key] == sum(record[key] for record in call_records)
    assert summary["total_latency_ms"] == sum(
        record["latency_ms"] for record in call_records
    )
    assert summary["estimated_cost_usd_peak"] == pytest.approx(
        sum(record["estimated_cost_usd_peak"] for record in call_records)
    )
    assert summary["estimated_cost_usd_off_peak"] == pytest.approx(
        sum(record["estimated_cost_usd_off_peak"] for record in call_records)
    )
    assert summary["articles_scanned"] == 5
    assert summary["articles_extracted_full"] == 4
    assert summary["articles_snippet_fallback"] == 1
    assert summary["articles_relevant"] == 4

    # Rendered PDF structure, statistics, citation dates, and verified links.
    reader = PdfReader(str(result.pdf_path))
    assert 1 <= len(reader.pages) <= 2
    text = _pdf_text(reader)
    for fragment in (
        "Weekly Market News Brief",
        "Consumer Energy Storage & Home Batteries",
        "13 Dec – 20 Dec 2026",
        "Executive Highlights",
        "United Kingdom",
        "Germany",
        "5 articles scanned",
        "4 relevant events",
        "Page 1 of",
    ):
        assert _normalize_text(fragment) in text

    uris = _pdf_link_uris(reader)
    expected_urls = {
        HAPPY_CANONICAL["germany_subsidy"],
        HAPPY_CANONICAL["uk_vat"],
        HAPPY_CANONICAL["octopus"],
        HAPPY_CANONICAL["bavaria"],
    }
    assert set(uris) == expected_urls
    assert "deadbeefcafe" not in " ".join(uris)
    for key, expected_url in HAPPY_CANONICAL.items():
        if key == "paywall":
            continue
        assert expected_url in uris
        published_at = HAPPY_CITED_DATES[key]
        age = NOW - published_at
        assert timedelta(0) <= age <= timedelta(days=config.monitor.lookback_days)
        date_label = published_at.strftime("%d %b %Y").lstrip("0")
        assert date_label in text
    assert "01 Dec 2026" not in text
    assert "1 Dec 2026" not in text

    # Operational log captured partial feed failure, paywall fallback, and dropped ID.
    log_text = (log_dir / "pipeline.log").read_text(encoding="utf-8")
    assert "ERROR" in log_text
    assert "Failed to fetch RSS feed Bad Feed" in log_text
    assert "WARNING" in log_text
    assert "Article extraction fallback" in log_text
    assert "Dropped hallucinated/unknown article_id" in log_text


def test_dry_run_via_cli_skips_llm_and_pdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    published = datetime.now(UTC) - timedelta(days=2)
    older_published = datetime.now(UTC) - timedelta(days=6)
    articles = [
        (
            "UK confirms home battery VAT relief",
            "https://publisher.example/dry-run-vat",
            published,
        ),
        (
            "Older battery policy update",
            "https://publisher.example/dry-run-old",
            older_published,
        ),
    ]
    _patch_http(monkeypatch, _make_site_handler(articles))

    def _forbidden_openai(**kwargs: Any) -> Any:
        raise AssertionError("OpenAI client must not be constructed during --dry-run")

    monkeypatch.setattr(llm_client_module, "OpenAI", _forbidden_openai)

    config_path = _write_config(
        tmp_path / "config.yaml",
        output_dir=tmp_path / "config_output",
        google=False,
        gdelt=False,
    )
    out_dir = tmp_path / "override_output"
    log_dir = tmp_path / "logs"

    code = main(
        [
            "run",
            "--config",
            str(config_path),
            "--dry-run",
            "--days",
            "5",
            "--output-dir",
            str(out_dir),
            "--log-dir",
            str(log_dir),
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "Dry-run (--dry-run) summary" in captured.out
    assert "candidate articles fetched: 1" in captured.out
    assert "unique extracted articles: 1" in captured.out
    assert "UK confirms home battery VAT relief" in captured.out
    assert "Older battery policy update" not in captured.out
    assert not out_dir.exists() or list(out_dir.glob("*.pdf")) == []
    assert (
        not (tmp_path / "config_output").exists()
        or list((tmp_path / "config_output").glob("*.pdf")) == []
    )
    assert (log_dir / "pipeline.log").exists()
    assert not (log_dir / "token_usage.jsonl").exists()


def test_run_pipeline_dry_run_skips_summary_and_uses_post_fetch_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _write_config(
        tmp_path / "config.yaml",
        output_dir=tmp_path / "output",
        google=False,
        gdelt=False,
    )
    config, _ = _load_config(config_path)
    canonical_url = "https://publisher.example/dedup-target"
    raw_article = RawArticle(
        article_id=compute_article_id(canonical_url),
        title="Deduplicated home battery article",
        url=canonical_url,
        canonical_url=canonical_url,
        source_name="Test Feed",
        adapter="rss",
        published_at=NOW - timedelta(days=1),
        country_hint="GLOBAL",
        snippet="Snippet",
    )
    extracted_article = ExtractedArticle(
        article_id=compute_article_id(canonical_url),
        title="Deduplicated home battery article",
        url=canonical_url,
        canonical_url=canonical_url,
        source_name="Test Feed",
        adapter="rss",
        published_at=NOW - timedelta(days=1),
        country_hint="GLOBAL",
        snippet="Snippet",
        full_text="full text " * 40,
        text_source="trafilatura",
        char_count=400,
    )

    monkeypatch.setattr(
        cli_module,
        "collect_articles",
        lambda *args, **kwargs: (
            [raw_article],
            IngestionStats(articles_by_adapter={"rss": 1}),
        ),
    )
    monkeypatch.setattr(
        cli_module,
        "extract_articles",
        lambda *args, **kwargs: (
            [extracted_article],
            ExtractionStats(
                input_count=2,
                deduped_url_count=1,
                post_fetch_deduped_count=1,
                extracted_full_count=2,
                snippet_fallback_count=1,
            ),
        ),
    )

    log_dir = tmp_path / "logs"
    result = run_pipeline(
        config,
        RuntimeSecrets(deepseek_api_key="test-key"),
        dry_run=True,
        log_dir=log_dir,
        now_utc=NOW,
    )

    assert result.exit_code == 0
    assert result.articles_collected == 1
    assert result.articles_extracted == 1
    assert result.articles_full_text == 1
    assert result.articles_snippet_fallback == 0
    assert result.deduplicated_count == 2
    assert result.run_summary is None
    assert not (log_dir / "token_usage.jsonl").exists()


def test_run_pipeline_direct_missing_key_fails_fast_without_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = _write_config(
        tmp_path / "config.yaml",
        output_dir=tmp_path / "output",
        google=False,
        gdelt=False,
    )
    config, _ = _load_config(config_path)
    log_dir = tmp_path / "logs"

    with pytest.raises(ConfigError, match="DEEPSEEK_API_KEY"):
        run_pipeline(
            config,
            RuntimeSecrets(),
            log_dir=log_dir,
            now_utc=NOW,
        )

    assert not (log_dir / "token_usage.jsonl").exists()


def test_all_sources_zero_articles_renders_empty_pdf(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config_path = _write_config(
        tmp_path / "config.yaml",
        output_dir=tmp_path / "output",
        rss_feeds=[
            {
                "name": "Empty Feed",
                "url": "https://feeds.example.com/empty.xml",
                "country": "GLOBAL",
            }
        ],
        google=False,
        gdelt=False,
    )
    config, _ = _load_config(config_path)
    log_dir = tmp_path / "logs"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "feeds.example.com":
            return httpx.Response(
                200,
                text=_rss_xml([]),
                headers={"content-type": "application/rss+xml"},
            )
        return httpx.Response(404)

    fake_openai = _FakeOpenAI(_forbid_llm_call)
    llm_client = DeepSeekClient(
        config,
        api_key="test-key",
        client=fake_openai,
        sleep_fn=lambda _: None,
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with caplog.at_level(logging.WARNING, logger="news_monitor"):
            result = run_pipeline(
                config,
                RuntimeSecrets(deepseek_api_key="test-key"),
                log_dir=log_dir,
                now_utc=NOW,
                http_client=http_client,
                llm_client=llm_client,
                sleep_fn=lambda _: None,
            )

    assert result.exit_code == 0
    assert fake_openai.calls == []
    assert result.pdf_path == tmp_path / "output" / "market_brief_2026-12-20.pdf"
    assert result.pdf_path is not None
    reader = PdfReader(str(result.pdf_path))
    assert len(reader.pages) == 1
    text = _pdf_text(reader)
    assert "No Material Events Detected" in text
    assert "0 articles scanned" in text
    assert "0 relevant events" in text
    assert any(
        "All news sources returned 0 articles" in record.getMessage()
        and record.levelno == logging.WARNING
        for record in caplog.records
    )
    token_lines = (log_dir / "token_usage.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(token_lines) == 1
    summary = json.loads(token_lines[0])
    assert summary["stage"] == "run_summary"
    assert summary["api_calls"] == 0
    assert summary["articles_scanned"] == 0


def test_pass1_zero_relevant_skips_pass2_and_renders_empty_pdf(tmp_path: Path) -> None:
    articles = [
        (
            "UK confirms home battery VAT relief",
            "https://publisher.example/zero-relevant",
            NOW - timedelta(days=1),
        )
    ]
    config_path = _write_config(
        tmp_path / "config.yaml",
        output_dir=tmp_path / "output",
        google=False,
        gdelt=False,
    )
    config, _ = _load_config(config_path)
    log_dir = tmp_path / "logs"
    fake_openai = _FakeOpenAI(_irrelevant_responder)
    llm_client = DeepSeekClient(
        config,
        api_key="test-key",
        client=fake_openai,
        sleep_fn=lambda _: None,
    )

    with httpx.Client(
        transport=httpx.MockTransport(_make_site_handler(articles))
    ) as http_client:
        result = run_pipeline(
            config,
            RuntimeSecrets(deepseek_api_key="test-key"),
            log_dir=log_dir,
            now_utc=NOW,
            http_client=http_client,
            llm_client=llm_client,
            sleep_fn=lambda _: None,
        )

    assert result.exit_code == 0
    assert len(fake_openai.calls) == 1
    assert result.articles_relevant == 0
    assert result.pdf_path is not None
    reader = PdfReader(str(result.pdf_path))
    assert len(reader.pages) == 1
    text = _pdf_text(reader)
    assert "No Material Events Detected" in text
    assert "1 articles scanned" in text
    assert "0 relevant events" in text
    token_lines = (log_dir / "token_usage.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in token_lines]
    assert [record["stage"] for record in records] == ["pass1_filter", "run_summary"]
    assert records[-1]["api_calls"] == 1
    assert records[-1]["articles_relevant"] == 0


def test_exit_code_1_missing_config_missing_key_and_invalid_days(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    missing_config = tmp_path / "missing.yaml"
    log_dir = tmp_path / "logs_missing"
    code = main(["run", "--config", str(missing_config), "--log-dir", str(log_dir)])
    stderr = capsys.readouterr().err
    assert code == 1
    assert "not found" in stderr.lower()
    assert "CRITICAL" in (log_dir / "pipeline.log").read_text(encoding="utf-8")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("monitor: [unclosed", encoding="utf-8")
    log_dir_bad_yaml = tmp_path / "logs_bad_yaml"
    code = main(["run", "--config", str(bad_yaml), "--log-dir", str(log_dir_bad_yaml)])
    stderr = capsys.readouterr().err
    assert code == 1
    assert "Invalid YAML" in stderr
    assert "CRITICAL" in (log_dir_bad_yaml / "pipeline.log").read_text(encoding="utf-8")

    config_path = _write_config(
        tmp_path / "config.yaml",
        output_dir=tmp_path / "output",
        google=False,
        gdelt=False,
    )

    log_dir_key = tmp_path / "logs_key"
    code = main(["run", "--config", str(config_path), "--log-dir", str(log_dir_key)])
    stderr = capsys.readouterr().err
    assert code == 1
    assert "DEEPSEEK_API_KEY" in stderr
    assert "CRITICAL" in (log_dir_key / "pipeline.log").read_text(encoding="utf-8")

    log_dir_days = tmp_path / "logs_days"
    code = main(
        [
            "run",
            "--config",
            str(config_path),
            "--dry-run",
            "--days",
            "0",
            "--log-dir",
            str(log_dir_days),
        ]
    )
    stderr = capsys.readouterr().err
    assert code == 1
    assert "--days" in stderr
    assert "CRITICAL" in (log_dir_days / "pipeline.log").read_text(encoding="utf-8")

    for invalid_days in ("-1", "abc", "1.5"):
        log_dir_invalid = tmp_path / f"logs_days_{invalid_days.replace('.', '_')}"
        code = main(
            [
                "run",
                "--config",
                str(config_path),
                "--dry-run",
                "--days",
                invalid_days,
                "--log-dir",
                str(log_dir_invalid),
            ]
        )
        stderr = capsys.readouterr().err
        assert code == 1
        assert "--days" in stderr
        assert "CRITICAL" in (log_dir_invalid / "pipeline.log").read_text(encoding="utf-8")

    log_dir_empty_output = tmp_path / "logs_empty_output"
    code = main(
        [
            "run",
            "--config",
            str(config_path),
            "--dry-run",
            "--output-dir",
            "",
            "--log-dir",
            str(log_dir_empty_output),
        ]
    )
    stderr = capsys.readouterr().err
    assert code == 1
    assert "output-dir" in stderr
    assert "CRITICAL" in (log_dir_empty_output / "pipeline.log").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("status_code", "error_cls"),
    [
        (401, AuthenticationError),
        (402, APIStatusError),
    ],
)
def test_exit_code_2_auth_and_balance_fail_immediately_with_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status_code: int,
    error_cls: type[APIStatusError],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    articles = [
        _recent_article("UK confirms home battery VAT relief", "auth-a"),
        _recent_article("Germany approves home battery subsidy", "auth-b"),
    ]
    _patch_http(monkeypatch, _make_site_handler(articles))

    def responder(kwargs: dict[str, Any], call_index: int) -> Any:
        system_prompt = kwargs["messages"][0]["content"]
        if "senior market intelligence analyst" in system_prompt:
            raise AssertionError("Pass 2 must not run after an auth/balance failure")
        if call_index == 1:
            payload = json.loads(kwargs["messages"][1]["content"])
            usage = _make_usage(
                prompt_tokens=1000,
                prompt_cache_hit_tokens=200,
                prompt_cache_miss_tokens=800,
                completion_tokens=100,
            )
            return _make_response(
                json.dumps(_pass1_results(payload, relevant=True)),
                usage=usage,
            )
        message = "bad key" if status_code == 401 else "insufficient balance"
        raise _api_status_error(error_cls, status_code, message)

    fake_openai = _FakeOpenAI(responder)
    _patch_openai(monkeypatch, fake_openai)

    config_path = _write_config(
        tmp_path / "config.yaml",
        output_dir=tmp_path / "output",
        google=False,
        gdelt=False,
        batch_size=1,
        max_retries=3,
    )
    log_dir = tmp_path / "logs"
    out_dir = tmp_path / "output"

    code = main(
        [
            "run",
            "--config",
            str(config_path),
            "--output-dir",
            str(out_dir),
            "--log-dir",
            str(log_dir),
        ]
    )
    capsys.readouterr()

    assert code == 2
    assert len(fake_openai.calls) == 2
    assert not out_dir.exists() or list(out_dir.glob("*.pdf")) == []
    token_lines = (log_dir / "token_usage.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in token_lines]
    assert records[-1]["stage"] == "run_summary"
    assert records[-1]["api_calls"] == 1
    assert records[0]["stage"] == "pass1_filter"


@pytest.mark.parametrize("failure_mode", ["malformed", "http_500"])
def test_exit_code_1_pass2_fatal_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure_mode: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    articles = [_recent_article("UK confirms home battery VAT relief", "pass2-fatal")]
    _patch_http(monkeypatch, _make_site_handler(articles))

    def responder(kwargs: dict[str, Any], call_index: int) -> Any:
        system_prompt = kwargs["messages"][0]["content"]
        if "senior market intelligence analyst" in system_prompt:
            if failure_mode == "malformed":
                usage = _make_usage(
                    prompt_tokens=1000,
                    prompt_cache_hit_tokens=200,
                    prompt_cache_miss_tokens=800,
                    completion_tokens=50,
                )
                return _make_response("{not valid json", usage=usage)
            raise _api_status_error(InternalServerError, 500, "server error")
        payload = json.loads(kwargs["messages"][1]["content"])
        usage = _make_usage(
            prompt_tokens=1000,
            prompt_cache_hit_tokens=200,
            prompt_cache_miss_tokens=800,
            completion_tokens=100,
        )
        return _make_response(json.dumps(_pass1_results(payload, relevant=True)), usage=usage)

    fake_openai = _FakeOpenAI(responder)
    _patch_openai(monkeypatch, fake_openai)

    config_path = _write_config(
        tmp_path / "config.yaml",
        output_dir=tmp_path / "output",
        google=False,
        gdelt=False,
        max_retries=0 if failure_mode == "http_500" else 3,
    )
    log_dir = tmp_path / "logs"

    code = main(
        [
            "run",
            "--config",
            str(config_path),
            "--log-dir",
            str(log_dir),
        ]
    )
    capsys.readouterr()

    assert code == 1
    expected_calls = 3 if failure_mode == "malformed" else 2
    assert len(fake_openai.calls) == expected_calls
    token_lines = (log_dir / "token_usage.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in token_lines]
    assert records[-1]["stage"] == "run_summary"


def test_exit_code_3_pdf_write_failure_writes_fallback_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    articles = [_recent_article("UK confirms home battery VAT relief", "pdf-failure")]
    _patch_http(monkeypatch, _make_site_handler(articles))

    fake_openai = _FakeOpenAI(_grounded_responder)
    _patch_openai(monkeypatch, fake_openai)

    class _FailingHtml:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def write_pdf(self, target_path: str) -> None:
            raise PermissionError("simulated PDF write failure")

    monkeypatch.setattr(renderer_module, "HTML", _FailingHtml)

    config_path = _write_config(
        tmp_path / "config.yaml",
        output_dir=tmp_path / "output",
        google=False,
        gdelt=False,
    )
    log_dir = tmp_path / "logs"
    out_dir = tmp_path / "output"

    code = main(
        [
            "run",
            "--config",
            str(config_path),
            "--output-dir",
            str(out_dir),
            "--log-dir",
            str(log_dir),
        ]
    )
    capsys.readouterr()

    assert code == 3
    fallback_files = list(out_dir.glob("*_fallback.json"))
    assert len(fallback_files) == 1
    fallback_data = json.loads(fallback_files[0].read_text(encoding="utf-8"))
    assert fallback_data["report_title"] == "Weekly Market News Brief"
    assert list(out_dir.glob("*.pdf")) == []
    assert "CRITICAL" in (log_dir / "pipeline.log").read_text(encoding="utf-8")
    token_lines = (log_dir / "token_usage.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in token_lines]
    assert records[-1]["stage"] == "run_summary"
    assert records[-1]["api_calls"] == 2


def test_subprocess_help_smoke_checks() -> None:
    help_commands = (
        [sys.executable, "-m", "news_monitor", "--help"],
        [sys.executable, "-m", "news_monitor", "run", "--help"],
    )
    for command in help_commands:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout.lower()

    run_help = subprocess.run(
        [sys.executable, "-m", "news_monitor", "run", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    for option in ("--config", "--days", "--output-dir", "--dry-run", "--log-dir"):
        assert option in run_help.stdout
