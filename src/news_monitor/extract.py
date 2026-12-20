"""Stage 2 URL resolution, deduplication, and full-text extraction."""

from __future__ import annotations

import base64
import binascii
import logging
import re
import threading
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

import httpx
import trafilatura

from news_monitor.config import AppConfig
from news_monitor.ingest import DEFAULT_USER_AGENT, strip_html_tags
from news_monitor.models import ExtractedArticle, RawArticle, compute_article_id

logger = logging.getLogger(__name__)

MIN_EXTRACTED_CHARS = 200
REDIRECT_TIMEOUT_SECONDS = 15.0
TITLE_SIMILARITY_THRESHOLD = 0.90

TRACKING_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "ref",
        "ref_src",
        "ref_url",
        "igshid",
        "oc",
        "ved",
        "usg",
        "si",
    }
)

SHORTENER_HOSTS = frozenset(
    {
        "bit.ly",
        "buff.ly",
        "cutt.ly",
        "goo.gl",
        "is.gd",
        "lnkd.in",
        "ow.ly",
        "rb.gy",
        "rebrand.ly",
        "shorturl.at",
        "t.co",
        "tinyurl.com",
        "trib.al",
        "v.gd",
        "amzn.to",
        "bloom.bg",
        "on.ft.com",
        "reut.rs",
        "apne.ws",
        "cnb.cx",
        "wapo.st",
        "nyti.ms",
        "bbc.in",
    }
)

_ADAPTER_PRIORITY = {
    "rss": 0,
    "gdelt": 0,
    "gnews": 0,
    "google_news_rss": 1,
}

_EMBEDDED_URL_RE = re.compile(rb"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+")
_GENERIC_TITLE_SUFFIX_RE = re.compile(
    r"^(.*)\s+[-|\u2013\u2014]\s+([^-|\u2013\u2014]+)$"
)
_PUBLISHER_CONNECTORS = frozenset({"of", "the", "and", "for", "de", "la", "le", "du", "&"})


@dataclass
class ExtractionStats:
    """Counters describing the outcome of a Stage 2 extraction run."""

    input_count: int = 0
    deduped_url_count: int = 0
    deduped_title_count: int = 0
    capped_count: int = 0
    extracted_full_count: int = 0
    snippet_fallback_count: int = 0
    post_fetch_deduped_count: int = 0


def _normalize_host(netloc: str, scheme: str) -> str:
    """Return a netloc with lowercase hostname and default port removed."""
    if not netloc:
        return netloc

    userinfo = ""
    host_port = netloc
    if "@" in netloc:
        userinfo, host_port = netloc.rsplit("@", 1)
        userinfo += "@"

    if host_port.startswith("["):
        # IPv6 literal, e.g. [::1]:443
        closing = host_port.find("]")
        if closing == -1:
            host = host_port.lower()
            port_text = ""
        else:
            host = host_port[: closing + 1].lower()
            remainder = host_port[closing + 1 :]
            port_text = remainder[1:] if remainder.startswith(":") else ""
    else:
        if ":" in host_port:
            host, port_text = host_port.rsplit(":", 1)
        else:
            host, port_text = host_port, ""
        host = host.lower()

    port: int | None = None
    if port_text:
        try:
            port = int(port_text)
        except ValueError:
            return f"{userinfo}{host}:{port_text}"

    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        return userinfo + host
    if port is not None:
        return f"{userinfo}{host}:{port}"
    return userinfo + host


def normalize_url(url: str) -> str:
    """Normalize a URL, strip tracking parameters, and canonicalize ordering."""
    raw = (url or "").strip()
    if not raw:
        return ""

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    netloc = _normalize_host(parts.netloc, scheme)

    path = parts.path or ""
    if path not in ("", "/"):
        path = path.rstrip("/") or "/"

    filtered_params: list[tuple[str, str]] = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        normalized_key = key.lower()
        if normalized_key.startswith("utm_") or normalized_key in TRACKING_PARAMS:
            continue
        filtered_params.append((key, value))
    filtered_params.sort(key=lambda item: (item[0], item[1]))
    query = urlencode(filtered_params, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ""))


def _decode_google_news_url(url: str) -> str | None:
    """Best-effort local decoding of legacy Google News base64 article links."""
    parts = urlsplit(url)
    path = parts.path
    marker = "/articles/"
    if marker not in path:
        return None
    token = path.split(marker, 1)[1]
    token = unquote(token.split("/", 1)[0]).strip()
    if not token:
        return None
    if token.startswith(("http://", "https://")):
        return token

    padded = token + "=" * (-len(token) % 4)
    candidates: list[bytes] = []
    for decoder in (base64.urlsafe_b64decode, base64.b64decode):
        try:
            candidates.append(decoder(padded))
        except (binascii.Error, ValueError):
            continue

    for decoded in candidates:
        match = _EMBEDDED_URL_RE.search(decoded)
        if match:
            candidate = match.group(0).decode("utf-8", errors="ignore")
            if candidate.startswith(("http://", "https://")):
                return candidate
    return None


def _is_google_news_wrapper(url: str) -> bool:
    parts = urlsplit(url)
    hostname = (parts.hostname or "").lower()
    if hostname != "news.google.com":
        return False
    path = parts.path or ""
    return path.startswith("/rss/articles/") or path.startswith("/articles/")


def _is_redirect_candidate(url: str) -> bool:
    parts = urlsplit(url)
    hostname = (parts.hostname or "").lower()
    if _is_google_news_wrapper(url):
        return True
    if hostname in SHORTENER_HOSTS:
        return True
    if hostname.startswith("redirect."):
        return True
    return "/redirect" in (parts.path or "").lower()


def _is_unusable_redirect_host(hostname: str | None) -> bool:
    """Return True for Google News wrappers and consent/cookie-wall hosts."""
    host = (hostname or "").lower().rstrip(".")
    if not host:
        return True
    if host == "news.google.com" or host.startswith("news.google."):
        return True
    return host == "consent.youtube.com" or host.startswith("consent.google.")


def _is_valid_http_url(url: str) -> bool:
    parts = urlsplit(url)
    hostname = (parts.hostname or "").lower()
    return parts.scheme in ("http", "https") and bool(hostname)


def _accept_redirect_destination(original_url: str, final_url: str) -> bool:
    if not _is_valid_http_url(final_url):
        return False
    final_host = (urlsplit(final_url).hostname or "").lower()
    if _is_unusable_redirect_host(final_host):
        return False
    original_host = (urlsplit(original_url).hostname or "").lower()
    if final_host == original_host and (
        original_host in SHORTENER_HOSTS
        or original_host.startswith("redirect.")
        or _is_unusable_redirect_host(original_host)
    ):
        return False
    return True


def resolve_article_url(
    url: str,
    client: httpx.Client,
    *,
    timeout_seconds: float = REDIRECT_TIMEOUT_SECONDS,
) -> str:
    """Resolve Google News/shortener redirects, falling back to the normalized URL."""
    raw = (url or "").strip()
    if not raw:
        return ""
    if raw.startswith("//"):
        raw = f"https:{raw}"
    normalized_original = normalize_url(raw)

    if _is_google_news_wrapper(raw):
        decoded = _decode_google_news_url(raw)
        if decoded:
            return normalize_url(decoded)

    if not _is_redirect_candidate(raw):
        return normalized_original

    try:
        with client.stream(
            "GET",
            raw,
            follow_redirects=True,
            timeout=timeout_seconds,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        ) as response:
            status_code = response.status_code
            final_url = str(response.url)
            history = list(response.history)
    except Exception as exc:  # noqa: BLE001 - redirect failure must never abort ingestion
        logger.debug("Redirect resolution failed for %s: %s", raw, exc)
        return normalized_original

    accepted_status = 200 <= status_code < 300
    if not accepted_status and history and status_code in {401, 403, 451}:
        accepted_status = True
    if not accepted_status:
        logger.debug("Redirect resolution HTTP %d for %s", status_code, raw)
        return normalized_original

    if not final_url:
        return normalized_original
    final_normalized = normalize_url(final_url)
    if not _accept_redirect_destination(raw, final_normalized):
        return normalized_original
    return final_normalized


def _looks_like_publisher_suffix(suffix: str) -> bool:
    words = suffix.split()
    if not words or len(words) > 5 or len(suffix) > 40:
        return False
    for index, word in enumerate(words):
        cleaned = word.strip("\"'()[]")
        if not cleaned:
            return False
        if index > 0 and cleaned.lower() in _PUBLISHER_CONNECTORS:
            continue
        first = cleaned[0]
        if not (first.isupper() or first.isdigit()):
            return False
    return True


def normalize_title(title: str, source_name: str | None = None) -> str:
    """Normalize a headline for near-duplicate comparison."""
    text = strip_html_tags(title)
    stripped_source_suffix = False
    if source_name:
        suffix = re.escape(source_name.strip())
        if suffix:
            updated, count = re.subn(
                rf"\s+[-|\u2013\u2014]\s+{suffix}\s*$",
                "",
                text,
                flags=re.IGNORECASE,
            )
            if count and updated.strip():
                text = updated
                stripped_source_suffix = True

    if not stripped_source_suffix:
        match = _GENERIC_TITLE_SUFFIX_RE.match(text)
        if match:
            prefix, suffix_text = match.group(1).strip(), match.group(2).strip()
            prefix_words = prefix.split()
            if (
                len(prefix_words) >= 2
                and len(prefix) >= 8
                and _looks_like_publisher_suffix(suffix_text)
            ):
                text = prefix

    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _preference_key(article: RawArticle) -> tuple[object, ...]:
    snippet = (article.snippet or "").strip()
    return (
        _ADAPTER_PRIORITY.get(article.adapter, 0),
        article.published_at,
        -len(snippet),
        article.canonical_url or article.url,
        article.title,
    )


def _dedupe_by_canonical_url(
    articles: list[RawArticle],
) -> tuple[list[RawArticle], int]:
    groups: dict[str, list[RawArticle]] = {}
    for article in articles:
        key = article.canonical_url or normalize_url(article.url)
        groups.setdefault(key, []).append(article)

    winners = [min(group, key=_preference_key) for group in groups.values()]
    return winners, len(articles) - len(winners)


def _dedupe_by_title(articles: list[RawArticle]) -> tuple[list[RawArticle], int]:
    ordered = sorted(articles, key=_preference_key)
    kept: list[RawArticle] = []
    kept_titles: list[str] = []

    for article in ordered:
        title_key = normalize_title(article.title, article.source_name)
        is_duplicate = False
        if title_key:
            for existing in kept_titles:
                if not existing:
                    continue
                ratio = SequenceMatcher(None, title_key, existing).ratio()
                if ratio > TITLE_SIMILARITY_THRESHOLD:
                    is_duplicate = True
                    break
        if is_duplicate:
            continue
        kept.append(article)
        kept_titles.append(title_key)

    return kept, len(articles) - len(kept)


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip()


def _is_text_content_type(content_type: str | None) -> bool:
    if not content_type:
        return True
    media_type = content_type.split(";", 1)[0].strip().lower()
    if not media_type:
        return True
    if media_type.startswith("text/"):
        return True
    return media_type in {
        "application/xhtml+xml",
        "application/xml",
        "application/rss+xml",
        "application/atom+xml",
    }


def _default_extractor(html: str, url: str) -> str | None:
    return trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        favor_precision=True,
    )


def _build_extracted_article(
    article: RawArticle,
    *,
    final_url: str,
    full_text: str,
    text_source: Literal["trafilatura", "snippet_fallback"],
    max_chars: int,
) -> ExtractedArticle:
    truncated = _truncate_text(full_text.strip(), max_chars)
    canonical_url = final_url or article.canonical_url or normalize_url(article.url)
    payload = article.model_dump(exclude={"article_id", "canonical_url"})
    return ExtractedArticle(
        **payload,
        canonical_url=canonical_url,
        article_id=compute_article_id(canonical_url),
        full_text=truncated,
        text_source=text_source,
        char_count=len(truncated),
    )


def _fallback_text(article: RawArticle) -> str:
    snippet = strip_html_tags(article.snippet)
    if snippet:
        return snippet
    title = strip_html_tags(article.title)
    return title or article.title


def _extract_single(
    article: RawArticle,
    *,
    client: httpx.Client,
    timeout_seconds: float,
    extractor_fn: Callable[[str, str], str | None],
    max_chars: int,
) -> tuple[ExtractedArticle, bool]:
    target_url = article.canonical_url or normalize_url(article.url)
    final_url = target_url
    fallback_reason: str | None = None
    extracted_text: str | None = None

    try:
        response = client.get(
            target_url,
            follow_redirects=True,
            timeout=timeout_seconds,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        response_final = (
            normalize_url(str(response.url)) if str(response.url) else target_url
        ) or target_url
        response_host = (urlsplit(response_final).hostname or "").lower()
        status_code = response.status_code
        history = list(response.history)

        if _is_unusable_redirect_host(response_host):
            fallback_reason = (
                f"redirected to consent/wrapper host {response_host}: {response_final}"
            )
        elif not (200 <= status_code < 300):
            if (
                status_code in {401, 403, 451}
                and history
                and _is_redirect_candidate(target_url)
                and _accept_redirect_destination(target_url, response_final)
            ):
                final_url = response_final
            fallback_reason = f"HTTP {status_code}"
        elif not _is_valid_http_url(response_final):
            fallback_reason = f"invalid redirect destination: {response_final}"
        else:
            final_url = response_final
            if not _is_text_content_type(response.headers.get("content-type")):
                fallback_reason = (
                    f"unsupported content type: {response.headers.get('content-type')}"
                )
            else:
                try:
                    extracted_text = extractor_fn(response.text, final_url)
                except Exception as exc:  # noqa: BLE001 - extraction failures fall back
                    fallback_reason = f"extractor error: {exc}"
                else:
                    cleaned = (extracted_text or "").strip()
                    if len(cleaned) < MIN_EXTRACTED_CHARS:
                        fallback_reason = (
                            f"extracted text too short ({len(cleaned)} chars "
                            f"< {MIN_EXTRACTED_CHARS})"
                        )
                    else:
                        extracted_text = cleaned
    except httpx.TimeoutException as exc:
        fallback_reason = f"timeout: {exc}"
    except Exception as exc:  # noqa: BLE001 - download failures fall back gracefully
        fallback_reason = f"download error: {exc}"

    if fallback_reason is not None:
        fallback_article = _build_extracted_article(
            article,
            final_url=final_url,
            full_text=_fallback_text(article),
            text_source="snippet_fallback",
            max_chars=max_chars,
        )
        logger.warning(
            "Article extraction fallback for article_id=%s url=%s: %s",
            fallback_article.article_id,
            final_url,
            fallback_reason,
        )
        return fallback_article, False

    full_article = _build_extracted_article(
        article,
        final_url=final_url,
        full_text=extracted_text or "",
        text_source="trafilatura",
        max_chars=max_chars,
    )
    return full_article, True


def _post_fetch_preference_key(article: ExtractedArticle) -> tuple[object, ...]:
    return (
        0 if article.text_source == "trafilatura" else 1,
        _preference_key(article),
        -article.char_count,
    )


def _dedupe_post_fetch(
    articles: list[ExtractedArticle],
) -> tuple[list[ExtractedArticle], int]:
    best_by_url: dict[str, ExtractedArticle] = {}
    order: list[str] = []
    duplicates = 0

    for article in articles:
        key = article.canonical_url or normalize_url(article.url)
        existing = best_by_url.get(key)
        if existing is None:
            best_by_url[key] = article
            order.append(key)
            continue
        duplicates += 1
        if _post_fetch_preference_key(article) < _post_fetch_preference_key(existing):
            best_by_url[key] = article

    return [best_by_url[key] for key in order], duplicates


def extract_articles(
    articles: list[RawArticle],
    config: AppConfig,
    *,
    max_workers: int = 5,
    timeout_seconds: float = 15.0,
    http_client: httpx.Client | None = None,
    extractor_fn: Callable[[str, str], str | None] | None = None,
) -> tuple[list[ExtractedArticle], ExtractionStats]:
    """Resolve, deduplicate, fetch, and extract a batch of raw articles."""
    stats = ExtractionStats(input_count=len(articles))
    if not articles:
        return [], stats

    extractor = extractor_fn or _default_extractor
    owns_client = http_client is None
    created_clients: list[httpx.Client] = []
    clients_lock = threading.Lock()
    thread_local = threading.local()

    def _get_client() -> httpx.Client:
        if http_client is not None:
            return http_client
        local_client = getattr(thread_local, "client", None)
        if local_client is None:
            local_client = httpx.Client(
                timeout=timeout_seconds,
                follow_redirects=True,
                headers={"User-Agent": DEFAULT_USER_AGENT},
            )
            thread_local.client = local_client
            with clients_lock:
                created_clients.append(local_client)
        return local_client

    try:
        worker_count = max(1, int(max_workers))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:

            def _resolve_for(article: RawArticle) -> RawArticle:
                source_url = article.canonical_url or article.url
                resolved = resolve_article_url(
                    source_url,
                    _get_client(),
                    timeout_seconds=timeout_seconds,
                )
                return article.model_copy(
                    update={
                        "canonical_url": resolved,
                        "article_id": compute_article_id(resolved),
                    }
                )

            normalized_articles = list(executor.map(_resolve_for, articles))

            url_deduped, url_removed = _dedupe_by_canonical_url(normalized_articles)
            stats.deduped_url_count = url_removed

            title_deduped, title_removed = _dedupe_by_title(url_deduped)
            stats.deduped_title_count = title_removed

            ordered = sorted(title_deduped, key=_preference_key)
            newest_first = sorted(
                ordered,
                key=lambda item: item.published_at,
                reverse=True,
            )
            cap = config.monitor.max_articles_to_extract
            capped = newest_first[:cap]
            stats.capped_count = len(newest_first) - len(capped)

            if not capped:
                return [], stats

            max_chars = config.llm.max_article_chars

            def _run(article: RawArticle) -> tuple[ExtractedArticle, bool]:
                return _extract_single(
                    article,
                    client=_get_client(),
                    timeout_seconds=timeout_seconds,
                    extractor_fn=extractor,
                    max_chars=max_chars,
                )

            outcomes = list(executor.map(_run, capped))

        extracted = [article for article, _ in outcomes]
        stats.extracted_full_count = sum(1 for _, ok in outcomes if ok)
        stats.snippet_fallback_count = sum(1 for _, ok in outcomes if not ok)

        final_articles, post_fetch_removed = _dedupe_post_fetch(extracted)
        stats.post_fetch_deduped_count = post_fetch_removed
        return final_articles, stats
    finally:
        if owns_client:
            with clients_lock:
                clients_to_close = list(created_clients)
            for owned_client in clients_to_close:
                owned_client.close()


__all__ = [
    "ExtractionStats",
    "MIN_EXTRACTED_CHARS",
    "extract_articles",
    "normalize_title",
    "normalize_url",
    "resolve_article_url",
]
