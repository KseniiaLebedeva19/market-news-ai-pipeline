"""Shared data models, exceptions, and constants for the news monitor pipeline."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

EXIT_OK = 0
EXIT_CONFIG_ERROR = 1
EXIT_PIPELINE_ERROR = 1
EXIT_LLM_AUTH_OR_BALANCE = 2
EXIT_PDF_WRITE_ERROR = 3


class NewsMonitorError(Exception):
    """Base exception for all news monitor failures."""

    exit_code: int = EXIT_PIPELINE_ERROR

    def __init__(self, message: str, exit_code: int | None = None) -> None:
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


class ConfigError(NewsMonitorError):
    """Raised when configuration is missing or invalid."""

    exit_code = EXIT_CONFIG_ERROR


class LlmAuthOrBalanceError(NewsMonitorError):
    """Raised on DeepSeek authentication or insufficient-balance errors."""

    exit_code = EXIT_LLM_AUTH_OR_BALANCE


class LlmFatalError(NewsMonitorError):
    """Raised on non-recoverable LLM failures."""

    exit_code = EXIT_PIPELINE_ERROR


class LlmTransientError(LlmFatalError):
    """Raised when retryable LLM failures exhaust the retry budget."""


class LlmResponseValidationError(LlmFatalError):
    """Raised when an LLM response remains invalid after a single retry."""


class PdfWriteError(NewsMonitorError):
    """Raised when PDF rendering or writing fails."""

    exit_code = EXIT_PDF_WRITE_ERROR


def compute_article_id(url: str) -> str:
    """Return the first 12 hex characters of SHA-256(url)."""

    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]


_MONTH_ABBREVIATIONS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def format_date_label(dt: datetime) -> str:
    """Format a datetime as ``DD MMM YYYY`` (for example ``18 Dec 2026``)."""

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    else:
        dt = dt.astimezone(UTC)
    return f"{dt.day:02d} {_MONTH_ABBREVIATIONS[dt.month - 1]} {dt.year:04d}"


class RawArticle(BaseModel):
    """Normalized article produced by Stage 1 ingestion adapters."""

    article_id: str
    title: str
    url: str
    canonical_url: str | None = None
    source_name: str
    adapter: Literal["rss", "google_news_rss", "gdelt", "gnews"]
    published_at: datetime
    country_hint: str
    snippet: str = ""

    @field_validator("published_at")
    @classmethod
    def normalize_published_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class ExtractedArticle(RawArticle):
    """Raw article enriched with extracted body text."""

    full_text: str
    text_source: Literal["trafilatura", "snippet_fallback"]
    char_count: int = Field(ge=0)


class Pass1ArticleResult(BaseModel):
    """Per-article classification returned by LLM Pass 1."""

    article_id: str
    is_relevant: bool
    relevance_score: int = Field(ge=1, le=5)
    country: str
    theme: str
    event_summary: str
    reason: str


class Pass1BatchResponse(BaseModel):
    """Structured response from one LLM Pass 1 batch call."""

    results: list[Pass1ArticleResult]


class FilteredArticle(BaseModel):
    """Extracted article coupled with its Pass 1 relevance classification."""

    article: ExtractedArticle
    relevance_score: int = Field(ge=1, le=5)
    country: str
    theme: str
    event_summary: str
    reason: str

    @property
    def article_id(self) -> str:
        return self.article.article_id

    @property
    def effective_url(self) -> str:
        return self.article.canonical_url or self.article.url

    @property
    def title(self) -> str:
        return self.article.title

    @property
    def source_name(self) -> str:
        return self.article.source_name

    @property
    def published_at(self) -> datetime:
        return self.article.published_at


class BriefItem(BaseModel):
    """Item in an executive brief before citations are resolved."""

    headline: str
    theme: str
    summary: str
    source_article_ids: list[str]


class BriefSection(BaseModel):
    """Grouped section of brief items produced by LLM Pass 2."""

    group_title: str
    items: list[BriefItem]


class ExecutiveBrief(BaseModel):
    """Structured executive brief returned by LLM Pass 2."""

    period_label: str
    executive_highlights: list[str]
    sections: list[BriefSection]
    watch_items: list[str] = Field(default_factory=list)


class ResolvedCitation(BaseModel):
    """Deterministically resolved source citation."""

    article_id: str
    source_name: str
    url: str
    published_at: datetime
    date_label: str


class ResolvedBriefItem(BaseModel):
    """Brief item with verified citations."""

    headline: str
    theme: str
    summary: str
    citations: list[ResolvedCitation]


class ResolvedBriefSection(BaseModel):
    """Brief section with verified citations."""

    group_title: str
    items: list[ResolvedBriefItem]


class RenderedBrief(BaseModel):
    """Complete deterministic brief payload handed to the PDF renderer."""

    report_title: str
    product_category: str
    countries: list[str]
    period_label: str
    generated_at: datetime
    group_by: str
    is_empty: bool = False
    executive_highlights: list[str]
    sections: list[ResolvedBriefSection]
    watch_items: list[str]
    articles_scanned: int
    relevant_events: int


class TokenUsageRecord(BaseModel):
    """Metrics for a single DeepSeek API call."""

    timestamp: str
    run_id: str
    stage: Literal["pass1_filter", "pass2_synthesis"]
    batch_index: int | None = None
    model: str
    thinking_enabled: bool
    prompt_tokens: int = Field(ge=0)
    prompt_cache_hit_tokens: int = Field(ge=0)
    prompt_cache_miss_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    latency_ms: int = Field(ge=0)
    estimated_cost_usd_peak: float = Field(ge=0.0)
    estimated_cost_usd_off_peak: float = Field(ge=0.0)


class RunSummaryRecord(BaseModel):
    """Aggregated token and cost metrics for a complete pipeline run."""

    timestamp: str
    run_id: str
    stage: Literal["run_summary"] = "run_summary"
    model: str
    api_calls: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    prompt_cache_hit_tokens: int = Field(ge=0)
    prompt_cache_miss_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    total_latency_ms: int = Field(ge=0)
    estimated_cost_usd_peak: float = Field(ge=0.0)
    estimated_cost_usd_off_peak: float = Field(ge=0.0)
    articles_scanned: int = Field(default=0, ge=0)
    articles_extracted_full: int = Field(default=0, ge=0)
    articles_snippet_fallback: int = Field(default=0, ge=0)
    articles_relevant: int = Field(default=0, ge=0)
