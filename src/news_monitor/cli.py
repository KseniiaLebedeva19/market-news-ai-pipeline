"""CLI entry point and five-stage pipeline orchestration."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from news_monitor.config import AppConfig, RuntimeSecrets, load_config
from news_monitor.extract import ExtractionStats, extract_articles
from news_monitor.ingest import IngestionStats, collect_articles, normalize_utc
from news_monitor.llm.client import DeepSeekClient
from news_monitor.llm.filter_pass import FilterPassStats, run_filter_pass
from news_monitor.llm.summary_pass import build_empty_brief, run_summary_pass
from news_monitor.logging_utils import TokenUsageLogger, setup_logging
from news_monitor.models import (
    EXIT_CONFIG_ERROR,
    EXIT_LLM_AUTH_OR_BALANCE,
    EXIT_OK,
    EXIT_PDF_WRITE_ERROR,
    EXIT_PIPELINE_ERROR,
    ConfigError,
    LlmAuthOrBalanceError,
    LlmFatalError,
    NewsMonitorError,
    PdfWriteError,
    RenderedBrief,
    RunSummaryRecord,
)
from news_monitor.pdf.renderer import render_brief_pdf

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Outcome and counters for one pipeline execution."""

    exit_code: int = EXIT_OK
    dry_run: bool = False
    articles_collected: int = 0
    articles_extracted: int = 0
    articles_full_text: int = 0
    articles_snippet_fallback: int = 0
    articles_relevant: int = 0
    deduplicated_count: int = 0
    brief: RenderedBrief | None = None
    pdf_path: Path | None = None
    ingestion_stats: IngestionStats | None = None
    extraction_stats: ExtractionStats | None = None
    filter_stats: FilterPassStats | None = None
    run_summary: RunSummaryRecord | None = None

    @property
    def articles_scanned(self) -> int:
        return self.articles_extracted

    @property
    def candidate_count(self) -> int:
        return self.articles_collected

    @property
    def full_text_count(self) -> int:
        return self.articles_full_text

    @property
    def snippet_fallback_count(self) -> int:
        return self.articles_snippet_fallback

    @property
    def relevant_count(self) -> int:
        return self.articles_relevant


def _format_dry_run_summary(
    *,
    articles_collected: int,
    articles_extracted: int,
    full_count: int,
    fallback_count: int,
    extraction_stats: ExtractionStats,
    extracted_articles: list[Any],
) -> str:
    deduped_total = (
        extraction_stats.deduped_url_count
        + extraction_stats.deduped_title_count
        + extraction_stats.post_fetch_deduped_count
    )
    lines = [
        "Dry-run (--dry-run) summary:",
        f"  candidate articles fetched: {articles_collected}",
        (
            f"  deduplicated: {deduped_total} "
            f"(url={extraction_stats.deduped_url_count}, "
            f"title={extraction_stats.deduped_title_count}, "
            f"post_fetch={extraction_stats.post_fetch_deduped_count})"
        ),
        f"  unique extracted articles: {articles_extracted}",
        f"  full-text extracted: {full_count}",
        f"  snippet fallback: {fallback_count}",
    ]
    if extracted_articles:
        lines.append("  sample articles:")
        for article in extracted_articles[:5]:
            url = article.canonical_url or article.url
            lines.append(f"    - {article.title} ({url})")
    return "\n".join(lines)


def run_pipeline(
    config: AppConfig,
    secrets: RuntimeSecrets,
    *,
    dry_run: bool = False,
    log_dir: Path = Path("logs"),
    now_utc: datetime | None = None,
    http_client: httpx.Client | None = None,
    llm_client: DeepSeekClient | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> PipelineResult:
    """Run the complete five-stage pipeline with injectable dependencies."""

    log_path = Path(log_dir)
    setup_logging(log_path)

    current_now = normalize_utc(now_utc) if now_utc is not None else datetime.now(UTC)
    start_utc = current_now - timedelta(days=config.monitor.lookback_days)
    run_id = current_now.strftime("%Y%m%d_%H%M%S")
    usage_logger = TokenUsageLogger(
        log_dir=log_path,
        run_id=run_id,
        model=config.llm.model,
    )

    if not dry_run and llm_client is None and not secrets.deepseek_api_key:
        message = (
            "DEEPSEEK_API_KEY is missing or blank; set it in the environment or .env "
            "file (or use --dry-run)"
        )
        logger.critical(message)
        raise ConfigError(message)

    articles_collected = 0
    articles_extracted = 0
    full_count = 0
    fallback_count = 0
    relevant_count = 0
    ingestion_stats: IngestionStats | None = None
    extraction_stats: ExtractionStats | None = None
    filter_stats: FilterPassStats | None = None
    result: PipelineResult | None = None

    try:
        # Stage 1 — deterministic news collection.
        raw_articles, ingestion_stats = collect_articles(
            config,
            secrets=secrets,
            now_utc=current_now,
            http_client=http_client,
            sleep_fn=sleep_fn or time.sleep,
        )
        articles_collected = len(raw_articles)
        logger.info(
            "Stage 1 counts by adapter: %s (total=%d, discarded_by_date=%d, "
            "discarded_by_exclude=%d, failed_sources=%d)",
            ingestion_stats.articles_by_adapter,
            articles_collected,
            ingestion_stats.discarded_by_date,
            ingestion_stats.discarded_by_exclude_keyword,
            ingestion_stats.failed_sources,
        )
        if ingestion_stats.failed_sources:
            logger.warning(
                "Stage 1 completed with %d failed source(s); continuing with available articles",
                ingestion_stats.failed_sources,
            )

        # Stage 2 — URL resolution, deduplication, and full-text extraction.
        extracted_articles, extraction_stats = extract_articles(
            raw_articles,
            config,
            http_client=http_client,
        )
        articles_extracted = len(extracted_articles)
        full_count = sum(
            1 for article in extracted_articles if article.text_source == "trafilatura"
        )
        fallback_count = sum(
            1 for article in extracted_articles if article.text_source == "snippet_fallback"
        )
        deduped_total = (
            extraction_stats.deduped_url_count
            + extraction_stats.deduped_title_count
            + extraction_stats.post_fetch_deduped_count
        )
        logger.info(
            "Stage 2 extraction complete: candidates=%d unique_extracted=%d "
            "full_text=%d snippet_fallback=%d deduped=%d capped=%d",
            articles_collected,
            articles_extracted,
            full_count,
            fallback_count,
            deduped_total,
            extraction_stats.capped_count,
        )

        if dry_run:
            summary_text = _format_dry_run_summary(
                articles_collected=articles_collected,
                articles_extracted=articles_extracted,
                full_count=full_count,
                fallback_count=fallback_count,
                extraction_stats=extraction_stats,
                extracted_articles=extracted_articles,
            )
            logger.info("%s", summary_text)
            print(summary_text)
            result = PipelineResult(
                exit_code=EXIT_OK,
                dry_run=True,
                articles_collected=articles_collected,
                articles_extracted=articles_extracted,
                articles_full_text=full_count,
                articles_snippet_fallback=fallback_count,
                articles_relevant=0,
                deduplicated_count=deduped_total,
                ingestion_stats=ingestion_stats,
                extraction_stats=extraction_stats,
            )
            return result

        brief: RenderedBrief
        if articles_extracted == 0:
            logger.warning("All news sources returned 0 articles")
            brief = build_empty_brief(
                config,
                start_utc=start_utc,
                end_utc=current_now,
                articles_scanned=0,
            )
        else:
            client: Any = llm_client
            if client is None:
                client = DeepSeekClient(
                    config,
                    api_key=secrets.deepseek_api_key or "",
                    usage_logger=usage_logger,
                )
            else:
                try:
                    client.usage_logger = usage_logger
                except Exception:  # noqa: BLE001 - custom test clients may be immutable
                    logger.debug("Unable to attach usage logger to provided LLM client")

            # Stage 3 — LLM Pass 1 relevance filtering and tagging.
            filtered_articles, filter_stats = run_filter_pass(
                extracted_articles,
                config,
                client,
            )
            relevant_count = len(filtered_articles)
            logger.info(
                "Stage 3 Pass 1 complete: batches=%d evaluated=%d relevant=%d "
                "failed_batches=%d",
                filter_stats.total_batches,
                filter_stats.evaluated_count,
                filter_stats.relevant_count,
                filter_stats.failed_batches,
            )

            # Stage 4 — LLM Pass 2 executive synthesis (skipped when empty).
            if relevant_count == 0:
                logger.info("Pass 1 produced 0 relevant articles; skipping Pass 2")
            brief = run_summary_pass(
                filtered_articles,
                config,
                client,
                start_utc=start_utc,
                end_utc=current_now,
                articles_scanned=articles_extracted,
            )

        # Stage 5 — executive PDF rendering.
        pdf_path = render_brief_pdf(brief, config, run_date=current_now)
        if pdf_path is not None:
            logger.info("Stage 5 PDF brief written to %s", pdf_path)
        else:
            logger.info("Stage 5 PDF generation skipped")

        result = PipelineResult(
            exit_code=EXIT_OK,
            dry_run=False,
            articles_collected=articles_collected,
            articles_extracted=articles_extracted,
            articles_full_text=full_count,
            articles_snippet_fallback=fallback_count,
            articles_relevant=relevant_count,
            deduplicated_count=deduped_total,
            brief=brief,
            pdf_path=pdf_path,
            ingestion_stats=ingestion_stats,
            extraction_stats=extraction_stats,
            filter_stats=filter_stats,
        )
        return result
    finally:
        if not dry_run:
            try:
                run_summary = usage_logger.write_run_summary(
                    articles_scanned=articles_extracted,
                    articles_extracted_full=full_count,
                    articles_snippet_fallback=fallback_count,
                    articles_relevant=relevant_count,
                )
            except Exception:  # noqa: BLE001 - summary logging must not mask pipeline errors
                logger.exception("Failed to write run_summary to token_usage.jsonl")
            else:
                if result is not None:
                    result.run_summary = run_summary


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""

    parser = argparse.ArgumentParser(
        prog="news-monitor",
        description="Deterministic weekly market news monitoring and executive brief pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser(
        "run",
        help="Fetch, filter, summarize, and render the weekly market news brief.",
    )
    run_parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml).",
    )
    run_parser.add_argument(
        "--days",
        default=None,
        metavar="INT",
        help="Override config.monitor.lookback_days (must be >= 1).",
    )
    run_parser.add_argument(
        "--output-dir",
        default=None,
        help="Override config.pdf.output_dir.",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Fetch/deduplicate/extract articles only; skip LLM passes and PDF output.",
    )
    run_parser.add_argument(
        "--log-dir",
        default="logs",
        help="Directory for pipeline.log and token_usage.jsonl (default: logs).",
    )
    return parser


def _print_error(message: str) -> None:
    print(f"Error: {message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning the process exit code."""

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command != "run":
        parser.print_help()
        return EXIT_OK

    log_dir = Path(args.log_dir)
    try:
        setup_logging(log_dir)
    except OSError as exc:
        _print_error(f"Unable to initialize logging in {log_dir}: {exc}")
        return EXIT_CONFIG_ERROR

    lookback_days: int | None = None
    if args.days is not None:
        try:
            lookback_days = int(args.days)
        except (TypeError, ValueError):
            message = f"Invalid --days value {args.days!r}: must be an integer >= 1"
            logger.critical(message)
            _print_error(message)
            return EXIT_CONFIG_ERROR
        if lookback_days < 1:
            message = f"Invalid --days value {lookback_days}: must be >= 1"
            logger.critical(message)
            _print_error(message)
            return EXIT_CONFIG_ERROR

    if args.output_dir is not None and not args.output_dir.strip():
        message = "Invalid --output-dir value: must not be empty"
        logger.critical(message)
        _print_error(message)
        return EXIT_CONFIG_ERROR

    try:
        config, secrets = load_config(args.config)
    except ConfigError as exc:
        logger.critical("Configuration error: %s", exc)
        _print_error(str(exc))
        return EXIT_CONFIG_ERROR

    if lookback_days is not None:
        monitor = config.monitor.model_copy(update={"lookback_days": lookback_days})
        config = config.model_copy(update={"monitor": monitor})

    if args.output_dir is not None:
        pdf = config.pdf.model_copy(update={"output_dir": str(args.output_dir)})
        config = config.model_copy(update={"pdf": pdf})

    if not args.dry_run and not secrets.deepseek_api_key:
        message = (
            "DEEPSEEK_API_KEY is missing or blank; set it in the environment or .env "
            "file (or use --dry-run)"
        )
        logger.critical(message)
        _print_error(message)
        return EXIT_CONFIG_ERROR

    try:
        result = run_pipeline(
            config,
            secrets,
            dry_run=bool(args.dry_run),
            log_dir=log_dir,
        )
    except LlmAuthOrBalanceError as exc:
        logger.critical("Pipeline failed due to DeepSeek authentication/balance error: %s", exc)
        _print_error(str(exc))
        return EXIT_LLM_AUTH_OR_BALANCE
    except PdfWriteError as exc:
        logger.critical("Pipeline failed while writing PDF brief: %s", exc)
        _print_error(str(exc))
        return EXIT_PDF_WRITE_ERROR
    except ConfigError as exc:
        logger.critical("Configuration error: %s", exc)
        _print_error(str(exc))
        return EXIT_CONFIG_ERROR
    except LlmFatalError as exc:
        logger.error("Pipeline failed due to fatal LLM error: %s", exc)
        _print_error(str(exc))
        return EXIT_PIPELINE_ERROR
    except NewsMonitorError as exc:
        logger.critical("Pipeline failed: %s", exc)
        _print_error(str(exc))
        return int(getattr(exc, "exit_code", EXIT_PIPELINE_ERROR))
    except Exception as exc:  # noqa: BLE001 - map any unexpected failure cleanly
        logger.critical("Unexpected pipeline failure: %s", exc, exc_info=True)
        _print_error(str(exc))
        return EXIT_PIPELINE_ERROR

    return result.exit_code


__all__ = ["PipelineResult", "build_parser", "main", "run_pipeline"]
