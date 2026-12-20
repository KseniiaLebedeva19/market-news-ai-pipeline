"""Stage 5 HTML-to-PDF executive brief rendering and fallback persistence."""

from __future__ import annotations

import logging
import os
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urlsplit

import weasyprint
from jinja2 import Environment, FileSystemLoader, select_autoescape
from weasyprint import HTML

from news_monitor.config import AppConfig
from news_monitor.models import PdfWriteError, RenderedBrief, format_date_label

logger = logging.getLogger(__name__)

_DEFAULT_HTML = HTML

_TEMPLATE_DIR = Path(__file__).resolve().parent


def is_safe_citation_url(url: str) -> bool:
    """Return True only for absolute HTTP(S) URLs without whitespace or control chars."""

    if not isinstance(url, str) or not url:
        return False
    for char in url:
        codepoint = ord(char)
        if char.isspace() or codepoint < 0x20 or 0x7F <= codepoint <= 0x9F:
            return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


_JINJA_ENV = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    autoescape=select_autoescape(["html", "xml"]),
    trim_blocks=True,
    lstrip_blocks=True,
)
_JINJA_ENV.globals["is_safe_citation_url"] = is_safe_citation_url


def _format_generated_at(value: datetime) -> str:
    if value.tzinfo is None:
        utc_value = value.replace(tzinfo=UTC)
    else:
        utc_value = value.astimezone(UTC)
    date_part = format_date_label(utc_value).lstrip("0")
    return f"{date_part} {utc_value.strftime('%H:%M')} UTC"


def render_brief_html(brief: RenderedBrief) -> str:
    """Render the executive brief HTML template with escaped user/scraped content."""

    template = _JINJA_ENV.get_template("template.html")
    return template.render(
        brief=brief,
        generated_at_label=_format_generated_at(brief.generated_at),
    )


def build_output_path(config: AppConfig, run_date: date | datetime) -> Path:
    """Build the configured PDF output path for a run date."""

    if isinstance(run_date, datetime):
        normalized = run_date if run_date.tzinfo is None else run_date.astimezone(UTC)
    else:
        normalized = run_date
    filename = config.pdf.filename_pattern.format(date=normalized.strftime("%Y-%m-%d"))
    return Path(config.pdf.output_dir) / filename


def _write_fallback_json(brief: RenderedBrief, output_path: Path) -> Path | None:
    """Write a serialized fallback JSON brief, trying resilient fallback locations."""

    filename = f"{output_path.stem}_fallback.json"
    payload = brief.model_dump_json(indent=2)

    candidate_dirs = [
        output_path.parent,
        Path("./output"),
        Path.cwd(),
        Path(tempfile.gettempdir()),
    ]
    seen: set[Path] = set()

    for directory in candidate_dirs:
        try:
            dedupe_key = directory.resolve()
        except OSError:
            dedupe_key = directory.absolute()
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        fallback_path = directory / filename
        try:
            directory.mkdir(parents=True, exist_ok=True)
            fallback_path.write_text(payload, encoding="utf-8")
        except OSError as exc:
            logger.error("Failed to write fallback JSON brief to %s: %s", fallback_path, exc)
            continue

        try:
            reported_path = fallback_path.resolve()
        except OSError:
            reported_path = fallback_path.absolute()
        logger.critical("Fallback JSON brief written to %s", reported_path)
        return reported_path

    return None


def render_brief_pdf(
    brief: RenderedBrief,
    config: AppConfig,
    *,
    run_date: date | datetime | None = None,
    output_path: Path | None = None,
) -> Path | None:
    """Render a RenderedBrief to PDF, falling back to JSON plus PdfWriteError on failure."""

    if brief.is_empty and not config.pdf.generate_empty_report:
        logger.info(
            "Skipping PDF generation because generate_empty_report is false and "
            "0 relevant events were found"
        )
        return None

    target = (
        Path(output_path)
        if output_path is not None
        else build_output_path(config, run_date or brief.generated_at)
    )

    temp_path: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        html = render_brief_html(brief)
        html_writer = HTML if HTML is not _DEFAULT_HTML else weasyprint.HTML
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.stem}_",
            suffix=".tmp.pdf",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
        html_writer(string=html).write_pdf(str(temp_path))
        os.replace(temp_path, target)
        temp_path = None
    except Exception as exc:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError as cleanup_exc:
                logger.error(
                    "Failed to clean up temporary PDF file %s: %s",
                    temp_path,
                    cleanup_exc,
                )
        logger.critical(
            "PDF rendering/writing failed for %s: %s",
            target,
            exc,
            exc_info=True,
        )
        fallback_path = _write_fallback_json(brief, target)
        if fallback_path is not None:
            message = (
                f"Failed to render/write PDF brief to {target}: {exc}. "
                f"Fallback JSON brief saved to {fallback_path}."
            )
        else:
            message = (
                f"Failed to render/write PDF brief to {target}: {exc}. "
                "Fallback JSON brief could not be written to any fallback location."
            )
        raise PdfWriteError(message) from exc

    return target


__all__ = [
    "build_output_path",
    "is_safe_citation_url",
    "render_brief_html",
    "render_brief_pdf",
]
