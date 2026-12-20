import json
import logging
import re
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pypdf import PdfReader

import news_monitor.pdf.renderer as renderer_module
from news_monitor.config import AppConfig, load_config
from news_monitor.models import (
    PdfWriteError,
    RenderedBrief,
    ResolvedBriefItem,
    ResolvedBriefSection,
    ResolvedCitation,
)
from news_monitor.pdf.renderer import (
    build_output_path,
    is_safe_citation_url,
    render_brief_html,
    render_brief_pdf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"
GENERATED_AT = datetime(2026, 12, 20, 7, 1, tzinfo=UTC)


def _config(
    tmp_path: Path,
    *,
    generate_empty_report: bool = True,
    output_dir: Path | None = None,
) -> AppConfig:
    config, _ = load_config(CONFIG_PATH, env_path=Path("/nonexistent/.env"))
    pdf = config.pdf.model_copy(
        update={
            "output_dir": str(output_dir if output_dir is not None else tmp_path),
            "generate_empty_report": generate_empty_report,
        }
    )
    return config.model_copy(update={"pdf": pdf})


def _citation(
    *,
    article_id: str,
    source_name: str,
    url: str,
    day: int,
) -> ResolvedCitation:
    published_at = datetime(2026, 12, day, 9, 0, tzinfo=UTC)
    return ResolvedCitation(
        article_id=article_id,
        source_name=source_name,
        url=url,
        published_at=published_at,
        date_label=f"{day:02d} Dec 2026",
    )


def _normal_brief() -> RenderedBrief:
    sections = [
        ResolvedBriefSection(
            group_title="United Kingdom",
            items=[
                ResolvedBriefItem(
                    headline="UK confirms home battery VAT relief from April 2027",
                    theme="Regulation & Subsidies",
                    summary=(
                        "HM Treasury confirmed that residential battery installations will keep "
                        "zero-rate VAT beyond the current sunset date. Installers expect the "
                        "extension to support retrofit demand through next winter."
                    ),
                    citations=[
                        _citation(
                            article_id="000000000001",
                            source_name="Energy Storage News",
                            url="https://example.com/uk-vat-relief",
                            day=18,
                        ),
                        _citation(
                            article_id="000000000002",
                            source_name="Solar Power Portal",
                            url="https://example.com/uk-vat-solar-portal",
                            day=17,
                        ),
                    ],
                ),
                ResolvedBriefItem(
                    headline="Octopus and Tesla expand household battery tariff",
                    theme="M&A & Partnerships",
                    summary=(
                        "Octopus Energy launched a combined solar and storage tariff with Tesla "
                        "Powerwall hardware across three regions. The partnership targets "
                        "households without existing rooftop solar capacity."
                    ),
                    citations=[
                        _citation(
                            article_id="000000000003",
                            source_name="Current News",
                            url="https://example.com/octopus-tesla-tariff",
                            day=16,
                        )
                    ],
                ),
                ResolvedBriefItem(
                    headline="Ofgem publishes grid-connection queuing reforms",
                    theme="Regulation & Subsidies",
                    summary=(
                        "Ofgem set out new milestones for storage projects seeking grid "
                        "connections in England and Wales. Developers must demonstrate land "
                        "rights and financing progress before retaining queue positions."
                    ),
                    citations=[
                        _citation(
                            article_id="000000000004",
                            source_name="Utility Week",
                            url="https://example.com/ofgem-queue-reform",
                            day=15,
                        )
                    ],
                ),
                ResolvedBriefItem(
                    headline="Chinese inverter imports face new anti-dumping review",
                    theme="Supply Chain & Tariffs",
                    summary=(
                        "Trade authorities opened a review into imported residential inverters "
                        "following complaints from domestic manufacturers. Distributors warned "
                        "of short-term pricing uncertainty while provisional duties are assessed."
                    ),
                    citations=[
                        _citation(
                            article_id="000000000005",
                            source_name="Solar Media",
                            url="https://example.com/inverter-trade-review",
                            day=14,
                        )
                    ],
                ),
            ],
        ),
        ResolvedBriefSection(
            group_title="Germany",
            items=[
                ResolvedBriefItem(
                    headline="Germany raises KfW home battery subsidy ceiling",
                    theme="Regulation & Subsidies",
                    summary=(
                        "The federal economy ministry increased the maximum grant under the KfW "
                        "solar storage programme. The revised ceiling applies to applications "
                        "submitted from January and prioritises low-income households."
                    ),
                    citations=[
                        _citation(
                            article_id="000000000006",
                            source_name="PV Magazine Germany",
                            url="https://example.com/germany-kfw-ceiling",
                            day=18,
                        ),
                        _citation(
                            article_id="000000000007",
                            source_name="Handelsblatt",
                            url="https://example.com/germany-kfw-handelsblatt",
                            day=17,
                        ),
                    ],
                ),
                ResolvedBriefItem(
                    headline="SENEC unveils modular residential storage line",
                    theme="Competitor Launches & Pricing",
                    summary=(
                        "SENEC introduced a stackable battery system aimed at mid-sized German "
                        "homes with heat pumps. The company quoted entry pricing below several "
                        "premium rivals and opened pre-orders for spring delivery."
                    ),
                    citations=[
                        _citation(
                            article_id="000000000008",
                            source_name="PV Magazine Germany",
                            url="https://example.com/senec-modular-line",
                            day=16,
                        )
                    ],
                ),
                ResolvedBriefItem(
                    headline="Siemens Energy partners with municipal utility on VPP",
                    theme="M&A & Partnerships",
                    summary=(
                        "Siemens Energy and a Bavarian municipal utility agreed to pool home "
                        "batteries into a virtual power plant. The pilot will reward households "
                        "for providing frequency-response capacity during evening peaks."
                    ),
                    citations=[
                        _citation(
                            article_id="000000000009",
                            source_name="Reuters",
                            url="https://example.com/siemens-vpp-partnership",
                            day=15,
                        ),
                        _citation(
                            article_id="000000000010",
                            source_name="Energie Monitor",
                            url="https://example.com/siemens-vpp-monitor",
                            day=15,
                        ),
                    ],
                ),
                ResolvedBriefItem(
                    headline="EU tariff probe targets lithium-ion cells",
                    theme="Supply Chain & Tariffs",
                    summary=(
                        "European officials signalled an investigation into imported "
                        "lithium-ion cells used in stationary storage systems. German pack "
                        "assemblers said local content rules would raise near-term costs."
                    ),
                    citations=[
                        _citation(
                            article_id="000000000011",
                            source_name="Montel News",
                            url="https://example.com/eu-cell-tariff-probe",
                            day=14,
                        )
                    ],
                ),
                ResolvedBriefItem(
                    headline="Bayern grants streamline balcony solar storage permits",
                    theme="Regulation & Subsidies",
                    summary=(
                        "Bavaria simplified permitting for plug-in balcony solar and battery "
                        "units in rental apartments. Landlord notification replaces prior "
                        "written approval for installations below a defined capacity."
                    ),
                    citations=[
                        _citation(
                            article_id="000000000012",
                            source_name="Bayerische Rundschau",
                            url="https://example.com/bayern-balcony-permits",
                            day=13,
                        )
                    ],
                ),
            ],
        ),
    ]
    return RenderedBrief(
        report_title="Weekly Market News Brief",
        product_category="Consumer Energy Storage & Home Batteries",
        countries=["United Kingdom", "Germany"],
        period_label="13 Dec – 20 Dec 2026",
        generated_at=GENERATED_AT,
        group_by="country",
        is_empty=False,
        executive_highlights=[
            "UK confirms zero-rate VAT for residential batteries through April 2027.",
            "Germany raises KfW subsidy ceiling and prioritises low-income households.",
            "Octopus and Tesla launch a combined solar-plus-storage tariff.",
            "EU signals a tariff probe into imported lithium-ion cells.",
        ],
        sections=sections,
        watch_items=[
            "Monitor final UK anti-dumping duty rates and distributor pricing responses.",
            "Track KfW application volumes after the revised German grant ceiling opens.",
        ],
        articles_scanned=87,
        relevant_events=24,
    )


def _empty_brief(articles_scanned: int = 37) -> RenderedBrief:
    return RenderedBrief(
        report_title="Weekly Market News Brief",
        product_category="Consumer Energy Storage & Home Batteries",
        countries=["United Kingdom", "Germany"],
        period_label="13 Dec – 20 Dec 2026",
        generated_at=GENERATED_AT,
        group_by="country",
        is_empty=True,
        executive_highlights=[],
        sections=[],
        watch_items=[],
        articles_scanned=articles_scanned,
        relevant_events=0,
    )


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


def test_build_output_path_formats_date_and_datetime(tmp_path: Path) -> None:
    config = _config(tmp_path)
    expected = tmp_path / "market_brief_2026-12-20.pdf"

    assert build_output_path(config, date(2026, 12, 20)) == expected
    assert build_output_path(config, datetime(2026, 12, 20, 7, 1, tzinfo=UTC)) == expected
    assert (
        build_output_path(config, datetime(2026, 12, 20, 7, 1))
        == expected
    )
    non_utc = datetime(2026, 12, 20, 23, 30, tzinfo=timezone(timedelta(hours=-5)))
    assert (
        build_output_path(config, non_utc)
        == tmp_path / "market_brief_2026-12-21.pdf"
    )


def test_render_brief_pdf_defaults_to_generated_at_and_accepts_explicit_path(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    non_utc_generated_at = datetime(
        2026, 12, 20, 23, 30, tzinfo=timezone(timedelta(hours=-5))
    )
    brief = _empty_brief().model_copy(update={"generated_at": non_utc_generated_at})

    default_path = render_brief_pdf(brief, config)

    assert default_path == tmp_path / "market_brief_2026-12-21.pdf"
    assert default_path is not None
    text = _pdf_text(PdfReader(str(default_path)))
    assert "Generated 21 Dec 2026 04:30 UTC" in text

    explicit_path = tmp_path / "custom" / "explicit_brief.pdf"
    result = render_brief_pdf(_empty_brief(), config, output_path=explicit_path)

    assert result == explicit_path
    assert explicit_path.exists()
    assert len(PdfReader(str(explicit_path)).pages) == 1

def test_real_weasyprint_normal_brief_is_1_to_2_pages_with_links(tmp_path: Path) -> None:
    config = _config(tmp_path)
    brief = _normal_brief()

    output_path = render_brief_pdf(brief, config, run_date=date(2026, 12, 20))

    assert output_path is not None
    assert output_path == tmp_path / "market_brief_2026-12-20.pdf"
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert output_path.read_bytes().startswith(b"%PDF")

    reader = PdfReader(str(output_path))
    assert 1 <= len(reader.pages) <= 2

    text = _pdf_text(reader)
    expected_fragments = [
        brief.report_title,
        brief.product_category,
        brief.period_label,
        *brief.executive_highlights,
        "Executive Highlights",
        "United Kingdom",
        "Germany",
        "Watch Items",
        *brief.watch_items,
        f"{brief.articles_scanned} articles scanned",
        f"{brief.relevant_events} relevant events",
    ]
    all_urls: list[str] = []
    for section in brief.sections:
        expected_fragments.append(section.group_title)
        for item in section.items:
            expected_fragments.extend(
                [
                    item.headline,
                    item.theme,
                    item.summary,
                ]
            )
            for citation in item.citations:
                expected_fragments.append(
                    f"{citation.source_name} ({citation.date_label})"
                )
                all_urls.append(citation.url)

    for fragment in expected_fragments:
        assert _normalize_text(fragment) in text, f"Missing PDF text fragment: {fragment!r}"

    assert "Page 1 of" in text
    assert "Generated 20 Dec 2026 07:01 UTC" in text

    uris = _pdf_link_uris(reader)
    assert set(all_urls) <= set(uris), f"Missing URI annotations: {set(all_urls) - set(uris)}"
    assert len(uris) >= len(all_urls)


def test_real_weasyprint_12_item_brief_stays_within_2_pages(tmp_path: Path) -> None:
    config = _config(tmp_path)
    brief = _normal_brief()
    extra_items = [
        ResolvedBriefItem(
            headline="Northern Germany utility opens battery aggregation tender",
            theme="M&A & Partnerships",
            summary=(
                "A regional utility launched a tender for 50 MW of distributed residential "
                "storage capacity. Aggregators have until February to submit pre-qualified "
                "fleets and dispatch guarantees."
            ),
            citations=[
                _citation(
                    article_id="000000000013",
                    source_name="Energie Monitor",
                    url="https://example.com/north-tender",
                    day=13,
                )
            ],
        ),
        ResolvedBriefItem(
            headline="Heat pump subsidy links storage eligibility in Baden-Wuerttemberg",
            theme="Regulation & Subsidies",
            summary=(
                "Baden-Wuerttemberg updated its heat pump grant to include a storage bonus. "
                "Households installing a combined system can claim an additional fixed "
                "payment from March."
            ),
            citations=[
                _citation(
                    article_id="000000000014",
                    source_name="PV Magazine Germany",
                    url="https://example.com/heat-pump-storage-bonus",
                    day=12,
                )
            ],
        ),
        ResolvedBriefItem(
            headline="German inverter maker cuts residential storage prices",
            theme="Competitor Launches & Pricing",
            summary=(
                "A German inverter manufacturer lowered list prices for its 10 kWh "
                "residential battery bundle. Channel partners said the move responds to "
                "aggressive Asian import pricing."
            ),
            citations=[
                _citation(
                    article_id="000000000015",
                    source_name="Handelsblatt",
                    url="https://example.com/inverter-price-cut",
                    day=12,
                )
            ],
        ),
    ]
    brief.sections[1].items.extend(extra_items)
    brief.relevant_events = 27

    output_path = render_brief_pdf(brief, config, run_date=date(2026, 12, 20))

    assert output_path is not None
    reader = PdfReader(str(output_path))
    assert 1 <= len(reader.pages) <= 2
    text = _pdf_text(reader)
    for item in extra_items:
        assert item.headline in text


def test_real_weasyprint_empty_brief_is_single_page(tmp_path: Path) -> None:
    config = _config(tmp_path)
    brief = _empty_brief(articles_scanned=37)

    output_path = render_brief_pdf(brief, config, run_date=date(2026, 12, 20))

    assert output_path is not None
    assert output_path.exists()
    assert output_path.read_bytes().startswith(b"%PDF")

    reader = PdfReader(str(output_path))
    assert len(reader.pages) == 1

    text = _pdf_text(reader)
    assert "No Material Events Detected" in text
    assert "United Kingdom" in text
    assert "Germany" in text
    assert _normalize_text(brief.period_label) in text
    assert "37" in text
    assert "37 articles scanned" in text
    assert "0 relevant events" in text
    assert "completed normally" in text


def test_empty_report_is_skipped_when_disabled(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = _config(tmp_path, generate_empty_report=False)
    brief = _empty_brief()

    with caplog.at_level(logging.INFO, logger="news_monitor.pdf.renderer"):
        result = render_brief_pdf(brief, config, run_date=date(2026, 12, 20))

    assert result is None
    assert list(tmp_path.glob("*.pdf")) == []
    assert not (tmp_path / "market_brief_2026-12-20.pdf").exists()
    assert (
        "Skipping PDF generation because generate_empty_report is false "
        "and 0 relevant events were found" in caplog.text
    )


def test_render_brief_html_escapes_untrusted_content() -> None:
    citation = ResolvedCitation(
        article_id="abcdef123456",
        source_name='<Evil & Co> "Wire"',
        url="https://example.com/story?x=1&y=2",
        published_at=datetime(2026, 12, 18, 9, 0, tzinfo=UTC),
        date_label="18 Dec 2026",
    )
    brief = RenderedBrief(
        report_title="Brief <script>alert('title')</script>",
        product_category="Batteries & <Inverters>",
        countries=["United Kingdom", "Germany"],
        period_label="13 Dec – 20 Dec 2026",
        generated_at=GENERATED_AT,
        group_by="country",
        is_empty=False,
        executive_highlights=["Highlight with <script>alert('x')</script> & more"],
        sections=[
            ResolvedBriefSection(
                group_title="<b>Germany</b>",
                items=[
                    ResolvedBriefItem(
                        headline="Headline <script>alert('h')</script> & quote \"test\"",
                        theme="Regulation & <Subsidies>",
                        summary="Summary with <img src=x onerror=alert(1)> & <script>x</script>",
                        citations=[citation],
                    )
                ],
            )
        ],
        watch_items=["Watch <script>alert('w')</script> & track"],
        articles_scanned=5,
        relevant_events=1,
    )

    html = render_brief_html(brief)

    assert "<script>" not in html
    assert "<img src=x" not in html
    assert "&lt;script&gt;" in html
    assert "&lt;Evil &amp; Co&gt;" in html
    assert "Brief &lt;script&gt;alert(" in html
    assert "Highlight with &lt;script&gt;" in html
    assert "https://example.com/story?x=1&amp;y=2" in html


def test_unsafe_citation_urls_render_as_plain_text_and_produce_no_links(
    tmp_path: Path,
) -> None:
    unsafe_urls = [
        "javascript:alert(1)",
        "file:///etc/passwd",
        "data:text/html,<script>alert(1)</script>",
        "vbscript:msgbox(1)",
        "//example.com/protocol-relative",
        "https://example.com/with space",
        "https://example.com/control\x00char",
        "http://",
        "http://[::1",
        "",
        "not-a-url",
    ]
    valid_urls = [
        "https://example.com/valid-https",
        "http://example.com/valid-http",
    ]
    for unsafe_url in unsafe_urls:
        assert not is_safe_citation_url(unsafe_url), unsafe_url
    for valid_url in valid_urls:
        assert is_safe_citation_url(valid_url), valid_url
    assert is_safe_citation_url("HTTP://Example.com/path?q=1")

    citations = [
        _citation(
            article_id=f"unsafe{i:06d}",
            source_name=f"Unsafe Source {i}",
            url=url,
            day=10 + i,
        )
        for i, url in enumerate(unsafe_urls)
    ] + [
        _citation(
            article_id=f"valid{i:06d}",
            source_name=f"Valid Source {i}",
            url=url,
            day=22 + i,
        )
        for i, url in enumerate(valid_urls)
    ]
    brief = RenderedBrief(
        report_title="Weekly Market News Brief",
        product_category="Consumer Energy Storage & Home Batteries",
        countries=["United Kingdom"],
        period_label="13 Dec – 20 Dec 2026",
        generated_at=GENERATED_AT,
        group_by="country",
        is_empty=False,
        executive_highlights=["Highlight for link safety."],
        sections=[
            ResolvedBriefSection(
                group_title="United Kingdom",
                items=[
                    ResolvedBriefItem(
                        headline="Citation URL safety check",
                        theme="Regulation & Subsidies",
                        summary=(
                            "The brief must render only validated HTTP(S) citations as links. "
                            "Unsafe or malformed URLs remain attributed as plain text."
                        ),
                        citations=citations,
                    )
                ],
            )
        ],
        watch_items=[],
        articles_scanned=15,
        relevant_events=len(citations),
    )

    html = render_brief_html(brief)

    assert html.count("<a href=") == len(valid_urls)
    assert 'href="javascript:' not in html.lower()
    assert 'href="file:' not in html.lower()
    assert 'href="data:' not in html.lower()
    assert 'href="vbscript:' not in html.lower()
    for valid_url in valid_urls:
        assert f'href="{valid_url}"' in html
    for citation in citations:
        assert f"{citation.source_name} ({citation.date_label})" in html

    config = _config(tmp_path)
    output_path = render_brief_pdf(brief, config, run_date=date(2026, 12, 20))

    assert output_path is not None
    reader = PdfReader(str(output_path))
    assert 1 <= len(reader.pages) <= 2
    assert set(_pdf_link_uris(reader)) == set(valid_urls)
    text = _pdf_text(reader)
    for citation in citations:
        assert f"{citation.source_name} ({citation.date_label})" in text


def test_fallback_uses_secondary_output_dir_when_target_parent_unwritable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = _config(tmp_path)
    brief = _normal_brief()
    monkeypatch.chdir(tmp_path)
    blocked_parent = tmp_path / "blocked"
    blocked_parent.write_text("not a directory", encoding="utf-8")
    target = blocked_parent / "market_brief_2026-12-20.pdf"

    with caplog.at_level(logging.DEBUG, logger="news_monitor.pdf.renderer"):
        with pytest.raises(PdfWriteError) as exc_info:
            render_brief_pdf(brief, config, output_path=target)

    fallback_path = tmp_path / "output" / "market_brief_2026-12-20_fallback.json"
    assert fallback_path.exists()
    assert exc_info.value.exit_code == 3
    assert str(fallback_path) in str(exc_info.value)
    assert json.loads(fallback_path.read_text(encoding="utf-8")) == json.loads(
        brief.model_dump_json()
    )
    assert any(record.levelno == logging.CRITICAL for record in caplog.records)
    assert any(
        record.levelno == logging.ERROR
        and "Failed to write fallback JSON brief" in record.getMessage()
        for record in caplog.records
    )


def test_fallback_failure_logs_secondary_errors_and_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = _config(tmp_path)
    brief = _empty_brief()

    def _fail_mkdir(self: Path, *args: Any, **kwargs: Any) -> None:
        raise PermissionError("simulated unwritable directory")

    monkeypatch.setattr(Path, "mkdir", _fail_mkdir)

    with caplog.at_level(logging.DEBUG, logger="news_monitor.pdf.renderer"):
        with pytest.raises(PdfWriteError) as exc_info:
            render_brief_pdf(brief, config, run_date=date(2026, 12, 20))

    error = exc_info.value
    assert error.exit_code == 3
    assert "simulated unwritable directory" in str(error)
    assert "could not be written to any fallback location" in str(error)
    assert list(tmp_path.glob("*_fallback.json")) == []
    assert any(record.levelno == logging.CRITICAL for record in caplog.records)
    assert any(
        record.levelno == logging.ERROR
        and "Failed to write fallback JSON brief" in record.getMessage()
        for record in caplog.records
    )


def test_partial_pdf_write_is_cleaned_up_and_preserves_existing_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = _config(tmp_path)
    brief = _normal_brief()
    target = tmp_path / "market_brief_2026-12-20.pdf"
    original_bytes = b"%PDF-1.7\npre-existing-valid-pdf\n"
    target.write_bytes(original_bytes)

    class _PartialFailHtml:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def write_pdf(self, target_path: str) -> None:
            Path(target_path).write_bytes(b"%PDF-1.7\npartial-corrupt")
            raise OSError("simulated disk full after partial write")

    monkeypatch.setattr(renderer_module, "HTML", _PartialFailHtml)

    with caplog.at_level(logging.CRITICAL, logger="news_monitor.pdf.renderer"):
        with pytest.raises(PdfWriteError) as exc_info:
            render_brief_pdf(brief, config, run_date=date(2026, 12, 20))

    assert exc_info.value.exit_code == 3
    assert "simulated disk full after partial write" in str(exc_info.value)
    assert target.read_bytes() == original_bytes
    stale_temp_files = [
        path for path in tmp_path.iterdir() if path.name.endswith(".tmp.pdf")
    ]
    assert stale_temp_files == []
    assert (tmp_path / "market_brief_2026-12-20_fallback.json").exists()


def test_pdf_write_error_logs_critical_writes_fallback_json_and_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = _config(tmp_path)
    brief = _normal_brief()
    target = tmp_path / "market_brief_2026-12-20.pdf"

    class _FailingHtml:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def write_pdf(self, target_path: str) -> None:
            raise PermissionError("simulated PDF write failure")

    monkeypatch.setattr(renderer_module, "HTML", _FailingHtml)

    with caplog.at_level(logging.CRITICAL, logger="news_monitor.pdf.renderer"):
        with pytest.raises(PdfWriteError) as exc_info:
            render_brief_pdf(brief, config, run_date=date(2026, 12, 20))

    error = exc_info.value
    assert error.exit_code == 3
    assert "simulated PDF write failure" in str(error)

    fallback_path = tmp_path / "market_brief_2026-12-20_fallback.json"
    assert fallback_path.exists()
    assert str(fallback_path) in str(error)
    fallback_data = json.loads(fallback_path.read_text(encoding="utf-8"))
    assert fallback_data == json.loads(brief.model_dump_json())
    assert fallback_data["report_title"] == brief.report_title
    assert len(fallback_data["sections"]) == 2
    assert not target.exists()

    critical_records = [
        record for record in caplog.records if record.levelno == logging.CRITICAL
    ]
    assert critical_records
    assert any(
        "PDF rendering/writing failed" in record.getMessage()
        and record.exc_info is not None
        for record in critical_records
    )
    assert str(fallback_path) in caplog.text
