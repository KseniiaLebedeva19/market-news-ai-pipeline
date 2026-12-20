# Market News Monitor

A deterministic Python CLI pipeline that gathers weekly market news for configured countries and product categories, extracts full article text, runs a two-pass DeepSeek (`deepseek-flash`) filtering and synthesis workflow, and renders a 1–2 page executive PDF brief with verified clickable citations.

## Pipeline Overview

```text
config.yaml + .env
       │
       ▼
1. Ingestion ──► Trade RSS/Atom, Google News RSS, GDELT DOC 2.0, optional GNews
       │         (strict client-side UTC lookback window + exclude_keywords)
       ▼
2. Extraction ─► Tracking-param stripping, redirect/consent handling, URL &
       │         >0.90 headline dedupe, concurrent trafilatura + snippet fallback
       ▼
3. LLM Pass 1 ─► Batched relevance filtering & country/theme tagging via
       │         deepseek-flash (non-thinking JSON mode, cached system prompt)
       ▼
4. LLM Pass 2 ─► Single-call executive synthesis with deterministic article_id
       │         citation resolution (zero hallucinated URLs; skips if 0 relevant)
       ▼
5. PDF & Logs ─► Jinja2 + WeasyPrint A4 brief (output/*.pdf) + rotating
                 logs/pipeline.log + logs/token_usage.jsonl
```

## Prerequisites

- **Python 3.11+** (recommended: Python 3.12 via [`uv`](https://docs.astral.sh/uv/))
- **System libraries for WeasyPrint:** Pango, Cairo, HarfBuzz, GObject, and Fontconfig (preinstalled on most Linux desktops; install `libpango`/`libcairo` packages on minimal Linux servers)
- **DeepSeek API key:** Required for full runs (`DEEPSEEK_API_KEY`); not required for `--dry-run`

## Installation

### Using `uv` (Recommended)

```sh
uv sync --python 3.12
```

### Using `pip`

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Setup

1. Create a `.env` file in the project root (see `.env.example`):

```dotenv
DEEPSEEK_API_KEY=sk-your-key-here
# Optional — only needed if sources.gnews.enabled is true
# GNEWS_API_KEY=your-gnews-key-here
```

2. Edit `config.yaml` (or create a custom YAML config such as `config.coffee.yaml`) to define your product category, countries, search keywords, relevance themes/exclusions, sources, LLM settings, and PDF output options.

## CLI Usage

Run via `python -m news_monitor` or the installed `news-monitor` console script:

```sh
# Standard run using config.yaml (rolling 7-day window -> ./output/)
uv run --python 3.12 python -m news_monitor run --config config.yaml

# Or using the console script directly
uv run --python 3.12 news-monitor run --config config.yaml

# Override lookback window and output directory
uv run --python 3.12 python -m news_monitor run \
  --config config.yaml \
  --days 7 \
  --output-dir ./output

# Dry run: runs ingestion + deduplication + extraction only (skips LLM & PDF)
uv run --python 3.12 python -m news_monitor run --config config.yaml --dry-run

# Route logs to a custom directory
uv run --python 3.12 python -m news_monitor run --config config.yaml --log-dir ./logs
```

### Example: Global Coffee Market Brief (10 Countries)

This repository includes a ready-to-run 10-country coffee market configuration in [`config.coffee.yaml`](config.coffee.yaml) covering Brazil, Vietnam, Colombia, Indonesia, Ethiopia, Honduras, Uganda, India, the United States, and Germany (`sources.gdelt.enabled` is set to `false` for fast ~2-minute runs using Google News RSS + coffee trade feeds):

```sh
# Full run -> writes ./output/coffee_market_brief_YYYY-MM-DD.pdf
uv run --python 3.12 python -m news_monitor run --config config.coffee.yaml

# Dry run (ingestion + deduplication + extraction only, no LLM calls)
uv run --python 3.12 python -m news_monitor run --config config.coffee.yaml --dry-run
```

- **Sample Output PDF:** [`examples/coffee_market_brief_2026-12-20.pdf`](examples/coffee_market_brief_2026-12-20.pdf) (2 pages, 10 countries, 56 clickable source citations, generated from 150 scanned / 41 relevant articles).

### CLI Options (`run`)

| Option | Default | Description |
| :--- | :--- | :--- |
| `--config PATH` | `config.yaml` | Path to YAML configuration file |
| `--days INT` | from config | Override `monitor.lookback_days` (integer `>= 1`) |
| `--output-dir PATH` | from config | Override `pdf.output_dir` |
| `--dry-run` | `false` | Run Stages 1–2 only; skips DeepSeek calls, PDF output, and `DEEPSEEK_API_KEY` check |
| `--log-dir PATH` | `logs` | Directory for `pipeline.log` and `token_usage.jsonl` |

### Weekly Automation (`cron`)

Example running every Monday at 07:00:

```cron
0 7 * * 1 cd /path/to/market-news-monitor && .venv/bin/python -m news_monitor run --config config.yaml
```

## Configuration Summary

`config.yaml` is strictly validated via Pydantic v2 (unknown keys are rejected) and contains seven sections:

- `monitor`: `report_title`, `product_category`, `lookback_days`, `output_language`, `group_by` (`country` | `theme` | `country_then_theme`), `max_articles_to_extract`.
- `countries`: List of `{code, name, language, gdelt_source_country}` entries (ISO-2 `code`, Google News `language`, and GDELT FIPS 10-4 `gdelt_source_country`).
- `search`: `keywords` (required, non-empty) and `exclude_keywords` (case-insensitive title/snippet filter).
- `relevance_criteria`: `include_themes` (required, non-empty) and `exclude_rules` passed into Pass 1 filtering.
- `sources`: Toggle `google_news_rss`, `gdelt` (`max_records_per_query`, `request_delay_seconds`), optional `gnews`, and list custom `rss_feeds` (`{name, url, country}`).
- `llm`: DeepSeek `model` (`deepseek-flash`), `base_url`, `pass1_thinking`, `pass2_thinking`, `pass1_batch_size`, `max_article_chars`, `request_timeout_seconds`, `max_retries`.
- `pdf`: `output_dir`, `filename_pattern` (supports `{date}` as `YYYY-MM-DD`), `target_pages`, `generate_empty_report`.

## Outputs, Observability & Exit Codes

- **PDF Brief:** Written atomically to `<output_dir>/<filename_pattern>` (e.g., `output/market_brief_2026-12-20.pdf`). On PDF render/write failure, a `*_fallback.json` brief is written alongside a `CRITICAL` error trace.
- **Operational Log:** `logs/pipeline.log` (rotating, 5 MB × 5 backups) plus console output.
- **Token & Cost Log:** `logs/token_usage.jsonl` — one JSON record per DeepSeek API call (prompt/cache-hit/cache-miss/completion/reasoning tokens, latency, peak & off-peak estimated USD cost) plus a `run_summary` record per non-dry-run execution.

| Exit Code | Meaning |
| :--- | :--- |
| `0` | Success (including `--dry-run`, partial source/scrape failures, or empty brief) |
| `1` | Missing/invalid config or `--days`, missing `DEEPSEEK_API_KEY`, or fatal Pass 2 LLM failure |
| `2` | DeepSeek HTTP `401` (authentication) or `402` (insufficient balance) — fails immediately without retry |
| `3` | PDF rendering or disk write failure (fallback JSON brief attempted) |

## Development & Testing

All automated tests run offline with mocked HTTP and LLM responses, real `trafilatura` extraction fixtures, and real WeasyPrint + `pypdf` PDF verification:

```sh
uv run --python 3.12 pytest
uv run --python 3.12 ruff check src tests
```
