# **Technical Specification: Market News Monitor**

## **1\. Objective & Pipeline Overview**

A lightweight, deterministic Python CLI pipeline that collects weekly market news for configured countries and a target product category, extracts full article text, runs a two-pass LLM workflow on DeepSeek (deepseek-flash), and outputs a clean 1–2 page executive PDF brief to a local folder.  
**End-to-End Flow:**

1. **Trigger:** Manual CLI launch or scheduled weekly run (cron / Task Scheduler / GitHub Actions), defaulting to a rolling 7-day window.  
2. **Configuration Load:** Reads config.yaml (countries, category, keywords, sources, event themes) and .env (DEEPSEEK\_API\_KEY, optional GNEWS\_API\_KEY).  
3. **Deterministic Ingestion & Extraction:** Pulls candidate articles from RSS feeds and free News APIs, filters to the last 7 days, deduplicates URLs/titles, and extracts full body text via trafilatura.  
4. **LLM Pass 1 (Filter & Classify):** Evaluates each article (or small batch) against the config using deepseek-flash in non-thinking JSON mode to discard noise and tag relevant items by country and event theme.  
5. **LLM Pass 2 (Synthesize Brief):** Synthesizes all relevant articles into a structured executive summary grouped by country and/or event theme using deepseek-flash.  
6. **PDF Output & Run Logs:** Renders an HTML/CSS brief into a local PDF with clickable citations and publication dates, and writes structured error and token-usage logs.

## **2\. Recommended Free Tech Stack**

| Layer | Recommended Tool | Why It Fits | Key Caveats / Notes |
| :---- | :---- | :---- | :---- |
| **Runtime** | Python 3.11+ | Native typing, httpx, modern packaging | WeasyPrint 67+ requires Python 3.10 or higher |
| **RSS Ingestion** | feedparser \+ httpx | Parses Google News RSS and trade RSS/Atom feeds with zero API keys | Enforce the 7-day date cutoff client-side; resolve Google News redirect URLs before scraping |
| **Free News API (Primary)** | **GDELT DOC 2.0 API** | 100% free, no API key required, commercial-friendly, covers 65+ languages, supports timespan=7d and up to 250 records/query | Returns headlines, URLs, and metadata only (no body text), and throttles heavy traffic (\~1 request every 5 seconds with retry) |
| **Free News API (Optional)** | **GNews API** (/api/v4/search) | Easy country/language search, 100 req/day free, last 30 days | Free tier is **non-commercial only**, caps at 10 articles/request, has a 12-hour delay, and truncates content to 250 characters |
| **Full-Text Extraction** | trafilatura (v2.4+) | High-precision main-text and metadata extraction with built-in readability/jusText fallbacks | Fall back gracefully to RSS/API snippet when a URL is paywalled or blocks automated requests |
| **LLM Client** | openai SDK (base\_url="\[https\://api.deepseek.com\](https\://api.deepseek.com)") | Official OpenAI-compatible client for DeepSeek API | Target model ID: deepseek-flash (currently backed by DeepSeek-V4.1-Flash-1214, 1M context window, 384K max output) |
| **Validation** | pydantic (v2) | Enforces strict schemas for config, Pass 1 output, and Pass 2 output | Catches malformed LLM JSON before PDF rendering |
| **PDF Generation** | jinja2 \+ weasyprint (v70+) | Clean HTML/CSS executive layout, automatic pagination, clickable \<a href\> links | Requires system Pango/Cairo libs; use fpdf2 as a pure-Python fallback if system deps are restricted |

## **3\. Project Structure & CLI Interface**

### **Directory Layout**

```
market-news-monitor/
├── config.yaml                  # Countries, category, themes, feeds, LLM & PDF settings
├── .env                         # DEEPSEEK_API_KEY=... (gitignored)
├── pyproject.toml               # Dependencies and entry point
├── src/
│   └── news_monitor/
│       ├── cli.py               # Entry point (argparse / typer)
│       ├── config.py            # Pydantic config loader
│       ├── models.py            # Shared dataclasses / Pydantic models
│       ├── ingest/
│       │   ├── rss.py           # Trade feeds + Google News RSS
│       │   ├── gdelt.py         # GDELT DOC 2.0 client with polite pacing
│       │   └── gnews.py         # Optional GNews API adapter
│       ├── extract.py           # URL normalization, dedupe, trafilatura extraction
│       ├── llm/
│       │   ├── client.py        # DeepSeek wrapper, retries, token/cost tracker
│       │   ├── filter_pass.py   # Pass 1: relevance filtering & tagging
│       │   └── summary_pass.py  # Pass 2: executive synthesis
│       ├── pdf/
│       │   ├── renderer.py      # Jinja2 -> WeasyPrint PDF builder
│       │   └── template.html    # Print-styled 1–2 page executive brief template
│       └── logging_utils.py     # Structured error log & token usage log writers
├── output/                      # Generated PDFs (e.g., market_brief_2026-12-20.pdf)
└── logs/
    ├── pipeline.log             # Operational & error log (rotating)
    └── token_usage.jsonl        # Per-call and per-run DeepSeek token & cost metrics
```

### **CLI Usage**

```sh
# Default manual run (uses config.yaml, looks back 7 days, outputs to ./output/)
python -m news_monitor run --config config.yaml

# Override lookback window or output directory
python -m news_monitor run --config config.yaml --days 7 --output-dir ./output

# Dry run (fetches and extracts articles, skips LLM calls and PDF output)
python -m news_monitor run --config config.yaml --dry-run
```

**Weekly Automation Example (cron — every Monday at 07:00):**

```
0 7 * * 1 cd /path/to/market-news-monitor && .venv/bin/python -m news_monitor run --config config.yaml
```

## **4\. Configuration Schema (**config.yaml**)**

```
monitor:
  report_title: "Weekly Market News Brief"
  product_category: "Consumer Energy Storage & Home Batteries"
  lookback_days: 7
  output_language: "English"
  group_by: "country" # Options: "country", "theme", "country_then_theme"
  max_articles_to_extract: 150

countries:
  - code: "GB"
    name: "United Kingdom"
    language: "en"
    gdelt_source_country: "UK"
  - code: "DE"
    name: "Germany"
    language: "de"
    gdelt_source_country: "GM"

search:
  keywords:
    - "home battery"
    - "residential energy storage"
    - "solar storage subsidy"
  exclude_keywords:
    - "stock tip"
    - "sponsored"

relevance_criteria:
  include_themes:
    - "Regulation & Subsidies"
    - "Competitor Launches & Pricing"
    - "M&A & Partnerships"
    - "Supply Chain & Tariffs"
  exclude_rules:
    - "Generic consumer buying guides or product reviews"
    - "Routine daily stock price fluctuations without underlying business news"

sources:
  google_news_rss:
    enabled: true
  rss_feeds:
    - name: "Energy Storage News"
      url: "https://www.energy-storage.news/feed/"
      country: "GLOBAL"
  gdelt:
    enabled: true
    max_records_per_query: 75
    request_delay_seconds: 5.0
  gnews:
    enabled: false # Set true only if GNEWS_API_KEY is configured and use is compliant with plan

llm:
  model: "deepseek-flash"
  base_url: "https://api.deepseek.com"
  pass1_thinking: false       # Disabled for lowest cost & latency
  pass2_thinking: false       # Set true (reasoning_effort: "low") if deeper synthesis is desired
  pass1_batch_size: 10        # Articles evaluated per API call
  max_article_chars: 4000     # Truncate extracted body text to cap input tokens
  request_timeout_seconds: 60
  max_retries: 3

pdf:
  output_dir: "./output"
  filename_pattern: "market_brief_{date}.pdf"
  target_pages: 2
  generate_empty_report: true # Still emit a brief noting "No material events" when 0 pass
```

## **5\. Detailed Pipeline Stages & Data Contracts**

### **Stage 1: Deterministic News Collection**

All source adapters normalize items into a single RawArticle model:

```py
class RawArticle(BaseModel):
    article_id: str          # SHA-256 hash of canonical URL (first 12 chars)
    title: str
    url: str                 # Original link from source
    canonical_url: str | None = None
    source_name: str
    adapter: Literal["rss", "google_news_rss", "gdelt", "gnews"]
    published_at: datetime   # Normalized to UTC
    country_hint: str        # Country code from query/feed, or "GLOBAL"
    snippet: str = ""
```

* **Time Window Enforcement:** Immediately discard items where published\_at is older than now\_utc \- timedelta(days=lookback\_days). Never rely solely on upstream query parameters (such as Google News when:7d) to enforce date boundaries.  
* **Polite API Pacing:** Space GDELT DOC 2.0 requests by at least 5 seconds and handle HTTP 429 / "busy" responses with exponential backoff.

### **Stage 2: Deduplication & Full-Text Extraction**

1. **URL Resolution & Deduplication:** Strip tracking query params (utm\_\*, fbclid, etc.) and resolve redirect URLs. Deduplicate by canonical URL first, then collapse near-identical syndicated headlines (normalized lowercase similarity above 0.90) keeping the item with the earliest or cleanest source.  
2. **Full-Text Extraction:** Fetch up to max\_articles\_to\_extract unique URLs concurrently (bounded thread pool / async semaphore, e.g., 5 concurrent workers, 15s HTTP timeout, standard descriptive User-Agent). Extract clean main text using trafilatura.extract().  
3. **Graceful Fallback:** If download or extraction fails (HTTP 403/404, timeout, paywall, or fewer than 200 characters extracted), retain the article with text\_source="snippet\_fallback" using the RSS/API snippet and log a WARNING — do not abort the run.  
4. **Truncation:** Trim extracted text to max\_article\_chars (default 4,000 characters) to prevent unusually long articles from inflating token costs.

### **Stage 3: LLM Pass 1 — Relevance Filtering & Tagging**

* **Model & Mode:** deepseek-flash via \[https\://api.deepseek.com\](https\://api.deepseek.com) with response\_format={"type": "json\_object"}.  
* **Explicit Thinking Toggle:** Because DeepSeek V4.1 Flash enables thinking mode by default, explicitly pass extra\_body={"thinking": {"type": "disabled"}} for Pass 1 to keep latency and output token consumption minimal.  
* **Prompt Caching Optimization:** DeepSeek's Context Caching on Disk automatically caches repeated prefixes in 64-token blocks (\$0.003–\$0.006 per 1M cached input tokens vs. \$0.15–\$0.30 cache miss).  
* Keep the system message (instructions, product category, countries, include/exclude rules, and JSON schema) byte-identical across every Pass 1 batch call so calls 2..N hit the cache.  
* **JSON Guardrails:** Include the word "JSON" and an explicit output schema in the prompt, set generous max\_tokens (e.g., 4,096) to prevent mid-object truncation (finish\_reason \== "length"), and handle rare empty/whitespace-only responses by retrying once and logging an error if still invalid.

**Pass 1 Output Schema (**Pass1BatchResponse**):**

```json
{
  "results": [
    {
      "article_id": "a1b2c3d4e5f6",
      "is_relevant": true,
      "relevance_score": 4,
      "country": "Germany",
      "theme": "Regulation & Subsidies",
      "event_summary": "One-sentence factual summary of the concrete market event.",
      "reason": "Brief justification tied to config criteria."
    }
  ]
}
```

*Only articles with* is\_relevant \== true *and* relevance\_score \>= 3 *proceed to Pass 2\.*

### **Stage 4: LLM Pass 2 — Management Brief Synthesis**

* **Input:** All filtered articles (with article\_id, title, source\_name, published\_at, url, country, theme, and full\_text or truncated text). Because deepseek-flash has a 1M-token context window, all filtered weekly articles fit comfortably into a single synthesis call.  
* **Model & Mode:** deepseek-flash with response\_format={"type": "json\_object"} and extra\_body={"thinking": {"type": "disabled"}} by default (configurable via pass2\_thinking).  
* **Strict Citation Rule:** Instruct the model to reference **only** article\_id values present in the input payload. Python code resolves each article\_id back to the verified url, source\_name, and published\_at date before rendering — eliminating hallucinated links.  
* **Zero-Relevant-Events Edge Case:** If Pass 1 returns 0 relevant articles, skip Pass 2 entirely and render a concise 1-page "No Material Events Detected" brief listing the countries, date range, and total candidate articles scanned.

**Pass 2 Output Schema (**ExecutiveBrief**):**

```json
{
  "period_label": "13 Dec – 20 Dec 2026",
  "executive_highlights": [
    "3–5 concise bullet points capturing the week's highest-impact developments."
  ],
  "sections": [
    {
      "group_title": "Germany",
      "items": [
        {
          "headline": "Short management headline (max 12 words)",
          "theme": "Regulation & Subsidies",
          "summary": "2–3 crisp sentences covering what happened and why it matters.",
          "source_article_ids": ["a1b2c3d4e5f6"]
        }
      ]
    }
  ],
  "watch_items": [
    "Optional 1–2 short forward-looking items to monitor next week."
  ]
}
```

### **Stage 5: PDF Generation (Local Brief)**

* **Template:** Jinja2 HTML template styled with CSS Paged Media (@page { size: A4; margin: 16mm; }), rendered via WeasyPrint to output/market\_brief\_YYYY-MM-DD.pdf.  
* **1–2 Page Layout Structure:**  
  * **Header Bar:** Report title, product category, covered countries, reporting period (7-day range), and generation timestamp.  
  * **Executive Highlights Box:** 3–5 scannable bullets at the top of Page 1\.  
  * **Grouped News Sections:** Grouped per config.yaml (country, theme, or country\_then\_theme). Each item displays: bold headline, theme badge, 2–3 sentence summary, and inline clickable citations formatted as Source Name (DD MMM YYYY) linked via \<a href="..."\>.  
  * **Footer:** Page numbering (Page X of Y) and summary stats (X articles scanned · Y relevant events).  
* **Length Control:** Prompt Pass 2 to cap total items at 8–12 highest-impact developments (merging duplicate stories under a single item with multiple citations) so the PDF naturally fits 1–2 pages without cramped fonts.

## **6\. Observability: Token Usage & Error Logging**

### **1\. Token Usage Log (**logs/token\_usage.jsonl**)**

Every DeepSeek API response returns token counters under response.usage (prompt\_tokens, completion\_tokens, total\_tokens, prompt\_cache\_hit\_tokens, prompt\_cache\_miss\_tokens, and completion\_tokens\_details.reasoning\_tokens).  
Log one JSON line per API call plus a final run\_summary record per pipeline execution:

```json
{
  "timestamp": "2026-12-20T07:01:14Z",
  "run_id": "20261220_070000",
  "stage": "pass1_filter",
  "batch_index": 2,
  "model": "deepseek-flash",
  "thinking_enabled": false,
  "prompt_tokens": 6420,
  "prompt_cache_hit_tokens": 1152,
  "prompt_cache_miss_tokens": 5268,
  "completion_tokens": 410,
  "reasoning_tokens": 0,
  "total_tokens": 6830,
  "latency_ms": 1480,
  "estimated_cost_usd_peak": 0.00208
}
```

*Cost estimation references DeepSeek's published* deepseek-flash *rates per 1M tokens: cache hit \$0.003 off-peak / \$0.006 peak, cache miss \$0.15 off-peak / \$0.30 peak, output \$0.60 off-peak / \$1.20 peak.*

### **2\. Error & Operational Log (**logs/pipeline.log**)**

Use Python's standard logging module with a RotatingFileHandler (e.g., 5 MB max, 5 backups) plus console output.

| Failure Scenario | Handling Strategy | Log Level | Exit Behavior |
| :---- | :---- | :---- | :---- |
| Missing config.yaml or DEEPSEEK\_API\_KEY | Fail fast with clear message | CRITICAL | Exit code 1 |
| Single RSS feed or News API fails / times out | Retry up to 3x with backoff; skip failed source and continue | ERROR | Continue run |
| All news sources return 0 articles | Log warning; generate empty brief if configured | WARNING | Exit code 0 |
| Article scrape fails (403, timeout, paywall) | Fall back to RSS/API snippet; track fallback count | WARNING | Continue run |
| DeepSeek HTTP 429 / 500 / timeout | Exponential backoff retry (up to max\_retries) | WARNING / ERROR | Skip batch if exhausted (Pass 1); abort if Pass 2 fails |
| DeepSeek HTTP 401 (auth) or 402 (insufficient balance) | Do not retry; fail immediately | CRITICAL | Exit code 2 |
| Malformed / empty JSON from LLM | Retry once with stricter reminder; log raw response snippet | ERROR | Skip failed batch (Pass 1); abort if Pass 2 fails |
| PDF write error (permissions / invalid path) | Save fallback JSON brief to output/ alongside error trace | CRITICAL | Exit code 3 |

## **7\. Acceptance Criteria (Definition of Done)**

1. **Single-Command Execution:** Running python \-m news\_monitor run \--config config.yaml completes end-to-end with only DEEPSEEK\_API\_KEY set in .env (using Google News RSS \+ custom RSS \+ GDELT with zero paid news subscriptions).  
2. **Strict 7-Day Window:** Every cited article in the output PDF falls within the configured lookback\_days range.  
3. **Full-Text Enrichment:** At least 70% of non-paywalled candidate URLs extract full article body text via trafilatura, with automatic snippet fallback for failed extractions.  
4. **Verified Two-Pass DeepSeek Flow:** Pass 1 and Pass 2 both call deepseek-flash with structured JSON validation, zero hallucinated URLs (all links resolved deterministically by article\_id), and thinking mode disabled by default.  
5. **Executive PDF Quality:** Output PDF saves to ./output/market\_brief\_YYYY-MM-DD.pdf, stays within 1–2 pages, groups items cleanly by configured dimension, and contains working clickable source links with publication dates.  
6. **Complete Observability:** Every run appends per-call and aggregated token/cache/cost metrics to logs/token\_usage.jsonl and logs all source/scrape/API failures to logs/pipeline.log without crashing on partial source errors.