"""Pydantic v2 configuration models and YAML loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import dotenv_values, find_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from news_monitor.models import ConfigError


class _StrictConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MonitorConfig(_StrictConfigModel):
    report_title: str
    product_category: str
    lookback_days: int = Field(default=7, ge=1)
    output_language: str = "English"
    group_by: Literal["country", "theme", "country_then_theme"] = "country"
    max_articles_to_extract: int = Field(default=150, ge=1)


class CountryConfig(_StrictConfigModel):
    code: str
    name: str
    language: str
    gdelt_source_country: str


class SearchConfig(_StrictConfigModel):
    keywords: list[str] = Field(min_length=1)
    exclude_keywords: list[str] = Field(default_factory=list)


class RelevanceCriteriaConfig(_StrictConfigModel):
    include_themes: list[str] = Field(min_length=1)
    exclude_rules: list[str] = Field(default_factory=list)


class GoogleNewsRssConfig(_StrictConfigModel):
    enabled: bool = True


class RssFeedConfig(_StrictConfigModel):
    name: str
    url: str
    country: str = "GLOBAL"


class GdeltConfig(_StrictConfigModel):
    enabled: bool = True
    max_records_per_query: int = Field(default=75, ge=1, le=250)
    request_delay_seconds: float = Field(default=5.0, ge=0.0)


class GnewsConfig(_StrictConfigModel):
    enabled: bool = False


class SourcesConfig(_StrictConfigModel):
    google_news_rss: GoogleNewsRssConfig = Field(default_factory=GoogleNewsRssConfig)
    rss_feeds: list[RssFeedConfig] = Field(default_factory=list)
    gdelt: GdeltConfig = Field(default_factory=GdeltConfig)
    gnews: GnewsConfig = Field(default_factory=GnewsConfig)


class LlmConfig(_StrictConfigModel):
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    pass1_thinking: bool = False
    pass2_thinking: bool = False
    pass1_batch_size: int = Field(default=10, ge=1)
    max_article_chars: int = Field(default=4000, ge=200)
    request_timeout_seconds: int = Field(default=60, ge=1)
    max_retries: int = Field(default=3, ge=0)


class PdfConfig(_StrictConfigModel):
    output_dir: str = "./output"
    filename_pattern: str = "market_brief_{date}.pdf"
    target_pages: int = Field(default=2, ge=1)
    generate_empty_report: bool = True


class AppConfig(_StrictConfigModel):
    monitor: MonitorConfig
    countries: list[CountryConfig] = Field(min_length=1)
    search: SearchConfig
    relevance_criteria: RelevanceCriteriaConfig
    sources: SourcesConfig
    llm: LlmConfig
    pdf: PdfConfig


class RuntimeSecrets(BaseModel):
    """Runtime API secrets with masked repr/str output."""

    deepseek_api_key: str | None = None
    gnews_api_key: str | None = None

    @staticmethod
    def _masked_repr(value: str | None) -> str:
        return "None" if value is None else "'***'"

    def __repr__(self) -> str:
        return (
            "RuntimeSecrets("
            f"deepseek_api_key={self._masked_repr(self.deepseek_api_key)}, "
            f"gnews_api_key={self._masked_repr(self.gnews_api_key)})"
        )

    def __str__(self) -> str:
        return repr(self)


def load_config(
    config_path: str | Path,
    *,
    env_path: str | Path | None = None,
    require_deepseek_key: bool = False,
) -> tuple[AppConfig, RuntimeSecrets]:
    """Load and validate YAML configuration plus runtime secrets from environment."""

    path = Path(config_path)
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    if not path.is_file():
        raise ConfigError(f"Configuration path is not a file: {path}")

    try:
        file_contents = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Unable to read configuration file {path}: {exc}") from exc

    try:
        raw_data = yaml.safe_load(file_contents)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in configuration file {path}: {exc}") from exc

    if not isinstance(raw_data, dict):
        raise ConfigError(f"Configuration file {path} must contain a YAML mapping at top level")

    try:
        config = AppConfig.model_validate(raw_data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {path}: {exc}") from exc

    if env_path is not None:
        env_file: str | Path | None = env_path
    else:
        found_env = find_dotenv(usecwd=True)
        if found_env:
            env_file = found_env
        else:
            config_dir_env = path.resolve().parent / ".env"
            env_file = config_dir_env if config_dir_env.is_file() else None

    dotenv_data: dict[str, str | None] = {}
    if env_file is not None:
        dotenv_data = dict(dotenv_values(env_file))

    def _resolve_secret(name: str) -> str | None:
        if name in os.environ:
            value = os.environ[name].strip()
        else:
            raw_value = dotenv_data.get(name)
            value = raw_value.strip() if raw_value is not None else ""
        return value or None

    deepseek_key = _resolve_secret("DEEPSEEK_API_KEY")
    gnews_key = _resolve_secret("GNEWS_API_KEY")

    if require_deepseek_key and deepseek_key is None:
        raise ConfigError("DEEPSEEK_API_KEY is missing or blank")

    return config, RuntimeSecrets(deepseek_api_key=deepseek_key, gnews_api_key=gnews_key)
