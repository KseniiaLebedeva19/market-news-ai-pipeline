import os
from pathlib import Path

import pytest

from news_monitor.config import ConfigError, RuntimeSecrets, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


def test_loads_repo_default_config() -> None:
    config, secrets = load_config(CONFIG_PATH, env_path=Path("/nonexistent/.env"))

    assert config.monitor.report_title == "Weekly Market News Brief"
    assert config.monitor.product_category == "Consumer Energy Storage & Home Batteries"
    assert config.monitor.lookback_days == 7
    assert config.monitor.output_language == "English"
    assert config.monitor.group_by == "country"
    assert config.monitor.max_articles_to_extract == 150

    assert [country.code for country in config.countries] == ["GB", "DE"]
    assert config.countries[0].name == "United Kingdom"
    assert config.countries[0].language == "en"
    assert config.countries[0].gdelt_source_country == "UK"
    assert config.countries[1].name == "Germany"
    assert config.countries[1].language == "de"
    assert config.countries[1].gdelt_source_country == "GM"

    assert config.search.keywords == [
        "home battery",
        "residential energy storage",
        "solar storage subsidy",
    ]
    assert config.search.exclude_keywords == ["stock tip", "sponsored"]

    assert config.relevance_criteria.include_themes == [
        "Regulation & Subsidies",
        "Competitor Launches & Pricing",
        "M&A & Partnerships",
        "Supply Chain & Tariffs",
    ]
    assert len(config.relevance_criteria.exclude_rules) == 2

    assert config.sources.google_news_rss.enabled is True
    assert len(config.sources.rss_feeds) == 1
    assert config.sources.rss_feeds[0].name == "Energy Storage News"
    assert config.sources.rss_feeds[0].url == "https://www.energy-storage.news/feed/"
    assert config.sources.rss_feeds[0].country == "GLOBAL"
    assert config.sources.gdelt.enabled is True
    assert config.sources.gdelt.max_records_per_query == 75
    assert config.sources.gdelt.request_delay_seconds == 5.0
    assert config.sources.gnews.enabled is False

    assert config.llm.model == "deepseek-flash"
    assert config.llm.base_url == "https://api.deepseek.com"
    assert config.llm.pass1_thinking is False
    assert config.llm.pass2_thinking is False
    assert config.llm.pass1_batch_size == 10
    assert config.llm.max_article_chars == 4000
    assert config.llm.request_timeout_seconds == 60
    assert config.llm.max_retries == 3

    assert config.pdf.output_dir == "./output"
    assert config.pdf.filename_pattern == "market_brief_{date}.pdf"
    assert config.pdf.target_pages == 2
    assert config.pdf.generate_empty_report is True
    assert isinstance(secrets, RuntimeSecrets)


def test_missing_config_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml", env_path=tmp_path / ".env")


def test_malformed_yaml_raises_config_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("monitor: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_config(bad, env_path=tmp_path / ".env")


def test_invalid_group_by_raises_config_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        CONFIG_PATH.read_text(encoding="utf-8").replace('group_by: "country"', 'group_by: "bad"'),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Invalid configuration"):
        load_config(bad, env_path=tmp_path / ".env")


def test_empty_countries_raises_config_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    text = CONFIG_PATH.read_text(encoding="utf-8")
    start = text.index("countries:")
    end = text.index("search:")
    bad.write_text(text[:start] + "countries: []\n\n" + text[end:], encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid configuration"):
        load_config(bad, env_path=tmp_path / ".env")


def test_require_deepseek_key_missing_or_blank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="DEEPSEEK_API_KEY"):
        load_config(
            CONFIG_PATH,
            env_path=tmp_path / ".env",
            require_deepseek_key=True,
        )

    monkeypatch.setenv("DEEPSEEK_API_KEY", "   ")
    with pytest.raises(ConfigError, match="DEEPSEEK_API_KEY"):
        load_config(
            CONFIG_PATH,
            env_path=tmp_path / ".env",
            require_deepseek_key=True,
        )


def test_env_file_loads_secret_without_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DEEPSEEK_API_KEY=sk-from-file\nGNEWS_API_KEY=gnews-file\n", encoding="utf-8"
    )

    _, secrets = load_config(CONFIG_PATH, env_path=env_file, require_deepseek_key=True)
    assert secrets.deepseek_api_key == "sk-from-file"
    assert secrets.gnews_api_key == "gnews-file"
    assert "DEEPSEEK_API_KEY" not in os.environ
    assert "GNEWS_API_KEY" not in os.environ

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-os")
    _, secrets = load_config(CONFIG_PATH, env_path=env_file)
    assert secrets.deepseek_api_key == "sk-from-os"


def test_default_env_discovery_from_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / ".env").write_text(
        "DEEPSEEK_API_KEY=sk-from-cwd\nGNEWS_API_KEY=gnews-cwd\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    _, secrets = load_config(config_file, require_deepseek_key=True)
    assert secrets.deepseek_api_key == "sk-from-cwd"
    assert secrets.gnews_api_key == "gnews-cwd"
    assert "DEEPSEEK_API_KEY" not in os.environ


def test_default_env_discovery_from_config_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)
    work_dir = tmp_path / "work"
    config_dir = tmp_path / "cfg"
    work_dir.mkdir()
    config_dir.mkdir()
    config_file = config_dir / "config.yaml"
    config_file.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    (config_dir / ".env").write_text("DEEPSEEK_API_KEY=sk-from-config-dir\n", encoding="utf-8")
    monkeypatch.setattr("news_monitor.config.find_dotenv", lambda usecwd=False: "")
    monkeypatch.chdir(work_dir)

    _, secrets = load_config(config_file, require_deepseek_key=True)
    assert secrets.deepseek_api_key == "sk-from-config-dir"
    assert "DEEPSEEK_API_KEY" not in os.environ


def test_runtime_secrets_masks_keys_in_repr_and_str() -> None:
    secrets = RuntimeSecrets(
        deepseek_api_key="sk-super-secret-value",
        gnews_api_key="gnews-super-secret-value",
    )
    for rendered in (repr(secrets), str(secrets)):
        assert "sk-super-secret-value" not in rendered
        assert "gnews-super-secret-value" not in rendered
        assert "***" in rendered

    empty = RuntimeSecrets()
    assert "deepseek_api_key=None" in repr(empty)
    assert "gnews_api_key=None" in repr(empty)
