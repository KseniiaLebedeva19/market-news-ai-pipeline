"""Module entry point for ``python -m news_monitor``."""

from __future__ import annotations

from news_monitor.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
