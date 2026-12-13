"""Allow running the application with ``python -m akari``."""

from __future__ import annotations

from akari.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
