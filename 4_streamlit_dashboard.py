"""Backward-compatible launcher delegating to the canonical app.py entrypoint."""

from __future__ import annotations

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().with_name("app.py")), run_name="__main__")
