"""
cli/formatting.py
─────────────────
ANSI terminal formatting helpers and JSONL session audit logger for the CLI.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict

RST = "\033[0m"
CYAN = "\033[96m"
YLW = "\033[93m"
GRN = "\033[92m"
RED = "\033[91m"
GRY = "\033[90m"
BLD = "\033[1m"
MAG = "\033[95m"


def dim(text: Any) -> str:
    return f"{GRY}{text}{RST}"


def info(text: Any) -> str:
    return f"{CYAN}{text}{RST}"


def warn(text: Any) -> str:
    return f"{YLW}{text}{RST}"


def ok(text: Any) -> str:
    return f"{GRN}{text}{RST}"


def err(text: Any) -> str:
    return f"{RED}{text}{RST}"


def bold(text: Any) -> str:
    return f"{BLD}{text}{RST}"


def mag(text: Any) -> str:
    return f"{MAG}{text}{RST}"


class SessionLogger:
    """Lightweight JSONL audit logger writing to the configured session log directory."""

    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"session_{ts}.jsonl"

    def write(self, event: str, data: Dict[str, Any]) -> None:
        entry = {"ts": datetime.datetime.now().isoformat(), "event": event, **data}
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        except Exception:
            pass
