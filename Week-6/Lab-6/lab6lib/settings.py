"""Paths and environment for Lab 6.

Values already set in the process environment win over `.env`, so a one-off
`AGENT_MODEL=... python3 03_agent.py` still works.
"""

from __future__ import annotations

import os
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = LAB_DIR / ".env"

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen2.5:7b"


def load_env(path: Path = ENV_PATH) -> None:
    """Read KEY=VALUE lines from `.env` into the environment."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key:
            os.environ.setdefault(key, value)


def base_url() -> str:
    load_env()
    return os.environ.get("AGENT_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def model_name() -> str:
    load_env()
    return os.environ.get("AGENT_MODEL", DEFAULT_MODEL)


def api_key() -> str:
    load_env()
    return os.environ.get("AGENT_API_KEY", "")
