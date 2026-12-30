"""Central configuration for the Interpreter agent (env vars, budgets, paths)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

AGENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AGENT_DIR.parents[1]

# Load root .env first, then optional agent-local .env without overriding process env vars.
load_dotenv(REPO_ROOT / ".env", override=False)
load_dotenv(AGENT_DIR / ".env", override=False)

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_REASONING_EFFORT = "low"


@dataclass(frozen=True)
class Config:
    """Single source of configuration for model, loop limits, memory, and observability."""

    provider: str = field(
        default_factory=lambda: os.getenv("INTERPRETER_PROVIDER") or os.getenv("LLM_PROVIDER") or "auto"
    )
    model: str = field(
        default_factory=lambda: (
            os.getenv("INTERPRETER_MODEL")
            or os.getenv("GEMINI_MODEL")
            or os.getenv("OPENAI_MODEL")
            or os.getenv("MODEL")
            or DEFAULT_GEMINI_MODEL
        )
    )
    api_key: str | None = field(
        default_factory=lambda: (
            os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("API_KEY")
        )
    )
    base_url: str = field(
        default_factory=lambda: (
            os.getenv("GEMINI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("BASE_URL")
            or DEFAULT_GEMINI_BASE_URL
        )
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("INTERPRETER_TEMPERATURE", "0.0"))
    )
    reasoning_effort: str | None = field(
        default_factory=lambda: _normalize_reasoning_effort(
            os.getenv("INTERPRETER_REASONING_EFFORT", DEFAULT_REASONING_EFFORT)
        )
    )
    timeout_s: float = field(
        default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "15"))
    )
    max_retries: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "1"))
    )
    structured_method: str = "json_schema"

    # Harness loop termination & repair budget
    max_steps: int = 3
    max_tokens: int = 20_000
    max_verify_failures: int = 2

    # Memory / context window
    history_window: int = 6
    max_history_chars: int = 4_000
    max_items_in_context: int = 10

    # Observability (JSONL trace)
    runs_dir: Path = field(default_factory=lambda: AGENT_DIR / ".runs")
    echo_trace: bool = False
    enable_trace: bool = True


def _normalize_reasoning_effort(raw: str | None) -> str | None:
    cleaned = (raw or "").strip().lower()
    if cleaned in ("", "default", "unset", "none"):
        return None
    return cleaned
