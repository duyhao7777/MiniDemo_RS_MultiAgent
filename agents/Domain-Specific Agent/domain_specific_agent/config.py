"""Central configuration for the Domain-Specific Agent (env, limits, paths)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .settings import read_settings

AGENT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DOMAIN_ID = "all_beauty"
DEFAULT_DATA_PATH = AGENT_DIR / "data" / "sample_items.json"

FallbackPolicy = Literal["strict", "rule_based_fallback"]

MISSING_API_KEY_MESSAGE = (
    "Missing GEMINI_API_KEY.\n"
    "Create .env from .env.example inside agents/Domain-Specific Agent/, "
    "fill in GEMINI_API_KEY and GEMINI_MODEL, then run again."
)


def _env_value(key: str, default: str = "") -> str:
    try:
        return read_settings().get(key, default).strip()
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    """Single source of configuration for model, domain, budget, memory, sandbox, and tracing."""

    # Domain selection (pluggable by domain_id or directory path)
    domain: str | Path = DEFAULT_DOMAIN_ID
    candidate_limit: int = 20
    fallback_policy: FallbackPolicy = "strict"

    # Model settings (read safely from .env or environment; never printed)
    model: str = field(default_factory=lambda: _env_value("GEMINI_MODEL", ""))
    api_key: str | None = field(default_factory=lambda: _env_value("GEMINI_API_KEY", "") or None)

    # Agent loop termination limits (bounded Model + Harness)
    max_steps: int = 6
    max_tool_calls: int = 10
    max_llm_calls: int = 2
    max_repeated_tool_calls: int = 3
    max_verify_failures: int = 3

    # Memory / context
    max_observation_chars: int = 6_000
    keep_recent_messages: int = 8

    # Execution environment & observability
    data_path: Path = DEFAULT_DATA_PATH
    workspace: Path = field(default_factory=lambda: AGENT_DIR / "workspace")
    runs_dir: Path = field(default_factory=lambda: AGENT_DIR / ".runs")
    echo_trace: bool = False

    # Guardrail: tools requiring explicit human approval
    approval_required: frozenset[str] = frozenset()
