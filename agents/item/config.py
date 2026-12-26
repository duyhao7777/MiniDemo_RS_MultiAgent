"""Central configuration for the item agent (environment variables + paths)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

AGENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AGENT_DIR.parents[1]
DEFAULT_CATALOG_PATH = REPO_ROOT / "data" / "items.csv"
DEFAULT_ARTIFACT_PATH = REPO_ROOT / "data" / "artifacts" / "item_vector_space.json"

load_dotenv(AGENT_DIR / ".env")

MISSING_API_KEY_MESSAGE = (
    "Missing GEMINI_API_KEY.\n"
    "Create agents/item/.env from agents/item/.env.example, fill in the API key "
    "(or export GEMINI_API_KEY), then run again."
)


@dataclass(frozen=True)
class Config:
    """Single source of configuration for model, budget, memory, sandbox and paths."""

    model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    api_key: str | None = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    )

    # Agent loop termination limits
    max_steps: int = 8
    max_tool_calls: int = 12
    max_tokens: int = 60_000
    max_repeated_tool_calls: int = 3
    max_verify_failures: int = 3

    # Memory / context
    max_observation_chars: int = 5_000
    compact_after_messages: int = 24
    keep_recent_messages: int = 6

    # Catalog + shared vector space artifact (the user agent reuses this artifact)
    catalog_path: Path = DEFAULT_CATALOG_PATH
    artifact_path: Path = DEFAULT_ARTIFACT_PATH

    # Execution environment & observability
    workspace: Path = field(default_factory=lambda: AGENT_DIR / "workspace")
    runs_dir: Path = field(default_factory=lambda: AGENT_DIR / ".runs")
    echo_trace: bool = True

    # Guardrail: tools that need explicit user approval (an approver must be passed)
    approval_required: frozenset[str] = frozenset()
