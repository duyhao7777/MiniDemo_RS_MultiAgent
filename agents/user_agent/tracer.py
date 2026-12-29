"""Structured JSONL observability tracer for the User Agent with PII/secret redaction."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from agents.user_agent.privacy import redact_payload_for_trace


def new_run_id() -> str:
    """Generate a compact sortable UTC run identifier."""
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]


class UserAgentTracer:
    """Append redacted JSONL trace events when `trace_dir` is configured.

    By default, `trace_dir=None` (no files written) and `echo_trace=False`
    (silent stdout) so downstream callers such as the Manager Agent are not
    polluted by console output.
    """

    def __init__(
        self,
        trace_dir: Optional[str | Path] = None,
        *,
        run_id: Optional[str] = None,
        echo_trace: bool = False,
    ) -> None:
        self.run_id = run_id or new_run_id()
        self.echo_trace = bool(echo_trace)
        self.path: Optional[Path] = (
            Path(trace_dir) / f"{self.run_id}.jsonl" if trace_dir is not None else None
        )
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def trace_path(self) -> Optional[str]:
        return str(self.path) if self.path is not None else None

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        """Redact `fields`, append one JSONL event (if enabled), and optionally echo."""
        safe_fields = redact_payload_for_trace(fields)
        record: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "event": event,
            **safe_fields,
        }

        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

        if self.echo_trace:
            preview = json.dumps(safe_fields, ensure_ascii=False, default=str)
            if len(preview) > 240:
                preview = preview[:237] + "..."
            print(f"  [{event}] {preview}", flush=True)

        return record
