"""Observability: write every Interpreter Harness event as a JSONL trace."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


class Tracer:
    """Append each event as one JSONL line and optionally echo a concise console preview."""

    def __init__(self, path: Path, *, echo: bool = False, enabled: bool = True) -> None:
        self.path = path
        self.echo = echo
        self.enabled = enabled
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields: Any) -> None:
        if not self.enabled:
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event": event,
            **fields,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        if self.echo:
            preview = json.dumps(fields, ensure_ascii=False, default=str)
            if len(preview) > 240:
                preview = preview[:237] + "..."
            print(f"  [{event}] {preview}", flush=True)
