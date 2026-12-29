"""Execution environment: workspace sandbox for all agent file operations."""
from __future__ import annotations

from pathlib import Path
from typing import Any

MAX_READ_CHARS = 50_000
MAX_WRITE_CHARS = 250_000
MAX_LISTED_FILES = 200


class Sandbox:
    """Path-based sandbox: all workspace file IO stays inside the configured directory."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    def resolve(self, path: str) -> Path:
        """Block path traversal (../) and symlinks escaping the workspace."""
        target = (self.workspace / path).resolve()
        if not target.is_relative_to(self.workspace):
            raise ValueError(f"Path '{path}' is outside the sandbox")
        return target

    def relative(self, path: Path) -> str:
        return path.relative_to(self.workspace).as_posix()

    def list_files(self) -> list[dict[str, Any]]:
        files: list[dict[str, Any]] = []
        for path in sorted(self.workspace.rglob("*")):
            if path.is_file():
                files.append({"path": self.relative(path), "bytes": path.stat().st_size})
                if len(files) >= MAX_LISTED_FILES:
                    break
        return files

    def read_text(self, path: str) -> str:
        target = self.resolve(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: '{path}'")
        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"File '{path}' is not UTF-8 text") from exc
        if len(content) > MAX_READ_CHARS:
            return content[:MAX_READ_CHARS] + f"\n... [truncated at {MAX_READ_CHARS} chars]"
        return content

    def write_text(self, path: str, content: str) -> str:
        if len(content) > MAX_WRITE_CHARS:
            raise ValueError(f"Content too large (max {MAX_WRITE_CHARS} chars)")
        target = self.resolve(path)
        if target == self.workspace or target.is_dir():
            raise ValueError(f"'{path}' is not a valid file path")
        target.parent.mkdir(parents=True, exist_ok=True)
        written = target.write_text(content, encoding="utf-8")
        return f"Wrote {written} chars to {self.relative(target)}"
