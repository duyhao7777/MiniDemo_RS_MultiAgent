"""Domain refinement task: objective code verification and workspace artifact reader."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from domain_specific_agent.schemas import DomainResult
from domain_specific_agent.tools.domain_tools import refined_output_path


def verify_refined_artifact(
    workspace: Path,
    expected: DomainResult,
    query: str,
    top_k: int,
    eligible_ids: set[str],
) -> tuple[bool, str]:
    """Objective completion criteria checked in code against the written workspace artifact."""
    rel_path = refined_output_path(expected.domain, query, top_k, expected.mode)
    path = workspace / rel_path
    if not path.is_file():
        return False, f"Artifact {rel_path} not found in workspace"

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Artifact {rel_path} is unreadable or invalid JSON: {exc}"

    problems: list[str] = []
    if raw.get("domain") != expected.domain:
        problems.append(f"domain mismatch: {raw.get('domain')!r} != {expected.domain!r}")
    if raw.get("mode") != expected.mode:
        problems.append(f"mode mismatch: {raw.get('mode')!r} != {expected.mode!r}")
    if raw.get("status") != expected.status:
        problems.append(f"status mismatch: {raw.get('status')!r} != {expected.status!r}")

    items = raw.get("items")
    if not isinstance(items, list):
        problems.append("items must be a list")
    else:
        if len(items) > top_k:
            problems.append(f"selected items ({len(items)}) exceed top_k ({top_k})")
        ids = [it.get("item_id") for it in items if isinstance(it, dict)]
        if len(ids) != len(set(ids)):
            problems.append("duplicate item_id in artifact")
        invalid_ids = [iid for iid in ids if iid not in eligible_ids]
        if invalid_ids:
            problems.append(f"non-eligible or hallucinated item_ids: {invalid_ids}")
        expected_ids = [it.item_id for it in expected.items]
        if ids != expected_ids:
            problems.append(f"item order mismatch: {ids} != {expected_ids}")

    if problems:
        return False, f"Artifact {rel_path} failed verification: {'; '.join(problems)}"

    return (
        True,
        f"Artifact {rel_path} verified: domain={expected.domain}, mode={expected.mode}, "
        f"status={expected.status}, selected={len(expected.items)} eligible items.",
    )


def read_refined_artifact(
    workspace: Path,
    domain: str,
    query: str,
    top_k: int,
    mode: str = "",
) -> dict[str, Any]:
    """Read a verified refinement artifact JSON back from the workspace."""
    rel_path = refined_output_path(domain, query, top_k, mode)
    path = workspace / rel_path
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read artifact {rel_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Invalid artifact {rel_path}: expected JSON object")
    return data
