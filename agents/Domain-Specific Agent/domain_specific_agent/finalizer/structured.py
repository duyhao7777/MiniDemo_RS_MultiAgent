"""Structured finalizer: assemble a verified FinalAnswer from DomainResult + artifact path."""
from __future__ import annotations

from domain_specific_agent.schemas import DomainResult, FinalAnswer


def build_final_answer(result: DomainResult, output_path: str = "") -> FinalAnswer:
    """Build a traceable FinalAnswer strictly from verified deterministic/validated results."""
    item_ids = [item.item_id for item in result.items]
    summary = (
        f"Domain '{result.domain}' ({result.domain_version}) completed mode '{result.mode}' "
        f"with status '{result.status}': selected {result.selected_count}/{result.eligible_count} "
        f"eligible items from {result.candidate_count} candidates."
    )
    evidence_lines: list[str] = [
        f"active_rules={list(result.active_rules)}",
        f"selected_ids={item_ids}",
    ]
    if result.rejection_summary:
        evidence_lines.append(f"rejected_count={len(result.rejection_summary)}")
    if result.warnings:
        evidence_lines.append(f"warnings={list(result.warnings)}")

    files = (output_path,) if output_path else ()
    return FinalAnswer(
        answer=summary,
        evidence=tuple(evidence_lines),
        files_written=files,
    )
