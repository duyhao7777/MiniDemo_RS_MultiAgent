"""Finalizer prompt for summarizing verified domain refinement results."""
from __future__ import annotations

FINAL_EXTRACTION_SYSTEM_PROMPT = (
    "<role>\n"
    "Summarize the completed Domain-Specific Agent run strictly from verified tool observations.\n"
    "</role>\n"
    "<rules>\n"
    "1. Never invent item IDs, attributes, or scores.\n"
    "2. Report only verified mode, status, active rules, selected items, and output file path.\n"
    "</rules>"
)


def build_finalizer_prompt(query: str, mode: str, status: str, selected_ids: list[str], output_path: str) -> str:
    return (
        f"<task>{query}</task>\n"
        f"<result mode=\"{mode}\" status=\"{status}\" output_path=\"{output_path}\">\n"
        f"selected_ids={selected_ids}\n"
        "</result>"
    )
