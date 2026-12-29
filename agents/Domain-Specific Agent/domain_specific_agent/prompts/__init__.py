"""Prompts package: XML-structured system, planning, synthesis, and finalizer prompts."""
from .finalizer import FINAL_EXTRACTION_SYSTEM_PROMPT, build_finalizer_prompt
from .planner import build_plan_prompt, build_plan_schema
from .synthesis import SYNTH_SCHEMA, build_synth_prompt
from .system import SYSTEM_PROMPT, build_system_prompt

__all__ = [
    "SYSTEM_PROMPT",
    "build_system_prompt",
    "build_plan_prompt",
    "build_plan_schema",
    "SYNTH_SCHEMA",
    "build_synth_prompt",
    "FINAL_EXTRACTION_SYSTEM_PROMPT",
    "build_finalizer_prompt",
]
