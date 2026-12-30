"""Structured output: extract a Pydantic FinalAnswer from the finished run."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage

from ..memory import transcript
from ..prompts import FINAL_EXTRACTION_SYSTEM_PROMPT, finalization_user_prompt
from ..schemas import FinalAnswer


def extract_final_answer(
    model: Any, task: str, messages: list[AnyMessage], final_message: str
) -> tuple[FinalAnswer, Any | None]:
    """Call the model once with the FinalAnswer schema; return (answer, raw message)."""
    structured = model.with_structured_output(FinalAnswer, include_raw=True)
    raw = structured.invoke(
        [
            SystemMessage(content=FINAL_EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(
                content=finalization_user_prompt(
                    task, transcript(messages, max_chars=14_000), final_message
                )
            ),
        ]
    )

    # LangChain returns {raw, parsed, parsing_error} when include_raw=True.
    if isinstance(raw, dict) and "parsed" in raw:
        parsed = raw.get("parsed")
        raw_message = raw.get("raw")
        parsing_error = raw.get("parsing_error")
    else:
        parsed, raw_message, parsing_error = raw, None, None

    if parsing_error is not None:
        raise ValueError(str(parsing_error))
    if parsed is None:
        raise ValueError("Structured output returned no parsed result")
    return FinalAnswer.model_validate(parsed), raw_message
