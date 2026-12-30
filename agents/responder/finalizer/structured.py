"""Structured output extraction with raw JSON/plain-text fallback and transient fast-fail."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import BaseMessage
from pydantic import ValidationError

from ..completion import extract_mentioned_item_ids
from ..guardrails import default_followups, is_transient_error
from ..memory import text_of
from ..schemas import DraftedResponse, ResponderInput, ResponseMode

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> str:
    text = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        return fence_match.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def invoke_drafted_response(
    model: Any,
    messages: list[BaseMessage],
    inp: ResponderInput,
    mode: ResponseMode,
    *,
    method: str = "json_schema",
) -> tuple[DraftedResponse, Any | None, bool]:
    """Invoke model for a ``DraftedResponse`` returning ``(draft, raw_msg, used_raw_fallback)``."""
    # Strategy 1: Native structured output
    try:
        structured = model.with_structured_output(
            DraftedResponse,
            method=method,
        )
        parsed = structured.invoke(messages)
        if isinstance(parsed, dict) and "parsed" in parsed and "raw" in parsed:
            if parsed.get("parsing_error"):
                raise ValueError(str(parsed["parsing_error"]))
            draft = parsed["parsed"]
            raw_msg = parsed["raw"]
            if isinstance(draft, DraftedResponse):
                return draft, raw_msg, False
            return DraftedResponse.model_validate(draft), raw_msg, False
        if isinstance(parsed, DraftedResponse):
            return parsed, None, False
        if isinstance(parsed, dict):
            return DraftedResponse.model_validate(parsed), None, False
    except Exception as exc:
        if is_transient_error(exc):
            logger.warning(
                "Responder transient error (%s); skipping raw retry to avoid double wait.",
                exc,
            )
            raise
        logger.warning(
            "Responder structured output (%s) failed, retrying raw invoke: %s",
            method,
            exc,
        )

    # Strategy 2: Raw invoke -> JSON extraction -> fallback to plain text message
    raw_msg = model.invoke(messages)
    raw_text = text_of(getattr(raw_msg, "content", raw_msg)).strip()
    json_payload = _extract_json_object(raw_text)
    try:
        return DraftedResponse.model_validate_json(json_payload), raw_msg, True
    except (ValidationError, ValueError):
        try:
            data = json.loads(json_payload)
            if isinstance(data, dict) and data.get("message"):
                return DraftedResponse.model_validate(data), raw_msg, True
        except Exception:
            pass
        if not raw_text:
            raise ValueError("Responder LLM returned empty content.")
        return (
            DraftedResponse(
                message=raw_text,
                referenced_item_ids=extract_mentioned_item_ids(
                    raw_text, inp.recommended_items
                ),
                suggested_followups=default_followups(mode, inp.language),
            ),
            raw_msg,
            True,
        )
