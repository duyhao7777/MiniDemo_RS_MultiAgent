"""Structured output extraction with raw JSON fallback and transient fast-fail."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import BaseMessage
from pydantic import ValidationError

from ..guardrails import detect_language, is_transient_error
from ..memory import text_of
from ..schemas import InterpretedRequest, InterpreterInput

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


def invoke_structured_request(
    model: Any,
    messages: list[BaseMessage],
    inp: InterpreterInput,
    *,
    method: str = "json_schema",
) -> tuple[InterpretedRequest, Any | None, bool]:
    """Invoke model for an ``InterpretedRequest`` returning ``(request, raw_msg, used_raw_fallback)``.

    Skips raw retry on transient server/network errors (429/503/timeout) to avoid double wait.
    """
    # Strategy 1: Native structured output (supports include_raw when available)
    try:
        structured = model.with_structured_output(
            InterpretedRequest,
            method=method,
        )
        parsed = structured.invoke(messages)
        if isinstance(parsed, dict) and "parsed" in parsed and "raw" in parsed:
            if parsed.get("parsing_error"):
                raise ValueError(str(parsed["parsing_error"]))
            req = parsed["parsed"]
            raw_msg = parsed["raw"]
            if isinstance(req, InterpretedRequest):
                return req, raw_msg, False
            return InterpretedRequest.model_validate(req), raw_msg, False
        if isinstance(parsed, InterpretedRequest):
            return parsed, None, False
        if isinstance(parsed, dict):
            return InterpretedRequest.model_validate(parsed), None, False
    except Exception as exc:
        if is_transient_error(exc):
            logger.warning(
                "Interpreter transient error (%s); skipping raw JSON retry to avoid double wait.",
                exc,
            )
            raise
        logger.warning(
            "Interpreter structured output (%s) failed, retrying raw JSON parse: %s",
            method,
            exc,
        )

    # Strategy 2: Raw invoke + defensive JSON fence extraction
    raw_msg = model.invoke(messages)
    raw_text = text_of(getattr(raw_msg, "content", raw_msg))
    json_payload = _extract_json_object(raw_text)
    try:
        return InterpretedRequest.model_validate_json(json_payload), raw_msg, True
    except ValidationError as exc:
        data = json.loads(json_payload)
        if not isinstance(data, dict):
            raise ValueError("Interpreter response JSON is not an object.") from exc
        data.setdefault("raw_query", inp.user_message.strip())
        data.setdefault("rewritten_query", inp.user_message.strip())
        data.setdefault("search_query", inp.user_message.strip())
        data.setdefault("language", detect_language(inp.user_message))
        return InterpretedRequest.model_validate(data), raw_msg, True
