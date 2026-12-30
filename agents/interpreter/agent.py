"""Interpreter agent implementation with structured output, rules, and fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import ValidationError

from .llm import build_gemini_chat_model
from .prompts import build_interpreter_messages
from .rules import apply_post_llm_rules, check_pre_llm_rules, detect_language
from .schemas import DomainContext, InterpretedRequest, InterpreterInput

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
_TRANSIENT_ERROR_MARKERS = (
    "503",
    "429",
    "502",
    "504",
    "service unavailable",
    "rate limit",
    "timed out",
    "timeout",
    "overloaded",
    "connection error",
)


def _is_transient_error(exc: Exception) -> bool:
    """Return True for server overload/timeout/rate-limit errors where raw retry wastes time."""
    status_code = getattr(exc, "status_code", None)
    if status_code in _TRANSIENT_STATUS_CODES:
        return True
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("timeout", "ratelimit", "connection", "internalserver")):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_ERROR_MARKERS)


def _extract_json_object(raw_text: str) -> str:
    """Strip markdown fences or surrounding prose to locate a JSON object."""
    text = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        return fence_match.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for chunk in content:
            if isinstance(chunk, str):
                parts.append(chunk)
            elif isinstance(chunk, dict) and "text" in chunk:
                parts.append(str(chunk["text"]))
        return "\n".join(parts)
    return str(content)


class InterpreterAgent:
    """Understands raw user messages and produces structured requests for Manager."""

    def __init__(
        self,
        llm: Optional[BaseChatModel] = None,
        *,
        default_domain: Optional[DomainContext] = None,
        history_window: int = 6,
        structured_method: str = "json_schema",
    ) -> None:
        self.llm = llm
        self.default_domain = default_domain or DomainContext()
        self.history_window = history_window
        self.structured_method = structured_method

    @classmethod
    def from_env(
        cls,
        *,
        default_domain: Optional[DomainContext] = None,
        history_window: int = 6,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        reasoning_effort: Optional[str] = None,
    ) -> "InterpreterAgent":
        """Instantiate InterpreterAgent configured for Gemini via OpenAI-compatible env vars."""
        llm = build_gemini_chat_model(
            model=model,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        )
        return cls(
            llm=llm,
            default_domain=default_domain,
            history_window=history_window,
        )

    def _get_llm(self) -> BaseChatModel:
        if self.llm is None:
            self.llm = build_gemini_chat_model()
        return self.llm

    def _invoke_llm(self, inp: InterpreterInput) -> InterpretedRequest:
        llm = self._get_llm()
        messages = build_interpreter_messages(inp, history_window=self.history_window)

        # Strategy 1: Native structured output (best for Gemini/OpenAI-compatible models)
        try:
            structured_llm = llm.with_structured_output(
                InterpretedRequest,
                method=self.structured_method,
            )
            parsed = structured_llm.invoke(messages)
            if isinstance(parsed, InterpretedRequest):
                return parsed
            if isinstance(parsed, dict):
                return InterpretedRequest.model_validate(parsed)
        except Exception as exc:
            if _is_transient_error(exc):
                logger.warning(
                    "Interpreter transient error (%s); skipping raw JSON retry to avoid double wait.",
                    exc,
                )
                raise
            logger.warning(
                "Interpreter structured output (%s) failed, retrying raw JSON parse: %s",
                self.structured_method,
                exc,
            )

        # Strategy 2: Raw invoke + defensive JSON extraction/validation
        raw_response = llm.invoke(messages)
        raw_text = _message_content_to_text(getattr(raw_response, "content", raw_response))
        json_payload = _extract_json_object(raw_text)
        try:
            return InterpretedRequest.model_validate_json(json_payload)
        except ValidationError as exc:
            data = json.loads(json_payload)
            if not isinstance(data, dict):
                raise ValueError("Interpreter response JSON is not an object.") from exc
            data.setdefault("raw_query", inp.user_message.strip())
            data.setdefault("rewritten_query", inp.user_message.strip())
            data.setdefault("search_query", inp.user_message.strip())
            data.setdefault("language", detect_language(inp.user_message))
            return InterpretedRequest.model_validate(data)

    def _sanitize_result(
        self,
        result: InterpretedRequest,
        inp: InterpreterInput,
    ) -> InterpretedRequest:
        """Delegate post-LLM normalization and guardrails to ``rules.apply_post_llm_rules``."""
        return apply_post_llm_rules(result, inp)

    def _build_fallback(
        self,
        inp: InterpreterInput,
        reason: str,
    ) -> InterpretedRequest:
        raw_query = inp.user_message.strip()
        lang = detect_language(raw_query)
        return InterpretedRequest(
            raw_query=raw_query,
            intent="recommend",
            language=lang,
            search_query=raw_query,
            rewritten_query=raw_query,
            routing_hints=["user_agent", "item_agent"],
            confidence=0.3,
            reasoning_summary="Kích hoạt fallback an toàn do lỗi khi gọi Interpreter.",
            used_fallback=True,
            fallback_reason=reason,
        )

    def run(self, inp: InterpreterInput) -> InterpretedRequest:
        """Interpret a validated InterpreterInput into an InterpretedRequest."""
        short_circuit = check_pre_llm_rules(inp)
        if short_circuit is not None:
            return short_circuit

        try:
            raw_result = self._invoke_llm(inp)
            return self._sanitize_result(raw_result, inp)
        except Exception as exc:
            logger.exception("InterpreterAgent failed; returning fallback request.")
            return self._build_fallback(inp, reason=f"{type(exc).__name__}: {exc}")

    def interpret(
        self,
        user_message: str,
        *,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        chat_history: Optional[list[Any]] = None,
        last_recommended_items: Optional[list[dict[str, Any]]] = None,
        domain_context: Optional[DomainContext] = None,
    ) -> InterpretedRequest:
        """Convenience wrapper around ``run()``."""
        inp = InterpreterInput(
            user_message=user_message,
            user_id=user_id,
            session_id=session_id,
            chat_history=chat_history or [],
            last_recommended_items=last_recommended_items or [],
            domain_context=domain_context or self.default_domain,
        )
        return self.run(inp)
