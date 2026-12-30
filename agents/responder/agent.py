"""Responder agent implementation with grounding verification and deterministic fallbacks."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import ValidationError

from .llm import build_gemini_chat_model
from .prompts import build_responder_messages
from .rules import (
    SIMPLE_ZERO_LLM_MODES,
    build_deterministic_output,
    default_followups,
    determine_mode,
    extract_mentioned_item_ids,
    is_transient_error,
    verify_grounding,
)
from .schemas import (
    DraftedResponse,
    LanguageCode,
    RecommendedItem,
    ResponderInput,
    ResponderOutput,
    ResponseMode,
)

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


class ResponderAgent:
    """Synthesizes Manager outputs into natural, strictly grounded user responses."""

    def __init__(
        self,
        llm: Optional[BaseChatModel] = None,
        *,
        history_window: int = 4,
        structured_method: str = "json_schema",
        use_llm_for_simple_modes: bool = False,
    ) -> None:
        self.llm = llm
        self.history_window = history_window
        self.structured_method = structured_method
        self.use_llm_for_simple_modes = use_llm_for_simple_modes

    @classmethod
    def from_env(
        cls,
        *,
        history_window: int = 4,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        reasoning_effort: Optional[str] = None,
        use_llm_for_simple_modes: bool = False,
    ) -> "ResponderAgent":
        """Instantiate ResponderAgent configured for Gemini via OpenAI-compatible env vars."""
        llm = build_gemini_chat_model(
            model=model,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        )
        return cls(
            llm=llm,
            history_window=history_window,
            use_llm_for_simple_modes=use_llm_for_simple_modes,
        )

    def _get_llm(self) -> BaseChatModel:
        if self.llm is None:
            self.llm = build_gemini_chat_model()
        return self.llm

    def _determine_mode(self, inp: ResponderInput) -> ResponseMode:
        return determine_mode(inp)

    def _default_followups(self, mode: ResponseMode, lang: LanguageCode) -> list[str]:
        return default_followups(mode, lang)

    def _build_deterministic_output(
        self,
        inp: ResponderInput,
        mode: ResponseMode,
        *,
        used_fallback: bool = False,
        fallback_reason: Optional[str] = None,
    ) -> ResponderOutput:
        return build_deterministic_output(
            inp,
            mode,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
        )

    def _invoke_llm(self, inp: ResponderInput, mode: ResponseMode) -> DraftedResponse:
        llm = self._get_llm()
        messages = build_responder_messages(inp, mode, history_window=self.history_window)

        # Strategy 1: Native structured output
        try:
            structured_llm = llm.with_structured_output(
                DraftedResponse,
                method=self.structured_method,
            )
            parsed = structured_llm.invoke(messages)
            if isinstance(parsed, DraftedResponse):
                return parsed
            if isinstance(parsed, dict):
                return DraftedResponse.model_validate(parsed)
        except Exception as exc:
            if is_transient_error(exc):
                logger.warning(
                    "Responder transient error (%s); skipping raw retry to avoid double wait.",
                    exc,
                )
                raise
            logger.warning(
                "Responder structured output (%s) failed, retrying raw invoke: %s",
                self.structured_method,
                exc,
            )

        # Strategy 2: Raw invoke -> JSON extraction -> fallback to plain text message
        raw_response = llm.invoke(messages)
        raw_text = _message_content_to_text(getattr(raw_response, "content", raw_response)).strip()
        json_payload = _extract_json_object(raw_text)
        try:
            return DraftedResponse.model_validate_json(json_payload)
        except (ValidationError, ValueError):
            try:
                data = json.loads(json_payload)
                if isinstance(data, dict) and data.get("message"):
                    return DraftedResponse.model_validate(data)
            except Exception:
                pass
            if not raw_text:
                raise ValueError("Responder LLM returned empty content.")
            return DraftedResponse(
                message=raw_text,
                referenced_item_ids=extract_mentioned_item_ids(
                    raw_text, inp.recommended_items
                ),
                suggested_followups=default_followups(mode, inp.language),
            )

    def _verify_grounding(
        self,
        draft: DraftedResponse,
        inp: ResponderInput,
        mode: ResponseMode,
    ) -> ResponderOutput:
        return verify_grounding(draft, inp, mode)

    def run(self, inp: ResponderInput) -> ResponderOutput:
        """Turn a ResponderInput from Manager into a grounded ResponderOutput."""
        mode = self._determine_mode(inp)

        if mode in SIMPLE_ZERO_LLM_MODES and not self.use_llm_for_simple_modes:
            return self._build_deterministic_output(inp, mode)

        try:
            draft = self._invoke_llm(inp, mode)
            if not draft.message.strip():
                raise ValueError("DraftedResponse.message is empty.")
            return self._verify_grounding(draft, inp, mode)
        except Exception as exc:
            logger.exception("ResponderAgent failed; returning deterministic fallback.")
            return self._build_deterministic_output(
                inp,
                mode,
                used_fallback=True,
                fallback_reason=f"{type(exc).__name__}: {exc}",
            )

    def respond(
        self,
        *,
        user_query: str,
        intent: str = "recommend",
        language: LanguageCode = "vi",
        recommended_items: Optional[list[RecommendedItem | dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> ResponderOutput:
        """Convenience wrapper around ``run()`` accepting dict or model items."""
        parsed_items = [
            item if isinstance(item, RecommendedItem) else RecommendedItem.model_validate(item)
            for item in (recommended_items or [])
        ]
        inp = ResponderInput(
            user_query=user_query,
            intent=intent,
            language=language,
            recommended_items=parsed_items,
            **kwargs,
        )
        return self.run(inp)
