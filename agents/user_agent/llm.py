"""LLM client, Gemini compatibility adapter, resilient failover router, and offline fallback.

Import hygiene:
- Never calls `load_dotenv()` at module import time.
- Calls `load_dotenv(override=False)` lazily inside `build_llm()` and
  `resolve_candidate_models()` only when live LLM configuration is resolved.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable, Optional, Sequence

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

from agents.user_agent.constraints import (
    _as_string_list,
    _dedupe_strings,
    _extract_query_signals,
    _filter_stored_constraints_for_context,
    _tokenize_content_words,
)
from agents.user_agent.privacy import redact_sensitive_text

DEFAULT_LLM_MODEL = "gemini-flash-lite-latest"
DEFAULT_LLM_FALLBACK_MODELS = "gemini-flash-lite-latest,gemma-4-31b-it,gemini-2.5-flash"
TRANSIENT_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_RETRY_DELAYS: tuple[float, ...] = (2.0, 4.0)


class OfflineDemoLLM:
    """Safe offline heuristic Decision Core used when no API key is set or all live models fail."""

    def bind_tools(self, tools: list[Any]) -> "OfflineDemoLLM":
        return self

    @staticmethod
    def _extract_fields(messages: Sequence[BaseMessage]) -> tuple[str, str, bool]:
        user_id, query, use_history = "", "", True
        for msg in messages:
            if isinstance(msg, HumanMessage):
                txt = str(msg.content)
                m_uid = re.search(r"- user_id:\s*(.+)", txt)
                m_q = re.search(r"- query:\s*(.+)", txt)
                m_h = re.search(r"- use_history:\s*(True|False)", txt)
                if m_uid:
                    user_id = m_uid.group(1).strip()
                if m_q:
                    query = m_q.group(1).strip()
                if m_h:
                    use_history = m_h.group(1) == "True"
        return user_id, query, use_history

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        user_id, query, use_history = self._extract_fields(messages)
        tool_results: dict[str, dict[str, Any]] = {}
        for msg in messages:
            if isinstance(msg, ToolMessage) and msg.name:
                try:
                    tool_results[msg.name] = json.loads(str(msg.content))
                except json.JSONDecodeError:
                    tool_results[msg.name] = {}

        if "handle_cold_start_check" not in tool_results:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "offline_c1",
                        "name": "handle_cold_start_check",
                        "args": {"user_id": user_id},
                    }
                ],
            )

        is_cold = bool(tool_results["handle_cold_start_check"].get("is_cold_start", True))
        inter_count = int(tool_results["handle_cold_start_check"].get("interaction_count", 0))

        if use_history and "get_user_profile" not in tool_results:
            calls = [
                {
                    "id": "offline_c2",
                    "name": "get_user_profile",
                    "args": {"user_id": user_id},
                }
            ]
            if inter_count > 0:
                calls.append(
                    {
                        "id": "offline_c3",
                        "name": "analyze_user_behavior_and_vector",
                        "args": {"user_id": user_id},
                    }
                )
                calls.append(
                    {
                        "id": "offline_c4",
                        "name": "retrieve_episodic_memory",
                        "args": {"user_id": user_id, "query": query},
                    }
                )
            return AIMessage(content="", tool_calls=calls)

        behavior = tool_results.get("analyze_user_behavior_and_vector", {})
        profile = tool_results.get("get_user_profile", {})
        pos_tags = behavior.get("top_positive_tags", [])
        neg_tags = behavior.get("top_negative_tags", [])
        stored_constraints = _as_string_list(profile.get("constraints")) if use_history else []
        recent_items = behavior.get("recent_interactions") or []

        query_hard, query_soft_pos, query_soft_neg = _extract_query_signals(query)
        retained_stored: list[str] = []
        dropped_stored: list[str] = []
        if use_history and stored_constraints:
            retained_stored, dropped_stored = _filter_stored_constraints_for_context(
                stored_constraints=stored_constraints,
                query=query,
                query_hard_constraints=query_hard,
                behavior_tags=pos_tags,
                recent_items=recent_items,
            )

        query_tokens = list(_tokenize_content_words(query))[:6]
        short_terms = _dedupe_strings([*query_soft_pos, *query_tokens])

        summary = (
            f"[Offline Demo Synthesis] {'Cold-start' if is_cold else 'Warm'} user '{user_id}' "
            f"({inter_count} interactions). Current intent: '{query}'."
        )
        payload = {
            "profile_summary": summary,
            "long_term_preferences": pos_tags[:6] if use_history else [],
            "short_term_preferences": short_terms,
            "negative_preferences": _dedupe_strings(
                [*query_soft_neg, *(pos_tags[:0] if not use_history else neg_tags[:6])]
            ),
            "hard_constraints": _dedupe_strings([*query_hard, *retained_stored]),
            "retained_stored_constraints": retained_stored,
            "dropped_stored_constraints": dropped_stored,
            "top_keywords": _dedupe_strings([*query_tokens, *(pos_tags[:4] if use_history else [])])[:10],
            "reasoning_summary": (
                f"Combined cold-start check ({is_cold}), TF-IDF time-decay profile, "
                f"context-aware constraint filtering, and query intent extraction."
            ),
        }
        return AIMessage(content=json.dumps(payload, ensure_ascii=False))


def resolve_candidate_models(
    primary_model: Optional[str] = None,
    fallback_models: Optional[Sequence[str] | str] = None,
) -> list[str]:
    """Build an ordered, deduplicated list of LLM model names from env or arguments."""
    load_dotenv(override=False)
    resolved_primary = (
        primary_model
        if primary_model is not None
        else os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)
    ).strip() or DEFAULT_LLM_MODEL

    if fallback_models is None:
        raw_fallbacks = os.getenv("LLM_FALLBACK_MODELS", DEFAULT_LLM_FALLBACK_MODELS)
        fallback_list = [m.strip() for m in raw_fallbacks.split(",") if m.strip()]
    elif isinstance(fallback_models, str):
        fallback_list = [m.strip() for m in fallback_models.split(",") if m.strip()]
    else:
        fallback_list = [str(m).strip() for m in fallback_models if str(m).strip()]

    candidates: list[str] = []
    seen: set[str] = set()
    for name in [resolved_primary, *fallback_list]:
        key = name.lower()
        if key not in seen:
            seen.add(key)
            candidates.append(name)
    return candidates


def _extract_http_status(exc: BaseException) -> Optional[int]:
    """Extract an HTTP status code from OpenAI/httpx/wrapped exceptions if present."""
    current: Optional[BaseException] = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        status = getattr(current, "status_code", None)
        if isinstance(status, int):
            return status
        response = getattr(current, "response", None)
        if response is not None:
            resp_status = getattr(response, "status_code", None)
            if isinstance(resp_status, int):
                return resp_status
        current = current.__cause__ or current.__context__

    match = re.search(r"(?:Error code:|HTTP(?:/\d(?:\.\d)?)?\s+)\s*(\d{3})\b", str(exc))
    if match:
        return int(match.group(1))
    return None


def _is_transient_llm_error(exc: BaseException) -> bool:
    """Return True for transient server/rate-limit/network errors that should be retried."""
    status = _extract_http_status(exc)
    if status is not None:
        return status in TRANSIENT_HTTP_STATUS_CODES

    transient_class_names = {
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
    }
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if type(exc).__name__ in transient_class_names:
        return True
    return False


def _format_error_reason(exc: BaseException) -> str:
    status = _extract_http_status(exc)
    err_type = type(exc).__name__
    msg = redact_sensitive_text(str(exc).strip().replace("\n", " "))
    if len(msg) > 160:
        msg = msg[:157] + "..."
    if status is not None:
        return f"HTTP {status} {err_type}: {msg}"
    return f"{err_type}: {msg}"


class _GeminiCompatibleChatOpenAI(ChatOpenAI):
    """ChatOpenAI subclass that preserves Gemini `thought_signature` on tool calls.

    Gemini's OpenAI-compatible endpoint requires `extra_content.google.thought_signature`
    to be echoed back on assistant `tool_calls` in multi-turn tool-calling loops.
    Standard `langchain_openai.ChatOpenAI` strips `extra_content`, triggering HTTP 400.
    For non-Gemini endpoints (OpenAI, Groq, etc.), payload serialization is untouched.
    """

    def _is_gemini_endpoint(self) -> bool:
        base = str(getattr(self, "openai_api_base", "") or "")
        return "generativelanguage.googleapis.com" in base.lower()

    def _create_chat_result(
        self,
        response: Any,
        generation_info: Optional[dict[str, Any]] = None,
    ) -> Any:
        result = super()._create_chat_result(response, generation_info=generation_info)
        if not self._is_gemini_endpoint():
            return result

        try:
            response_dict = (
                response
                if isinstance(response, dict)
                else response.model_dump(
                    exclude={"choices": {"__all__": {"message": {"parsed"}}}},
                    warnings=False,
                )
            )
            choices = response_dict.get("choices") or []
            for idx, choice in enumerate(choices):
                if idx >= len(result.generations):
                    break
                raw_tcs = (choice.get("message") or {}).get("tool_calls") or []
                extra_by_id: dict[str, Any] = {}
                extra_by_pos: list[Any] = []
                for tc in raw_tcs:
                    ec = tc.get("extra_content") if isinstance(tc, dict) else None
                    extra_by_pos.append(ec)
                    tc_id = tc.get("id") if isinstance(tc, dict) else None
                    if tc_id and ec is not None:
                        extra_by_id[str(tc_id)] = ec
                if extra_by_id or any(x is not None for x in extra_by_pos):
                    msg = result.generations[idx].message
                    msg.additional_kwargs["_gemini_tool_call_extra_by_id"] = extra_by_id
                    msg.additional_kwargs["_gemini_tool_call_extra_by_pos"] = extra_by_pos
        except Exception:
            pass

        return result

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if not self._is_gemini_endpoint():
            return payload

        raw_messages = input_.to_messages() if hasattr(input_, "to_messages") else list(input_)
        ai_extras: list[tuple[dict[str, Any], list[Any]]] = []
        for m in raw_messages:
            if isinstance(m, AIMessage) and (
                getattr(m, "tool_calls", None) or m.additional_kwargs.get("tool_calls")
            ):
                ai_extras.append(
                    (
                        dict(m.additional_kwargs.get("_gemini_tool_call_extra_by_id") or {}),
                        list(m.additional_kwargs.get("_gemini_tool_call_extra_by_pos") or []),
                    )
                )

        ai_idx = 0
        for msg_dict in payload.get("messages", []):
            if msg_dict.get("role") == "assistant" and msg_dict.get("tool_calls"):
                by_id, by_pos = ai_extras[ai_idx] if ai_idx < len(ai_extras) else ({}, [])
                ai_idx += 1
                for tc_pos, tc in enumerate(msg_dict["tool_calls"]):
                    if "extra_content" in tc:
                        continue
                    tc_id = str(tc.get("id") or "")
                    ec = by_id.get(tc_id)
                    if ec is None and tc_pos < len(by_pos):
                        ec = by_pos[tc_pos]
                    if ec is not None:
                        tc["extra_content"] = ec
                    elif tc_pos == 0:
                        tc["extra_content"] = {
                            "google": {"thought_signature": "skip_thought_signature_validator"}
                        }
        return payload


def build_llm(
    *,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: float = 0.0,
    max_retries: int = 0,
    timeout: Optional[float] = None,
) -> ChatOpenAI:
    """Create a configured ChatOpenAI instance reading settings from `.env`.

    Supports OpenAI, Gemini (OpenAI-compatible endpoint), Groq, or any
    OpenAI-compatible provider via `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `LLM_MODEL`.
    """
    load_dotenv(override=False)
    resolved_api_key = api_key or os.getenv("OPENAI_API_KEY", "").strip()
    resolved_base_url = (
        base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", "").strip()
    )
    resolved_model = (
        model or os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
    )
    resolved_timeout = (
        timeout if timeout is not None else float(os.getenv("LLM_TIMEOUT", "30"))
    )

    if not resolved_api_key:
        raise ValueError(
            "OPENAI_API_KEY is not set. Configure OPENAI_API_KEY (and optionally "
            "OPENAI_BASE_URL, LLM_MODEL, LLM_FALLBACK_MODELS) in your .env file, "
            "or pass a custom `llm`."
        )

    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "api_key": resolved_api_key,
        "temperature": temperature,
        "max_retries": max_retries,
        "timeout": resolved_timeout,
    }
    if resolved_base_url:
        kwargs["base_url"] = resolved_base_url

    return _GeminiCompatibleChatOpenAI(**kwargs)


class ResilientLLMRouter:
    """Orchestrates retry (2s -> 4s), model fallback, and safe Offline Demo fallback."""

    def __init__(
        self,
        *,
        candidate_models: Optional[Sequence[str]] = None,
        llm_factory: Optional[Callable[[str], Any]] = None,
        explicit_llm: Optional[Any] = None,
        retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
        sleep_fn: Callable[[float], None] = time.sleep,
        offline_llm: Optional[OfflineDemoLLM] = None,
    ) -> None:
        self.explicit_llm = explicit_llm
        self.candidate_models = (
            list(candidate_models)
            if candidate_models is not None
            else ([] if explicit_llm is not None else resolve_candidate_models())
        )
        self.llm_factory = llm_factory or (
            lambda model_name: build_llm(model=model_name, max_retries=0)
        )
        self.retry_delays = tuple(float(d) for d in retry_delays)
        self.sleep_fn = sleep_fn
        self.offline_llm = offline_llm or OfflineDemoLLM()

        self._active_model_index: int = 0
        self._forced_offline: bool = False
        self.fell_back_offline: bool = False
        self._bound_cache: dict[str, Any] = {}

    def _get_bound_model(self, model_name: str, tools: list[Any]) -> Any:
        if model_name not in self._bound_cache:
            raw_llm = self.llm_factory(model_name)
            self._bound_cache[model_name] = raw_llm.bind_tools(tools)
        return self._bound_cache[model_name]

    def _invoke_with_retries(
        self,
        model_label: str,
        runnable: Any,
        messages: Sequence[BaseMessage],
        trace_events: list[str],
    ) -> tuple[Optional[AIMessage], Optional[str]]:
        max_attempts = 1 + len(self.retry_delays)
        last_reason = "unknown error"

        for attempt in range(max_attempts):
            try:
                ai_msg = runnable.invoke(messages)
                if not isinstance(ai_msg, AIMessage):
                    ai_msg = AIMessage(content=str(ai_msg))
                return ai_msg, None
            except Exception as exc:
                last_reason = _format_error_reason(exc)
                if _is_transient_llm_error(exc) and attempt < len(self.retry_delays):
                    delay = self.retry_delays[attempt]
                    trace_events.append(
                        f"[LLM Retry] Model '{model_label}' encountered transient error "
                        f"({last_reason}); retry {attempt + 1}/{len(self.retry_delays)} "
                        f"after {delay:g}s backoff."
                    )
                    if delay > 0:
                        self.sleep_fn(delay)
                    continue
                trace_events.append(
                    f"[LLM Error] Model '{model_label}' failed ({last_reason})."
                )
                return None, last_reason

        return None, last_reason

    def invoke(
        self,
        messages: Sequence[BaseMessage],
        tools: list[Any],
    ) -> tuple[AIMessage, list[str], str]:
        """Invoke the active LLM with retries, model failover, and Offline Demo fallback."""
        trace_events: list[str] = []

        if self._forced_offline:
            ai_msg = self.offline_llm.invoke(messages)
            return ai_msg, trace_events, "offline-demo-mode"

        # Case 1: Caller injected an explicit LLM object (e.g., unit test mock or OfflineDemoLLM)
        if self.explicit_llm is not None:
            model_label = getattr(self.explicit_llm, "model_name", None) or getattr(
                self.explicit_llm, "model", type(self.explicit_llm).__name__
            )
            bound = self._bound_cache.get("__explicit__")
            if bound is None:
                bound = self.explicit_llm.bind_tools(tools)
                self._bound_cache["__explicit__"] = bound

            ai_msg, err_reason = self._invoke_with_retries(
                str(model_label), bound, messages, trace_events
            )
            if ai_msg is not None:
                return ai_msg, trace_events, str(model_label)

            self._forced_offline = True
            self.fell_back_offline = True
            trace_events.append(
                f"[Offline Fallback] Live LLM '{model_label}' failed ({err_reason}). "
                f"Switched safely to Offline Demo Mode."
            )
            return self.offline_llm.invoke(messages), trace_events, "offline-demo-mode"

        # Case 2: Ordered live candidate models (LLM_MODEL + LLM_FALLBACK_MODELS)
        failures: list[str] = []
        for idx in range(self._active_model_index, len(self.candidate_models)):
            model_name = self.candidate_models[idx]
            try:
                bound = self._get_bound_model(model_name, tools)
            except Exception as exc:
                reason = _format_error_reason(exc)
                failures.append(f"{model_name} ({reason})")
                trace_events.append(
                    f"[LLM Init Error] Could not initialize model '{model_name}' ({reason})."
                )
                continue

            ai_msg, err_reason = self._invoke_with_retries(
                model_name, bound, messages, trace_events
            )
            if ai_msg is not None:
                if idx > self._active_model_index:
                    prev_model = self.candidate_models[self._active_model_index]
                    trace_events.append(
                        f"[LLM Failover] Switched from '{prev_model}' to fallback model '{model_name}'."
                    )
                self._active_model_index = idx
                return ai_msg, trace_events, model_name

            failures.append(f"{model_name} ({err_reason})")
            if idx + 1 < len(self.candidate_models):
                next_model = self.candidate_models[idx + 1]
                trace_events.append(
                    f"[LLM Failover] Model '{model_name}' unavailable; trying fallback model '{next_model}'."
                )

        # All live models failed -> degrade gracefully to Offline Demo Mode
        self._forced_offline = True
        self.fell_back_offline = True
        summary_reason = "; ".join(failures) if failures else "no live models configured"
        trace_events.append(
            f"[Offline Fallback] All live LLM models failed ({summary_reason}). "
            f"Switched safely to Offline Demo Mode."
        )
        return self.offline_llm.invoke(messages), trace_events, "offline-demo-mode"
