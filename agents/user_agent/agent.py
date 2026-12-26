"""Hybrid User Agent built with LangGraph (LLM Decision Core + Content-Based Profiling Tools).

Design principles:
- Domain-agnostic: works identically across e-commerce, movies, music, travel, etc.
- Configurable OpenAI-compatible LLM (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`,
  `LLM_MODEL`, and `LLM_FALLBACK_MODELS`).
- Resilient execution:
    * Automatic retry (up to 2 retries with 2s -> 4s exponential backoff) on transient
      HTTP errors (429, 500, 502, 503, 504) or connection/timeout errors.
    * Automatic model failover across `LLM_FALLBACK_MODELS`.
    * Safe automatic fallback to `OfflineDemoLLM` if all live models fail, recording
      exact reasons in `reasoning_trace` without crashing.
- Hybrid architecture:
    * LLM decides which memory/profiling tools to invoke and extracts nuanced
      `short_term_preferences`, `hard_constraints`, and `profile_summary` from `query`.
    * Deterministic Content-Based TF-IDF + Time-Decay supplies exact `user_vector`,
      `is_cold_start`, and `episodic_notes` without LLM hallucination.
- Clean integration entry points for Manager Agent & Feedback Agent:
    * `run_user_agent(request: UserAgentRequest) -> UserAgentResponse`
    * `update_user_feedback(event: FeedbackEvent) -> dict`
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Annotated, Any, Callable, Optional, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agents.user_agent.content_based import COLD_START_MIN_INTERACTIONS, build_user_content_profile
from agents.user_agent.knowledge_base import UserKnowledgeBase, get_default_kb
from agents.user_agent.schemas import FeedbackEvent, UserAgentRequest, UserAgentResponse
from agents.user_agent.tools import create_user_agent_tools

load_dotenv()

DEFAULT_LLM_MODEL = "gemini-flash-lite-latest"
DEFAULT_LLM_FALLBACK_MODELS = "gemini-flash-lite-latest,gemma-4-31b-it,gemini-2.5-flash"
TRANSIENT_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_RETRY_DELAYS: tuple[float, ...] = (2.0, 4.0)

SYSTEM_PROMPT = """You are a domain-agnostic User Agent inside a Multi-Agent Recommender System.
Your job is to build an accurate, structured representation of a user for the downstream Manager Agent, regardless of domain (e-commerce, movies, music, books, travel, etc.).

You have 4 tools available:
1. `handle_cold_start_check(user_id)` - Check interaction count and whether the user is cold-start (< 3 interactions).
2. `get_user_profile(user_id)` - Fetch demographics, stated preferences, and stored hard constraints from SQLite.
3. `analyze_user_behavior_and_vector(user_id)` - Run Content-Based Weighted TF-IDF + Time-Decay over interaction history.
4. `retrieve_episodic_memory(user_id, query)` - Retrieve semantically relevant episodic feedback notes from ChromaDB.

Decision policy:
- Always start by calling `handle_cold_start_check(user_id)`.
- If `use_history` is true:
  * Call `get_user_profile(user_id)`.
  * If the user has interactions (especially warm users with >= 3 interactions), call `analyze_user_behavior_and_vector(user_id)` and `retrieve_episodic_memory(user_id, query)`.
  * If the user is cold-start (0 interactions), do NOT invent long-term history; focus on extracting `short_term_preferences` and `hard_constraints` from the current `query` (and any stated profile fields if present).
- If `use_history` is false:
  * Treat this as a session-only request: focus strictly on `query` to extract `short_term_preferences`, `negative_preferences`, and `hard_constraints`, without relying on historical interaction vectors.

Once you have gathered all required evidence, STOP calling tools and reply with ONLY a valid JSON object (no markdown commentary outside the JSON) containing these exact keys:
{
  "profile_summary": "Concise 1-3 sentence synthesis of the user's profile and current intent.",
  "long_term_preferences": ["list of stable positive preferences from history/profile; empty list if cold-start or use_history=false"],
  "short_term_preferences": ["list of immediate preferences/goals extracted from the current query"],
  "negative_preferences": ["list of attributes, tags, or topics the user dislikes or wants to avoid"],
  "hard_constraints": ["list of strict constraints merged from profile and current query (budget, exclusions, format, etc.)"],
  "top_keywords": ["ordered list of the most important retrieval keywords combining profile and current query"],
  "reasoning_summary": "Brief explanation of how you combined cold-start status, history, episodic notes, and query intent."
}
"""


class UserAgentState(TypedDict):
    """LangGraph state for the Hybrid User Agent loop."""

    messages: Annotated[list[BaseMessage], add_messages]
    request: UserAgentRequest
    tool_outputs: dict[str, Any]
    reasoning_trace: list[str]
    step_count: int
    final_response: Optional[UserAgentResponse]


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
        pos_tags = behavior.get("top_positive_tags", [])
        neg_tags = behavior.get("top_negative_tags", [])

        stopwords = {
            "the",
            "and",
            "for",
            "with",
            "that",
            "this",
            "from",
            "need",
            "want",
            "looking",
            "recommend",
            "suggest",
            "ideally",
            "under",
            "about",
            "something",
            "movie",
            "product",
        }
        short_terms = [
            tok.lower()
            for tok in re.findall(r"[a-zA-Z0-9-]+", query)
            if len(tok) > 2 and tok.lower() not in stopwords
        ][:6]

        query_constraints: list[str] = []
        for pattern in (
            r"(?:under|<=|below)\s*\$?\d+(?:\s*(?:usd|minutes|hours|mins))?",
            r"no\s+[a-zA-Z0-9\s-]{2,25}",
            r"nothing\s+[a-zA-Z0-9\s-]{2,25}",
        ):
            for match in re.findall(pattern, query, flags=re.IGNORECASE):
                cleaned = match.strip().rstrip(".,;!")
                if cleaned and cleaned not in query_constraints:
                    query_constraints.append(cleaned)

        summary = (
            f"[Offline Demo Synthesis] {'Cold-start' if is_cold else 'Warm'} user '{user_id}' "
            f"({inter_count} interactions). Current intent: '{query}'."
        )
        payload = {
            "profile_summary": summary,
            "long_term_preferences": pos_tags[:6] if use_history else [],
            "short_term_preferences": short_terms,
            "negative_preferences": neg_tags[:6] if use_history else [],
            "hard_constraints": query_constraints,
            "top_keywords": (pos_tags[:4] if use_history else []) + short_terms[:4],
            "reasoning_summary": (
                f"Combined cold-start check ({is_cold}), TF-IDF time-decay profile, "
                f"episodic memory, and query intent extraction."
            ),
        }
        return AIMessage(content=json.dumps(payload))


def resolve_candidate_models(
    primary_model: Optional[str] = None,
    fallback_models: Optional[Sequence[str] | str] = None,
) -> list[str]:
    """Build an ordered, deduplicated list of LLM model names from env or arguments."""
    load_dotenv()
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
    msg = str(exc).strip().replace("\n", " ")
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
            if isinstance(m, AIMessage) and (getattr(m, "tool_calls", None) or m.additional_kwargs.get("tool_calls")):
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
                        # Official Gemini sentinel for cross-model failover when prior model had no signature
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
    load_dotenv()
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
        self.llm_factory = llm_factory or (lambda model_name: build_llm(model=model_name, max_retries=0))
        self.retry_delays = tuple(float(d) for d in retry_delays)
        self.sleep_fn = sleep_fn
        self.offline_llm = offline_llm or OfflineDemoLLM()

        self._active_model_index: int = 0
        self._forced_offline: bool = False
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

        # Case 1: Caller injected an explicit LLM object (e.g., unit test mock or custom model)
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
        summary_reason = "; ".join(failures) if failures else "no live models configured"
        trace_events.append(
            f"[Offline Fallback] All live LLM models failed ({summary_reason}). "
            f"Switched safely to Offline Demo Mode."
        )
        return self.offline_llm.invoke(messages), trace_events, "offline-demo-mode"


def _extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from an LLM response (handles code fences or extra prose)."""
    if not text:
        return {}
    cleaned = text.strip()

    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass

    # Fallback: locate the outermost JSON object braces
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _dedupe_strings(values: list[str]) -> list[str]:
    """Preserve insertion order while deduplicating strings case-insensitively."""
    result: list[str] = []
    seen: set[str] = set()
    for val in values:
        item = str(val).strip()
        if not item:
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _as_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _extract_profile_stated_preferences(profile_data: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Extract liked/disliked preferences from flexible JSON `users.preferences`."""
    prefs = profile_data.get("preferences")
    liked: list[str] = []
    disliked: list[str] = []

    if isinstance(prefs, list):
        liked.extend(_as_string_list(prefs))
    elif isinstance(prefs, dict):
        for key in ("liked", "positive", "favorites", "interests", "preferred"):
            liked.extend(_as_string_list(prefs.get(key)))
        for key in ("disliked", "negative", "avoid"):
            disliked.extend(_as_string_list(prefs.get(key)))
    return liked, disliked


def build_user_agent_graph(
    *,
    kb: Optional[UserKnowledgeBase] = None,
    llm: Optional[BaseChatModel] = None,
    router: Optional[ResilientLLMRouter] = None,
    max_steps: int = 6,
    retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
):
    """Compile the LangGraph StateGraph for the Hybrid User Agent."""
    store = kb if kb is not None else get_default_kb()
    tools = create_user_agent_tools(kb=store)
    tools_by_name = {t.name: t for t in tools}

    llm_router = router or ResilientLLMRouter(
        explicit_llm=llm,
        retry_delays=retry_delays,
    )

    def agent_decision_node(state: UserAgentState) -> dict[str, Any]:
        step_idx = state.get("step_count", 0) + 1
        trace = list(state.get("reasoning_trace", []))

        ai_msg, router_events, active_model = llm_router.invoke(state["messages"], tools)
        trace.extend(router_events)

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if tool_calls:
            called_names = [tc.get("name", "unknown") for tc in tool_calls]
            trace.append(
                f"Step {step_idx} [Decision Core | {active_model}]: "
                f"requested tools -> {', '.join(called_names)}."
            )
        else:
            trace.append(
                f"Step {step_idx} [Decision Core | {active_model}]: "
                f"finished tool gathering and produced synthesis."
            )

        return {
            "messages": [ai_msg],
            "reasoning_trace": trace,
            "step_count": step_idx,
        }

    def tool_execution_node(state: UserAgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        tool_outputs = dict(state.get("tool_outputs", {}))
        trace = list(state.get("reasoning_trace", []))
        tool_messages: list[ToolMessage] = []

        for idx, tc in enumerate(tool_calls):
            tool_name = str(tc.get("name", ""))
            tool_args = tc.get("args") or {}
            tool_call_id = str(tc.get("id") or f"call-{tool_name}-{idx}")

            tool_fn = tools_by_name.get(tool_name)
            if tool_fn is None:
                error_payload = {"error": f"Unknown tool: {tool_name}"}
                tool_outputs[tool_name] = error_payload
                trace.append(f"[Tool Error] Unknown tool '{tool_name}'.")
                tool_messages.append(
                    ToolMessage(
                        content=json.dumps(error_payload),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                )
                continue

            raw_output = tool_fn.invoke(tool_args)
            output_str = (
                raw_output if isinstance(raw_output, str) else json.dumps(raw_output, ensure_ascii=False)
            )
            try:
                parsed_output = json.loads(output_str)
            except json.JSONDecodeError:
                parsed_output = {"raw": output_str}

            tool_outputs[tool_name] = parsed_output

            # Add concise, informative trace line
            if tool_name == "handle_cold_start_check":
                trace.append(
                    f"[Tool: handle_cold_start_check] interactions={parsed_output.get('interaction_count')}, "
                    f"is_cold_start={parsed_output.get('is_cold_start')}."
                )
            elif tool_name == "get_user_profile":
                trace.append(
                    f"[Tool: get_user_profile] found={parsed_output.get('found')}, "
                    f"constraints={len(parsed_output.get('constraints', []))}."
                )
            elif tool_name == "analyze_user_behavior_and_vector":
                trace.append(
                    f"[Tool: analyze_user_behavior_and_vector] vector_dims={len(parsed_output.get('user_vector', {}))}, "
                    f"pos_tags={parsed_output.get('top_positive_tags', [])[:4]}, "
                    f"neg_tags={parsed_output.get('top_negative_tags', [])[:4]}."
                )
            elif tool_name == "retrieve_episodic_memory":
                trace.append(
                    f"[Tool: retrieve_episodic_memory] retrieved={parsed_output.get('count', 0)} episodic note(s)."
                )
            else:
                trace.append(f"[Tool: {tool_name}] executed successfully.")

            tool_messages.append(
                ToolMessage(
                    content=output_str,
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            )

        return {
            "messages": tool_messages,
            "tool_outputs": tool_outputs,
            "reasoning_trace": trace,
        }

    def synthesize_response_node(state: UserAgentState) -> dict[str, Any]:
        req = state["request"]
        tool_outputs = dict(state.get("tool_outputs", {}))
        trace = list(state.get("reasoning_trace", []))

        # Parse final AI message content (if any)
        last_ai_content = ""
        for msg in reversed(state["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                if isinstance(msg.content, str):
                    last_ai_content = msg.content
                else:
                    last_ai_content = " ".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in msg.content
                    )
                break

        llm_data = _extract_json_object(last_ai_content)

        # Authoritative cold-start check
        cold_check = tool_outputs.get("handle_cold_start_check")
        if isinstance(cold_check, dict) and "is_cold_start" in cold_check:
            is_cold_start = bool(cold_check["is_cold_start"])
        else:
            interaction_count = store.count_interactions(req.user_id)
            is_cold_start = interaction_count < COLD_START_MIN_INTERACTIONS
            trace.append(
                f"[Safety Guard] Verified cold-start from SQLite: "
                f"interactions={interaction_count}, is_cold_start={is_cold_start}."
            )

        # Profile data (only merged when use_history=True or explicitly fetched)
        profile_data = tool_outputs.get("get_user_profile") or {}
        if req.use_history and not profile_data:
            stored_user = store.get_user(req.user_id)
            if stored_user:
                profile_data = stored_user

        stated_liked, stated_disliked = (
            _extract_profile_stated_preferences(profile_data) if req.use_history else ([], [])
        )
        stored_constraints = (
            _as_string_list(profile_data.get("constraints")) if req.use_history else []
        )

        # Deterministic Content-Based vector & tags
        behavior_data = tool_outputs.get("analyze_user_behavior_and_vector") or {}
        if req.use_history:
            if not behavior_data and not is_cold_start:
                # Deterministic safety net for warm users if LLM skipped the vector tool
                interactions = store.get_interactions(req.user_id)
                computed = build_user_content_profile(interactions)
                behavior_data = computed.to_dict()
                trace.append(
                    "[Safety Guard] Computed deterministic Content-Based TF-IDF + Time-Decay vector."
                )
            user_vector: dict[str, float] = {
                str(k): float(v) for k, v in (behavior_data.get("user_vector") or {}).items()
            }
            top_pos_tags = _as_string_list(behavior_data.get("top_positive_tags"))
            top_neg_tags = _as_string_list(behavior_data.get("top_negative_tags"))
            behavior_keywords = _as_string_list(behavior_data.get("top_keywords"))
        else:
            user_vector = {}
            top_pos_tags = []
            top_neg_tags = []
            behavior_keywords = []
            trace.append("[Policy] use_history=False: omitted historical user_vector and episodic memory.")

        # Episodic memory notes
        episodic_data = tool_outputs.get("retrieve_episodic_memory") or {}
        if req.use_history:
            episodic_notes = _dedupe_strings(_as_string_list(episodic_data.get("notes")))
        else:
            episodic_notes = []

        # Merge LLM semantic reasoning with deterministic signals
        llm_long_term = _as_string_list(llm_data.get("long_term_preferences"))
        llm_short_term = _as_string_list(llm_data.get("short_term_preferences"))
        llm_negative = _as_string_list(llm_data.get("negative_preferences"))
        llm_constraints = _as_string_list(llm_data.get("hard_constraints"))
        llm_keywords = _as_string_list(llm_data.get("top_keywords"))

        if req.use_history:
            long_term_preferences = _dedupe_strings([*llm_long_term, *top_pos_tags, *stated_liked])
            negative_preferences = _dedupe_strings([*llm_negative, *top_neg_tags, *stated_disliked])
            hard_constraints = _dedupe_strings([*stored_constraints, *llm_constraints])
        else:
            long_term_preferences = []
            negative_preferences = _dedupe_strings(llm_negative)
            hard_constraints = _dedupe_strings(llm_constraints)

        short_term_preferences = _dedupe_strings(llm_short_term)
        top_keywords = _dedupe_strings([*llm_keywords, *behavior_keywords, *short_term_preferences])[:12]

        profile_summary = str(llm_data.get("profile_summary", "")).strip()
        if not profile_summary:
            mode_label = "Cold-start user" if is_cold_start else "Warm user"
            pref_preview = ", ".join(long_term_preferences[:4]) or "no established history yet"
            profile_summary = (
                f"{mode_label} ({req.user_id}) with current query: '{req.query}'. "
                f"Key preferences: {pref_preview}."
            )

        reasoning_summary = str(llm_data.get("reasoning_summary", "")).strip()
        if reasoning_summary:
            trace.append(f"[Synthesis] {reasoning_summary}")

        response = UserAgentResponse(
            request_id=req.request_id,
            user_id=req.user_id,
            is_cold_start=is_cold_start,
            profile_summary=profile_summary,
            long_term_preferences=long_term_preferences,
            short_term_preferences=short_term_preferences,
            negative_preferences=negative_preferences,
            hard_constraints=hard_constraints,
            user_vector=user_vector,
            top_keywords=top_keywords,
            episodic_notes=episodic_notes,
            reasoning_trace=trace,
        )

        return {
            "reasoning_trace": trace,
            "final_response": response,
        }

    def route_after_decision(state: UserAgentState) -> str:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        if tool_calls and state.get("step_count", 0) < max_steps:
            return "tools"
        return "synthesize"

    graph = StateGraph(UserAgentState)
    graph.add_node("agent", agent_decision_node)
    graph.add_node("tools", tool_execution_node)
    graph.add_node("synthesize", synthesize_response_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_decision,
        {
            "tools": "tools",
            "synthesize": "synthesize",
        },
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("synthesize", END)

    return graph.compile()


def run_user_agent(
    request: UserAgentRequest,
    *,
    kb: Optional[UserKnowledgeBase] = None,
    llm: Optional[BaseChatModel] = None,
    router: Optional[ResilientLLMRouter] = None,
    max_steps: int = 6,
    retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
) -> UserAgentResponse:
    """Primary entry point for the Manager Agent to invoke the Hybrid User Agent."""
    compiled_graph = build_user_agent_graph(
        kb=kb,
        llm=llm,
        router=router,
        max_steps=max_steps,
        retry_delays=retry_delays,
    )

    user_prompt = (
        f"Incoming UserAgentRequest:\n"
        f"- request_id: {request.request_id}\n"
        f"- user_id: {request.user_id}\n"
        f"- session_id: {request.session_id}\n"
        f"- use_history: {request.use_history}\n"
        f"- query: {request.query}\n\n"
        f"Follow the decision policy, call the necessary tools, and return the final synthesis JSON."
    )

    initial_state: UserAgentState = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ],
        "request": request,
        "tool_outputs": {},
        "reasoning_trace": [
            f"[Input] Received request_id={request.request_id} for user_id={request.user_id} "
            f"(use_history={request.use_history})."
        ],
        "step_count": 0,
        "final_response": None,
    }

    final_state = compiled_graph.invoke(initial_state)
    response = final_state.get("final_response")
    if not isinstance(response, UserAgentResponse):
        raise RuntimeError("User Agent graph failed to produce a valid UserAgentResponse.")
    return response


def update_user_feedback(
    event: FeedbackEvent,
    *,
    kb: Optional[UserKnowledgeBase] = None,
) -> dict[str, Any]:
    """Primary entry point for the Feedback Agent to update SQLite + ChromaDB user memory."""
    store = kb if kb is not None else get_default_kb()
    return store.record_feedback(event)
