"""LLM factory for the Interpreter agent (Gemini via OpenAI-compatible API)."""

from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_REASONING_EFFORT = "low"


def load_agent_env() -> None:
    """Load variables from .env without overriding already-set process env vars."""
    load_dotenv(override=False)


def _resolve_reasoning_effort(explicit: Optional[str], env_var: str) -> Optional[str]:
    raw = explicit if explicit is not None else os.getenv(env_var, DEFAULT_REASONING_EFFORT)
    cleaned = (raw or "").strip().lower()
    if cleaned in ("", "default", "unset", "none"):
        return None
    return cleaned


def build_gemini_chat_model(
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
) -> ChatOpenAI:
    """Create a ChatOpenAI instance configured for Gemini's OpenAI-compatible endpoint.

    Reads ``INTERPRETER_MODEL`` (falling back to ``GEMINI_MODEL`` / ``OPENAI_MODEL`` / ``MODEL``),
    ``GEMINI_API_KEY`` (or ``OPENAI_API_KEY`` / ``API_KEY``), and ``GEMINI_BASE_URL``
    (or ``OPENAI_BASE_URL`` / ``BASE_URL``). Defaults ``reasoning_effort="low"`` to reduce
    internal thinking latency on structured NLU tasks without changing output schema.
    """
    load_agent_env()

    resolved_api_key = (
        api_key
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("API_KEY")
    )
    if not resolved_api_key:
        raise ValueError(
            "Missing API key. Set GEMINI_API_KEY (or OPENAI_API_KEY / API_KEY) in your .env file "
            "or pass api_key explicitly."
        )

    resolved_base_url = (
        base_url
        or os.getenv("GEMINI_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("BASE_URL")
        or DEFAULT_GEMINI_BASE_URL
    )
    resolved_model = (
        model
        or os.getenv("INTERPRETER_MODEL")
        or os.getenv("GEMINI_MODEL")
        or os.getenv("OPENAI_MODEL")
        or os.getenv("MODEL")
        or DEFAULT_GEMINI_MODEL
    )
    resolved_temperature = (
        temperature
        if temperature is not None
        else float(os.getenv("INTERPRETER_TEMPERATURE", "0.0"))
    )
    resolved_timeout = (
        timeout
        if timeout is not None
        else float(os.getenv("LLM_TIMEOUT_SECONDS", "15"))
    )
    resolved_max_retries = (
        max_retries
        if max_retries is not None
        else int(os.getenv("LLM_MAX_RETRIES", "1"))
    )
    resolved_reasoning_effort = _resolve_reasoning_effort(
        reasoning_effort, "INTERPRETER_REASONING_EFFORT"
    )

    kwargs: dict = {
        "api_key": resolved_api_key,
        "base_url": resolved_base_url,
        "model": resolved_model,
        "temperature": resolved_temperature,
        "timeout": resolved_timeout,
        "max_retries": resolved_max_retries,
    }
    if resolved_reasoning_effort is not None:
        kwargs["reasoning_effort"] = resolved_reasoning_effort

    return ChatOpenAI(**kwargs)
