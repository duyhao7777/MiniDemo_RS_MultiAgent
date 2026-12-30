"""Model client factory supporting native Gemini (ChatGoogleGenerativeAI) and OpenAI-compatible."""

from __future__ import annotations

import importlib.util
from typing import Any

from ..config import Config


def _has_google_genai() -> bool:
    return importlib.util.find_spec("langchain_google_genai") is not None


def _resolve_provider(config: Config) -> str:
    provider = (config.provider or "auto").strip().lower()
    if provider != "auto":
        return provider
    # Prefer native ChatGoogleGenerativeAI when installed (matches agents/item/),
    # otherwise use OpenAI-compatible ChatOpenAI seamlessly.
    if _has_google_genai():
        return "google_genai"
    return "openai_compatible"


def build_model(config: Config) -> Any:
    """Build the configured LLM client from harness Config."""
    if not config.api_key:
        raise RuntimeError(
            "Missing API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY / API_KEY) in .env "
            "or pass a model instance explicitly."
        )

    provider = _resolve_provider(config)

    if provider == "google_genai":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=config.model,
            google_api_key=config.api_key,
            max_retries=config.max_retries,
            timeout=config.timeout_s,
        )

    from langchain_openai import ChatOpenAI

    kwargs: dict[str, Any] = {
        "api_key": config.api_key,
        "base_url": config.base_url,
        "model": config.model,
        "temperature": config.temperature,
        "timeout": config.timeout_s,
        "max_retries": config.max_retries,
    }
    if config.reasoning_effort is not None:
        kwargs["reasoning_effort"] = config.reasoning_effort

    return ChatOpenAI(**kwargs)


# Backward-compatible alias
def build_gemini_chat_model(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    reasoning_effort: str | None = None,
) -> Any:
    base = Config()
    cfg = Config(
        provider=base.provider,
        model=model or base.model,
        api_key=api_key or base.api_key,
        base_url=base_url or base.base_url,
        temperature=temperature if temperature is not None else base.temperature,
        timeout_s=timeout if timeout is not None else base.timeout_s,
        max_retries=max_retries if max_retries is not None else base.max_retries,
        reasoning_effort=reasoning_effort if reasoning_effort is not None else base.reasoning_effort,
    )
    return build_model(cfg)
