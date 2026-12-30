"""LLM-powered app: Gemini model setup through LangChain."""

from __future__ import annotations

from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from ..config import MISSING_API_KEY_MESSAGE, Config


def build_model(config: Config) -> Any:
    """Build the Gemini chat model from harness configuration."""
    if not config.api_key:
        raise RuntimeError(MISSING_API_KEY_MESSAGE)

    return ChatGoogleGenerativeAI(
        model=config.model,
        google_api_key=config.api_key,
        max_retries=2,
        timeout=120,
    )
