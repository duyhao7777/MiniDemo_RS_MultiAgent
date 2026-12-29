"""Model package: Gemini API client, MockLLM for offline testing, and factory."""
from .client import GeminiClient, GeminiError, LLM, MockLLM, build_model

__all__ = ["GeminiClient", "GeminiError", "LLM", "MockLLM", "build_model"]
