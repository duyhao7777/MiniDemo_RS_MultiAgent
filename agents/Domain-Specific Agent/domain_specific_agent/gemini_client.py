"""Gemini Developer API client with no third-party dependencies."""
from __future__ import annotations
import json
from pathlib import Path
from .settings import read_settings
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE = "https://generativelanguage.googleapis.com/v1beta"

class GeminiError(RuntimeError):
    pass

class GeminiClient:
    def __init__(self, model: str | None = None, api_key: str | None = None,
                 env_path: str | Path | None = None):
        try:
            settings = read_settings(env_path)
        except ValueError as exc:
            raise GeminiError(str(exc)) from None
        self.api_key = (api_key if api_key is not None else settings.get("GEMINI_API_KEY", "")).strip()
        self.model = (model if model is not None else settings.get("GEMINI_MODEL", "")).strip().removeprefix("models/")
        if not self.api_key or self.api_key.casefold() in {"your_api_key_here", "paste_your_api_key_here", "your_api_key"}:
            raise GeminiError("Open .env and fill GEMINI_API_KEY (do not commit it).")
        if self.model and not re.fullmatch(r"[a-zA-Z0-9._-]+", self.model):
            raise GeminiError("Invalid Gemini model name in .env or --model.")

    def _request(self, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = Request(BASE + path, data=data, headers={
            "x-goog-api-key": self.api_key, "Content-Type": "application/json"
        })
        try:
            with urlopen(req, timeout=60) as response:
                return json.load(response)
        except HTTPError as exc:
            hints = {400:"check model/request", 401:"check API key", 403:"check access/region",
                     404:"model not found; list models", 429:"quota exhausted; retry later"}
            raise GeminiError(f"Gemini HTTP {exc.code}: {hints.get(exc.code, 'service error')}") from None
        except (URLError, TimeoutError) as exc:
            raise GeminiError("Gemini network/timeout error.") from None

    def models(self) -> list[str]:
        # Pagination token encoded, key kept out of URL.
        from urllib.parse import urlencode
        models, token = [], None
        while True:
            page = self._request("/models" + ("?" + urlencode({"pageToken":token}) if token else ""))
            models.extend(m["name"] for m in page.get("models", [])
                          if "generateContent" in m.get("supportedGenerationMethods", [])
                          and m.get("name", "").startswith("models/gemini"))
            token = page.get("nextPageToken")
            if not token:
                return models

    def generate_json(self, system: str, payload: dict, schema: dict) -> dict:
        if not self.model:
            raise GeminiError("Set GEMINI_MODEL in .env to a model confirmed free-tier in your AI Studio project.")
        result = self._request(f"/models/{self.model}:generateContent", {
            "systemInstruction":{"parts":[{"text":system}]},
            "contents":[{"role":"user","parts":[{"text":json.dumps(payload, ensure_ascii=False)}]}],
            "generationConfig":{"temperature":0.1,"maxOutputTokens":4096,
                                "responseMimeType":"application/json","responseSchema":schema}
        })
        try:
            candidate = result["candidates"][0]
            if candidate.get("finishReason") not in (None, "STOP"):
                raise ValueError("incomplete model response")
            text = "".join(p.get("text","") for p in candidate["content"]["parts"]
                           if not p.get("thought",False))
            answer = json.loads(text)
            if not isinstance(answer,dict):
                raise ValueError("expected object")
            return answer
        except (KeyError, IndexError, TypeError, ValueError):
            raise GeminiError("Gemini returned no complete valid JSON; no results were accepted.") from None

