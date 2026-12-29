"""Read the agent's two local .env settings without installing a package.

Explicit arguments > process environment > module-root .env. Never change the
process environment, search unrelated directories, or interpolate variables.
"""
from pathlib import Path
import os

DEFAULT_ENV = Path(__file__).resolve().parent.parent / ".env"
KEYS = {"GEMINI_API_KEY", "GEMINI_MODEL"}

def read_settings(env_path: str | Path | None = None) -> dict[str, str]:
    path = Path(env_path) if env_path is not None else DEFAULT_ENV
    settings: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        lines = []
    except (OSError, UnicodeError):
        raise ValueError("Cannot read .env; check file permissions and UTF-8 encoding.") from None
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, raw = line.partition("=")
        name = name.strip()
        if not sep or name not in KEYS:
            continue
        value = raw.strip()
        if value.startswith(("'", '"')):
            quote = value[0]
            end = value.find(quote, 1)
            if end < 0 or (value[end+1:].strip() and not value[end+1:].strip().startswith("#")):
                raise ValueError(f"Invalid quoted value in .env line {number}.")
            value = value[1:end]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        settings[name] = value
    # Preserve normal deployment overrides; never print sensitive values.
    for name in KEYS:
        if name in os.environ:
            settings[name] = os.environ[name]
    return settings
