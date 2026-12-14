"""Tách token văn bản cho parser, giải thích và giao diện.

Theo quyết định chung, demo chỉ hỗ trợ tiếng Anh: luồng gợi ý (TF-IDF trong
`CatalogAgent`) **không** còn bước chuẩn hóa tiếng Việt; vectorizer tự lowercase
và `strip_accents="unicode"`.

- `tokenize()`: tách token tiếng Anh, dùng cho parser (`agents/query_parser.py`).
- `normalize_vietnamese()`: chỉ còn để `ExplanationAgent.explain()` (giải thích
  tiếng Việt cũ) và UI hiện tại so khớp từ khóa; không dùng trong retrieval/ranking.
"""

from __future__ import annotations

import re
import unicodedata

_TOKEN = re.compile(r"[a-z0-9]+")
_D_TRANSLATION = str.maketrans({"đ": "d", "Đ": "d"})
_NON_WORD = re.compile(r"[^\w]+|_+")
_WHITESPACE = re.compile(r"\s+")


def _strip_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def tokenize(text: str) -> list[str]:
    """Chữ thường, bỏ dấu Latin (``café`` → ``cafe``), tách theo ký tự không phải chữ/số.

    Gạch nối và gạch dưới cũng là dấu tách, nên tag ``hair-care`` → ``hair``, ``care``.
    """
    return _TOKEN.findall(_strip_marks(text.lower()))


def normalize_vietnamese(text: str) -> str:
    """Chữ thường, không dấu (kể cả ``đ`` → ``d``), token cách nhau bởi khoảng trắng."""
    text = unicodedata.normalize("NFC", text).lower().translate(_D_TRANSLATION)
    spaced = _NON_WORD.sub(" ", _strip_marks(text))
    return _WHITESPACE.sub(" ", spaced).strip()
