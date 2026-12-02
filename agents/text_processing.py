"""Chuẩn hóa văn bản tiếng Việt cho TF-IDF.

`TfidfVectorizer(strip_accents="unicode")` bỏ dấu bằng phân rã NFKD, nhưng chữ
"đ/Đ" là ký tự riêng (không phải "d" + dấu) nên vẫn giữ nguyên. Vì vậy truy vấn
có dấu như "điện thoại" thành "đien thoai" và không khớp catalog không dấu
"dien thoai". Hàm dưới đây xử lý cả trường hợp này.
"""

from __future__ import annotations

import re
import unicodedata

_D_TRANSLATION = str.maketrans({"đ": "d", "Đ": "d"})
_NON_WORD = re.compile(r"[^\w]+|_+")
_WHITESPACE = re.compile(r"\s+")


def normalize_vietnamese(text: str) -> str:
    """Đưa văn bản về dạng chữ thường, không dấu, tách token theo khoảng trắng.

    - chuyển "đ"/"Đ" thành "d";
    - bỏ mọi dấu thanh/dấu mũ (NFKD rồi loại ký tự combining);
    - thay dấu câu, gạch nối (ví dụ tag ``tai-nghe``) và gạch dưới bằng khoảng trắng.
    """
    text = unicodedata.normalize("NFC", text).lower().translate(_D_TRANSLATION)
    decomposed = unicodedata.normalize("NFKD", text)
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    spaced = _NON_WORD.sub(" ", without_marks)
    return _WHITESPACE.sub(" ", spaced).strip()
