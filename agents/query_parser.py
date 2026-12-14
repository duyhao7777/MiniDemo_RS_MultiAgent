"""Parser: English shopping question -> `StructuredQuery` (parser -> Coordinator contract).

Rule-based and deterministic on purpose: the catalog is small and fixed
(Amazon `All_Beauty`), and every value the parser outputs must be traceable to
the message or to the catalog. Fields the parser cannot determine stay
`None`/empty, never guessed (see README, "Quyết định triển khai đã chốt" #1, #5).

    parser = QueryParser(products)
    result = parser.parse("moisturizing shampoo under $15")
    result.status          # "ok" | "partial" | "not_understood"
    result.query           # StructuredQuery(keywords=..., category="Hair Care", ...)

Only English is supported; a Vietnamese message is reported as
`not_understood` with reason `unsupported_language` instead of being parsed.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Iterable

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .data import Product
from .structured_query import PriceConstraints, StructuredQuery
from .text_processing import tokenize

# Same rate as scripts/prepare_amazon_dataset.py, which built Product.price_vnd from USD.
USD_TO_VND = 25_000

STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_NOT_UNDERSTOOD = "not_understood"

REASON_EMPTY = "empty_message"
REASON_LANGUAGE = "unsupported_language"
REASON_NO_PRODUCT_TERMS = "no_product_terms"

# Synonyms -> canonical catalog category. A label missing from the loaded
# catalog is dropped at init, so the parser never outputs an unknown category.
CATEGORY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "Hair Care": ("hair care", "haircare", "hair", "scalp"),
    "Skin Care": ("skin care", "skincare", "skin", "facial", "face"),
    "Makeup": ("makeup", "make-up", "make up", "cosmetics", "cosmetic"),
    "Nail Care": ("nail care", "nails", "nail", "manicure", "pedicure"),
    "Fragrance": ("fragrance", "fragrances", "perfume", "perfumes", "cologne", "scent"),
    "Personal Care": ("personal care", "personal hygiene", "hygiene", "shaving", "oral care"),
}

# Phrases where a category word does not express the category ("fragrance-free
# foundation" is makeup, not fragrance). They stay in the keywords.
NON_CATEGORY_PHRASES = (
    r"fragrance[\s-]*free",
    r"scent[\s-]*free",
    r"(?:free\s+of|without|no)\s+(?:fragrance|perfume|scent)",
)

# Product types the parser recognises. The value output is what Coordinator
# matches as a substring of title/sub_category/tags, so a type is only output
# when it occurs in the loaded catalog (checked at init). The category a type
# implies is read from the catalog too (see `QueryParser._type_category`).
PRODUCT_TYPES: tuple[str, ...] = (
    "shampoo", "conditioner", "hair oil", "hair mask", "hair dryer", "hair clip",
    "shower cap", "curler", "comb", "wig",
    "serum", "moisturizer", "cleanser", "sunscreen", "toner", "lotion", "face mask",
    "eye cream",
    "lipstick", "lip gloss", "mascara", "eyeliner", "eyeshadow", "foundation",
    "concealer", "blush", "primer", "makeup brush", "false lashes",
    "nail polish", "gel polish", "nail file", "nail clipper",
    "eau de parfum", "eau de toilette", "perfume", "cologne", "body mist",
    "deodorant", "toothbrush", "toothpaste", "razor", "soap",
)
# A type implies a category only when at least this share of the catalog
# products of that type sit in one category.
TYPE_CATEGORY_MIN_SHARE = 0.6

# Words that carry no product intent in a shopping request.
FILLER_WORDS = frozenset(
    {
        "want", "wants", "need", "needs", "looking", "look", "search", "searching",
        "recommend", "recommendation", "recommendations", "suggest", "suggestion",
        "show", "find", "buy", "get", "give", "gift", "please", "pls", "thanks",
        "product", "products", "item", "items", "thing", "things", "stuff",
        "something", "anything", "good", "great", "best", "nice", "like", "similar",
        "price", "priced", "cost", "costs", "budget", "cheap", "cheaper",
        "affordable", "expensive", "inexpensive", "dollar", "dollars", "usd",
        "bucks", "vnd", "dong", "money", "hi", "hello", "hey", "ok", "okay",
        "would", "could", "can", "let", "maybe", "really", "pretty", "help",
        "tell", "know", "shop", "shopping", "store", "today", "buying",
    }
)
STOP_WORDS = (ENGLISH_STOP_WORDS | FILLER_WORDS) - {"free"}  # keep "sulfate free"
VAGUE_PRICE_WORDS = ("cheap", "cheaper", "affordable", "budget", "inexpensive", "expensive", "pricey")

# Letters that only occur in Vietnamese among the languages we expect.
_VIETNAMESE_CHARS = re.compile(
    r"[ăâđêôơưàảãạằẳẵặầẩẫậèẻẽẹềểễệìỉĩịòỏõọồổỗộờởỡợùủũụừửữựỳỷỹỵ]", re.IGNORECASE
)
_VND_SUFFIX = re.compile(r"(?<=\d)\s*(?:vnđ|đ)", re.IGNORECASE)
_SEED_ID = re.compile(r"\b[pP]\d{3,}\b")

_CURRENCY_BEFORE = r"(?P<pre>\$|usd\s*|vnd\s*)?"
_NUMBER = r"(?P<num>\d+(?:[.,]\d+)*)"
_UNIT = r"\s*(?P<unit>k\b|m\b|thousand\b|million\b|mil\b)?"
_CURRENCY_AFTER = r"\s*(?P<post>\$|usd\b|dollars?\b|bucks\b|vnd\b|vnđ|đ|dong\b|d\b)?"
_AMOUNT = _CURRENCY_BEFORE + _NUMBER + _UNIT + _CURRENCY_AFTER


def _named(pattern: str, suffix: str) -> str:
    return re.sub(r"\(\?P<(\w+)>", lambda m: f"(?P<{m.group(1)}{suffix}>", pattern)


_RANGE = re.compile(
    r"(?P<lead>\b(?:between|from)\s*)?" + _named(_AMOUNT, "1")
    + r"\s*(?:-|–|to|and)\s*" + _named(_AMOUNT, "2"),
    re.IGNORECASE,
)
_MAX = re.compile(
    r"(?:under|below|less\s+than|cheaper\s+than|lower\s+than|up\s+to|at\s+most|"
    r"no\s+more\s+than|not\s+more\s+than|max(?:imum)?|within|<=?)\s*" + _AMOUNT,
    re.IGNORECASE,
)
_MIN = re.compile(
    r"(?:over|above|more\s+than|at\s+least|min(?:imum)?|starting\s+at|>=?)\s*" + _AMOUNT,
    re.IGNORECASE,
)
_AROUND = re.compile(
    r"(?:around|about|approximately|approx\.?|roughly|~)\s*" + _AMOUNT, re.IGNORECASE
)
AROUND_TOLERANCE = 0.2


@dataclass(frozen=True)
class ParseResult:
    """Parser output: the structured query plus how much of the message was understood.

    - `status="ok"`: understood with no caveats.
    - `status="partial"`: usable query, but see `warnings` (assumed currency,
      ambiguous category, unknown terms, ...).
    - `status="not_understood"`: no product intent found; `reason` says why.
      UI should ask the user to rephrase instead of calling Coordinator.
    """

    query: StructuredQuery
    status: str
    reason: str | None = None
    warnings: tuple[str, ...] = ()
    unknown_terms: tuple[str, ...] = ()

    @property
    def understood(self) -> bool:
        return self.status != STATUS_NOT_UNDERSTOOD

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "reason": self.reason,
            "warnings": list(self.warnings),
            "unknown_terms": list(self.unknown_terms),
            "query": asdict(self.query),
        }


@dataclass
class _Price:
    min_price: int | None = None
    max_price: int | None = None
    warnings: list[str] = field(default_factory=list)


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    words = [re.escape(word) for word in re.split(r"[\s-]+", phrase)]
    # Allow a plural "s"/"es" on the last word ("shampoos", "brushes").
    return re.compile(r"\b" + r"[\s-]+".join(words) + r"(?:e?s)?\b", re.IGNORECASE)


def _parse_number(raw: str) -> float:
    """'1,000,000' / '1.000.000' -> 1000000; '19.99' / '19,99' -> 19.99."""
    groups = re.split(r"[.,]", raw)
    if len(groups) > 1 and all(len(group) == 3 for group in groups[1:]):
        return float("".join(groups))
    if len(groups) == 2:
        return float(f"{groups[0]}.{groups[1]}")
    return float("".join(groups))


def _amount_to_vnd(match: re.Match[str], suffix: str, warnings: list[str]) -> int:
    value = _parse_number(match.group("num" + suffix))
    unit = (match.group("unit" + suffix) or "").lower()
    currency = (
        (match.group("pre" + suffix) or "").strip().lower()
        or (match.group("post" + suffix) or "").strip().lower()
    )
    if unit in ("k", "thousand"):
        value *= 1_000
    elif unit in ("m", "million", "mil"):
        value *= 1_000_000

    if currency in ("$", "usd", "dollar", "dollars", "bucks"):
        return int(round(value * USD_TO_VND))
    if currency:  # vnd / vnđ / đ / dong / d
        return int(round(value))
    if unit:  # "500k" without currency: Vietnamese shorthand for VND
        warnings.append("assumed_currency_vnd")
        return int(round(value))
    # Bare number: small values are USD prices (English UI), large ones VND.
    if value < 1_000:
        warnings.append("assumed_currency_usd")
        return int(round(value * USD_TO_VND))
    warnings.append("assumed_currency_vnd")
    return int(round(value))


class QueryParser:
    def __init__(self, products: Iterable[Product]) -> None:
        products = list(products)
        if not products:
            raise ValueError("QueryParser needs a non-empty catalog")
        self.categories = frozenset(product.category for product in products)
        self.product_ids = frozenset(product.product_id for product in products)

        self._vocabulary = frozenset(
            token for product in products for token in tokenize(product.searchable_text)
        )
        type_haystack = [
            " ".join((p.title, p.sub_category, " ".join(p.tags))).casefold() for p in products
        ]
        self._category_patterns = [
            (category, _phrase_pattern(synonym))
            for category, synonyms in CATEGORY_SYNONYMS.items()
            if category in self.categories
            for synonym in synonyms
        ]
        # Longest phrase first so "nail polish" wins over "polish"/"nail".
        self._type_patterns = [
            (product_type, _phrase_pattern(product_type))
            for product_type in sorted(PRODUCT_TYPES, key=len, reverse=True)
        ]
        self._type_category: dict[str, str | None] = {}
        for product_type in PRODUCT_TYPES:
            counts = Counter(
                product.category
                for product, text in zip(products, type_haystack)
                if product_type in text
            )
            if not counts:
                continue  # type absent from catalog -> never output
            category, count = counts.most_common(1)[0]
            share = count / sum(counts.values())
            self._type_category[product_type] = (
                category if share >= TYPE_CATEGORY_MIN_SHARE else None
            )
        self._non_category = re.compile("|".join(NON_CATEGORY_PHRASES), re.IGNORECASE)

    def parse(self, message: str, seed_product_id: str | None = None) -> ParseResult:
        """Parse one chat message. `seed_product_id` is the product the UI has
        open (if any) and takes precedence over an ID typed in the message."""
        message = (message or "").strip()
        warnings: list[str] = []
        seed = self._resolve_seed(message, seed_product_id, warnings)

        if not message and seed is None:
            return ParseResult(StructuredQuery(), STATUS_NOT_UNDERSTOOD, REASON_EMPTY)
        if _VIETNAMESE_CHARS.search(_VND_SUFFIX.sub(" ", message)):
            return ParseResult(
                StructuredQuery(seed_product_id=seed),
                STATUS_NOT_UNDERSTOOD,
                REASON_LANGUAGE,
                tuple(warnings),
            )

        text = _SEED_ID.sub(" ", message)
        price, text = self._extract_price(text)
        warnings.extend(price.warnings)

        product_type = self._extract_product_type(text, warnings)
        category = self._extract_category(text, product_type, warnings)
        keywords = [token for token in tokenize(text) if token not in STOP_WORDS and not token.isdigit()]
        keywords = list(dict.fromkeys(keywords))  # dedupe, keep order
        unknown = tuple(token for token in keywords if token not in self._vocabulary)
        if unknown:
            warnings.append("unknown_terms")

        query = StructuredQuery(
            keywords=" ".join(keywords),
            category=category,
            product_type=product_type,
            constraints=PriceConstraints(price.min_price, price.max_price),
            seed_product_id=seed,
        )
        has_intent = (
            seed is not None
            or category is not None
            or product_type is not None
            or len(unknown) < len(keywords)
        )
        if not has_intent:
            return ParseResult(
                query, STATUS_NOT_UNDERSTOOD, REASON_NO_PRODUCT_TERMS, tuple(warnings), unknown
            )
        status = STATUS_PARTIAL if warnings else STATUS_OK
        return ParseResult(query, status, None, tuple(warnings), unknown)

    def _resolve_seed(
        self, message: str, seed_product_id: str | None, warnings: list[str]
    ) -> str | None:
        explicit = (seed_product_id or "").strip().upper() or None
        mentioned = [match.group(0).upper() for match in _SEED_ID.finditer(message)]
        if explicit is not None:
            if explicit not in self.product_ids:
                warnings.append("unknown_seed_product_id")
                explicit = None
            if any(pid != explicit for pid in mentioned):
                warnings.append("ignored_product_id_in_message")
            return explicit
        known = [pid for pid in dict.fromkeys(mentioned) if pid in self.product_ids]
        if len(known) < len(set(mentioned)):
            warnings.append("unknown_seed_product_id")
        if len(known) > 1:
            warnings.append("multiple_product_ids")
        return known[0] if known else None

    def _extract_price(self, text: str) -> tuple[_Price, str]:
        price = _Price()

        def cut(match: re.Match[str]) -> None:
            nonlocal text
            text = text[: match.start()] + " " + text[match.end():]

        match = next(
            (
                m
                for m in _RANGE.finditer(text)
                # "2 and 3" alone is not a price: need "between/from" or a currency/unit.
                if m.group("lead")
                or any(m.group(g) for g in ("pre1", "post1", "unit1", "pre2", "post2", "unit2"))
            ),
            None,
        )
        if match:
            low = _amount_to_vnd(match, "1", price.warnings)
            # "$10-20": the currency written once applies to both ends.
            if not (match.group("pre2") or match.group("post2")) and (
                match.group("pre1") or match.group("post1")
            ):
                high = _amount_to_vnd(_CopyCurrency(match), "2", price.warnings)
            else:
                high = _amount_to_vnd(match, "2", price.warnings)
            if low > high:
                low, high = high, low
                price.warnings.append("swapped_price_bounds")
            price.min_price, price.max_price = low, high
            cut(match)
        else:
            if match := _MAX.search(text):
                price.max_price = _amount_to_vnd(match, "", price.warnings)
                cut(match)
            if match := _MIN.search(text):
                price.min_price = _amount_to_vnd(match, "", price.warnings)
                cut(match)
            if price.min_price is None and price.max_price is None:
                if match := _AROUND.search(text):
                    center = _amount_to_vnd(match, "", price.warnings)
                    price.min_price = int(round(center * (1 - AROUND_TOLERANCE)))
                    price.max_price = int(round(center * (1 + AROUND_TOLERANCE)))
                    cut(match)
            if (
                price.min_price is not None
                and price.max_price is not None
                and price.min_price > price.max_price
            ):
                price.warnings.append("conflicting_price_bounds")
                price.min_price = price.max_price = None

        if price.min_price is None and price.max_price is None:
            if any(re.search(rf"\b{word}\b", text, re.IGNORECASE) for word in VAGUE_PRICE_WORDS):
                price.warnings.append("vague_price_ignored")
        price.warnings = list(dict.fromkeys(price.warnings))
        return price, text

    def _extract_product_type(self, text: str, warnings: list[str]) -> str | None:
        found: list[tuple[int, str]] = []
        taken: list[tuple[int, int]] = []
        for product_type, pattern in self._type_patterns:
            for match in pattern.finditer(text):
                span = match.span()
                if any(span[0] < end and start < span[1] for start, end in taken):
                    continue  # part of a longer type already matched
                taken.append(span)
                found.append((span[0], product_type))
        found.sort()
        types = list(dict.fromkeys(product_type for _, product_type in found))
        if not types:
            return None
        if len(types) > 1:
            warnings.append("multiple_product_types")
        product_type = types[0]
        if product_type not in self._type_category:
            warnings.append("product_type_not_in_catalog")
            return None
        return product_type

    def _extract_category(
        self, text: str, product_type: str | None, warnings: list[str]
    ) -> str | None:
        scan = self._non_category.sub(" ", text)
        mentioned = list(
            dict.fromkeys(
                category
                for category, pattern in self._category_patterns
                if pattern.search(scan)
            )
        )
        implied = self._type_category.get(product_type) if product_type else None

        if len(mentioned) > 1:
            # e.g. "hair and skin": several categories -> do not pick one.
            if implied in mentioned:
                return implied
            warnings.append("multiple_categories")
            return None
        if mentioned and implied is not None and implied != mentioned[0]:
            # "foundation for sensitive skin": the product type is the more
            # specific signal; "skin" only describes it.
            warnings.append("category_conflicts_with_product_type")
            return implied
        return mentioned[0] if mentioned else implied


class _CopyCurrency:
    """View of a range match where end 2 borrows end 1's currency."""

    def __init__(self, match: re.Match[str]) -> None:
        self._match = match

    def group(self, name: str) -> str | None:
        if name in ("pre2", "post2"):
            return self._match.group(name[:-1] + "1")
        return self._match.group(name)
