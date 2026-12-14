import json
from pathlib import Path

import pytest

from agents import (
    CoordinatorAgent,
    Product,
    QueryParser,
    StructuredQuery,
    load_catalog,
)
from agents.query_parser import (
    REASON_EMPTY,
    REASON_LANGUAGE,
    REASON_NO_PRODUCT_TERMS,
    STATUS_NOT_UNDERSTOOD,
    STATUS_OK,
    STATUS_PARTIAL,
    USD_TO_VND,
)

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "experiments" / "parser_queries.json").read_text(encoding="utf-8"))[
    "cases"
]


@pytest.fixture(scope="module")
def products():
    return load_catalog(ROOT / "data" / "catalog.csv")


@pytest.fixture(scope="module")
def parser(products):
    return QueryParser(products)


def flatten(result) -> dict:
    data = result.to_dict()
    query = data["query"]
    return {
        "status": data["status"],
        "reason": data["reason"],
        "keywords": query["keywords"],
        "category": query["category"],
        "product_type": query["product_type"],
        "seed_product_id": query["seed_product_id"],
        **query["constraints"],
    }


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_sample_english_queries(parser, case) -> None:
    actual = flatten(parser.parse(case["message"]))
    expected = case["expected"]
    assert {key: actual[key] for key in expected} == expected


def test_output_matches_structured_query_contract(parser, products) -> None:
    result = parser.parse("moisturizing shampoo under $15")
    assert isinstance(result.query, StructuredQuery)
    # Round-trip through the dict form Coordinator accepts.
    assert StructuredQuery.from_dict(result.to_dict()["query"]) == result.query
    assert result.query.category in {p.category for p in products}


def test_category_is_always_a_catalog_label(parser, products) -> None:
    categories = {p.category for p in products}
    for case in CASES:
        category = parser.parse(case["message"]).query.category
        assert category is None or category in categories


def test_product_type_always_matches_some_catalog_product(parser, products) -> None:
    # Coordinator filters product_type as a substring of title/sub_category/tags.
    haystack = [
        " ".join((p.title, p.sub_category, " ".join(p.tags))).casefold() for p in products
    ]
    for case in CASES:
        product_type = parser.parse(case["message"]).query.product_type
        if product_type is not None:
            assert any(product_type in text for text in haystack)


def test_prices_are_vnd_ints(parser) -> None:
    query = parser.parse("serum between $10 and $25").query
    assert query.constraints.min_price == 10 * USD_TO_VND
    assert query.constraints.max_price == 25 * USD_TO_VND
    assert isinstance(query.constraints.min_price, int)


@pytest.mark.parametrize(
    ("message", "min_price", "max_price"),
    [
        ("lipstick under $19.99", None, 499_750),
        ("lipstick below 1,000,000 vnd", None, 1_000_000),
        ("lipstick less than 300k", None, 300_000),
        ("lipstick from $40 to $10", 250_000, 1_000_000),  # bounds swapped
        ("lipstick $10-20", 250_000, 500_000),  # currency written once
        ("lipstick 2 and 3", None, None),  # bare numbers are not a range
        ("2 in 1 shampoo", None, None),
    ],
)
def test_price_parsing(parser, message, min_price, max_price) -> None:
    constraints = parser.parse(message).query.constraints
    assert (constraints.min_price, constraints.max_price) == (min_price, max_price)


def test_assumed_currency_is_reported(parser) -> None:
    result = parser.parse("shampoo under 20")
    assert result.status == STATUS_PARTIAL
    assert "assumed_currency_usd" in result.warnings


def test_ui_seed_takes_precedence(parser) -> None:
    result = parser.parse("like P002 but cheaper", seed_product_id="p001")
    assert result.query.seed_product_id == "P001"
    assert "ignored_product_id_in_message" in result.warnings


def test_unknown_ui_seed_is_dropped(parser) -> None:
    result = parser.parse("shampoo", seed_product_id="P999")
    assert result.query.seed_product_id is None
    assert "unknown_seed_product_id" in result.warnings


def test_seed_only_request_is_understood(parser) -> None:
    result = parser.parse("", seed_product_id="P010")
    assert result.status == STATUS_OK
    assert result.query == StructuredQuery(seed_product_id="P010")


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("", REASON_EMPTY),
        ("sữa rửa mặt cho da dầu", REASON_LANGUAGE),
        ("blah blah", REASON_NO_PRODUCT_TERMS),
    ],
)
def test_not_understood_reports_reason(parser, message, reason) -> None:
    result = parser.parse(message)
    assert result.status == STATUS_NOT_UNDERSTOOD
    assert not result.understood
    assert result.reason == reason


def test_vnd_symbol_is_not_mistaken_for_vietnamese(parser) -> None:
    result = parser.parse("body lotion under 500.000đ")
    assert result.understood
    assert result.query.constraints.max_price == 500_000


def test_unknown_fields_stay_empty(parser) -> None:
    query = parser.parse("hydrating cream").query
    assert query.constraints.min_price is None and query.constraints.max_price is None
    assert query.seed_product_id is None


def test_category_from_catalog_not_hardcoded() -> None:
    soap = Product("X1", "Lavender soap bar", "Bath", "B", "soap", ("soap",), 1000)
    parser = QueryParser([soap])
    query = parser.parse("lavender soap").query
    assert query.product_type == "soap"
    assert query.category == "Bath"  # whatever category the catalog uses


def test_empty_catalog_is_rejected() -> None:
    with pytest.raises(ValueError):
        QueryParser([])


@pytest.mark.parametrize(
    ("message", "expected_term"),
    [
        ("moisturizing shampoo", "shampoo"),
        ("gel nail polish", "polish"),
        ("volumizing mascara", "mascara"),
    ],
)
def test_parsed_query_drives_current_coordinator(parser, products, message, expected_term) -> None:
    query = parser.parse(message).query
    coordinator = CoordinatorAgent(products)
    results, _ = coordinator.recommend(
        seed_product_id=query.seed_product_id,
        preferences=query.keywords,
        preferred_category=query.category,
        limit=3,
    )
    assert expected_term in results[0].product.searchable_text.lower()
