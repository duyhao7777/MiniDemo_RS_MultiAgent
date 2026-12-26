"""Structured output: Pydantic validation for FinalAnswer and include_raw handling."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.item.schemas import (
    FinalAnswer,
    ItemVector,
    QueryMatches,
    SimilarItem,
    SimilarItems,
    TerminationReason,
)
from agents.item.vector_space import ItemIndex

from helpers import FINAL, ai_text, make_harness


def test_invalid_structured_output_returns_error(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    harness, _ = make_harness(
        workspace,
        [ai_text("Xong.")],
        index,
        catalog_path,
        artifact_path,
        final={"answer": "thiếu trường"},
    )

    result = harness.run("Làm gì đó")

    assert result.reason is TerminationReason.ERROR
    assert "FinalAnswer" in result.detail


def test_final_answer_schema_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        FinalAnswer.model_validate({**FINAL, "extra_field": "không được phép"})


def test_item_vector_schema_requires_positive_dimension() -> None:
    with pytest.raises(ValidationError):
        ItemVector.model_validate(
            {
                "product_id": "P001",
                "vector_space_id": "abc",
                "dim": 0,
                "vector": {},
                "normalized": True,
            }
        )


def test_similar_schemas_validate_ranges_and_forbid_extra_fields() -> None:
    item = {
        "product_id": "P002",
        "title": "Dầu gội",
        "category": "Hair Care",
        "sub_category": "Dầu gội",
        "brand": "Mộc Hương",
        "price_vnd": 185000,
        "rating": 4.4,
        "similarity": 0.5,
    }
    assert SimilarItem.model_validate(item).similarity == 0.5

    with pytest.raises(ValidationError):
        SimilarItem.model_validate({**item, "similarity": 1.2})
    with pytest.raises(ValidationError):
        SimilarItem.model_validate({**item, "similarity": -0.1})
    with pytest.raises(ValidationError):
        SimilarItem.model_validate({**item, "extra_field": "nope"})

    payload = {
        "seed_product_id": "P001",
        "vector_space_id": "space",
        "dim": 10,
        "k": 1,
        "category_filter": None,
        "items": [item],
    }
    assert SimilarItems.model_validate(payload).items[0].product_id == "P002"
    with pytest.raises(ValidationError):
        SimilarItems.model_validate({**payload, "k": 0})

    query_payload = {
        "query": "dầu gội",
        "vector_space_id": "space",
        "dim": 10,
        "k": 1,
        "category_filter": None,
        "items": [item],
    }
    assert QueryMatches.model_validate(query_payload).query == "dầu gội"
    with pytest.raises(ValidationError):
        QueryMatches.model_validate({**query_payload, "k": 0})
    with pytest.raises(ValidationError):
        QueryMatches.model_validate({**query_payload, "extra_field": "nope"})


def test_finalizer_accepts_include_raw_shape_and_counts_tokens(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    raw_message = ai_text("{}", usage=(11, 7))
    final = {"raw": raw_message, "parsed": FINAL, "parsing_error": None}
    harness, _ = make_harness(
        workspace, [ai_text("Đã xong.")], index, catalog_path, artifact_path, final=final
    )

    result = harness.run("Làm gì đó")

    assert result.reason is TerminationReason.COMPLETED
    assert result.answer == FinalAnswer.model_validate(FINAL)
    assert result.input_tokens == 10 + 11
    assert result.output_tokens == 5 + 7
