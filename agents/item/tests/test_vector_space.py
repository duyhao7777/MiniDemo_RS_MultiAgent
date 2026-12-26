"""Vector space: TF-IDF parity, shared artifact encoding, and validation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer

from agents.item.vector_space import (
    ItemIndex,
    TfidfVectorSpace,
    build_index,
    ensure_vector_space,
    load_catalog,
)

from conftest import FIXTURE_ROWS, write_catalog


def test_encode_matches_sklearn_tfidf_and_is_l2_normalized(index: ItemIndex, catalog_path: Path) -> None:
    products = load_catalog(catalog_path)
    space = index.space
    assert space.vector_space_id

    reference = TfidfVectorizer(**space.text_config)
    reference.fit([product.searchable_text for product in products])
    feature_names = reference.get_feature_names_out()

    for product in products:
        actual = space.encode(product.searchable_text)
        row = reference.transform([product.searchable_text]).toarray()[0]
        expected = {
            str(feature_names[i]): float(row[i])
            for i in range(len(feature_names))
            if row[i] > 0
        }
        assert set(actual) == set(expected)
        for term, weight in expected.items():
            assert actual[term] == pytest.approx(weight, rel=1e-9, abs=1e-12)
        assert math.sqrt(sum(value * value for value in actual.values())) == pytest.approx(1.0)
        assert all(value > 0 for value in actual.values())


def test_artifact_roundtrip_and_user_profile_text_encoding(index: ItemIndex, artifact_path: Path) -> None:
    space = index.space
    space.save(artifact_path)

    loaded = TfidfVectorSpace.load(artifact_path)
    assert loaded.vector_space_id == space.vector_space_id
    assert loaded.dim == space.dim
    assert loaded.vocabulary == space.vocabulary

    # A future user agent can encode profile text into the same space using only the artifact.
    profile_text = "Tôi thích sữa rửa mặt trà xanh cho da dầu mụn, ưu tiên làm sạch sâu và dịu nhẹ"
    user_vector = loaded.encode(profile_text)
    assert user_vector
    assert set(user_vector) <= set(space.vocabulary)
    assert math.sqrt(sum(value * value for value in user_vector.values())) == pytest.approx(1.0)

    # A completely out-of-vocabulary string yields an empty sparse vector.
    assert loaded.encode("zzzz qqqq xxxx") == {}


def test_artifact_is_rebuilt_when_catalog_changes(
    catalog_path: Path, artifact_path: Path
) -> None:
    first = ensure_vector_space(catalog_path, artifact_path)
    assert TfidfVectorSpace.load(artifact_path).vector_space_id == first.vector_space_id

    modified_rows = [dict(row) for row in FIXTURE_ROWS]
    modified_rows[0]["description"] += " Bổ sung thêm chiết xuất hoa cúc và tảo biển."
    write_catalog(catalog_path, modified_rows)

    second = ensure_vector_space(catalog_path, artifact_path)
    assert second.vector_space_id != first.vector_space_id
    assert TfidfVectorSpace.load(artifact_path).vector_space_id == second.vector_space_id


def test_corrupt_artifact_is_rebuilt(catalog_path: Path, artifact_path: Path) -> None:
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text("{not-valid-json", encoding="utf-8")

    space = ensure_vector_space(catalog_path, artifact_path)

    assert space.dim > 0
    assert json.loads(artifact_path.read_text(encoding="utf-8"))["vector_space_id"] == space.vector_space_id


def test_artifact_validation_rejects_tampered_space_id(
    catalog_path: Path, artifact_path: Path
) -> None:
    index = build_index(catalog_path, artifact_path)
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    payload["vector_space_id"] = "0000000000000000"
    artifact_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="vector_space_id"):
        TfidfVectorSpace.load(artifact_path)

    # ensure_vector_space treats it as corrupt, rebuilds, and keeps working.
    rebuilt = ensure_vector_space(catalog_path, artifact_path)
    assert rebuilt.vector_space_id == index.space.vector_space_id


def test_item_vector_schema_forbids_extra_fields(index: ItemIndex) -> None:
    payload = index.vector_for("P001").model_dump()
    payload["extra_field"] = "not allowed"

    with pytest.raises(ValidationError):
        type(index.vector_for("P001")).model_validate(payload)


def test_catalog_validation_rejects_duplicate_ids_and_unknown_product(
    tmp_path: Path, catalog_path: Path
) -> None:
    duplicate_rows = [dict(FIXTURE_ROWS[0]), dict(FIXTURE_ROWS[0])]
    bad_path = write_catalog(tmp_path / "duplicate.csv", duplicate_rows)
    with pytest.raises(ValueError, match="unique"):
        load_catalog(bad_path)

    index = build_index(catalog_path, tmp_path / "artifacts" / "space.json")
    with pytest.raises(ValueError, match="Unknown product_id"):
        index.get("P999")
