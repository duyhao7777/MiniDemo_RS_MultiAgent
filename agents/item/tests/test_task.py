"""Task contract: stale output cleanup, code verification, and result reader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.item.tasks import (
    prepare_item_task,
    prepare_query_task,
    prepare_similar_task,
    read_item_vector,
    read_query_matches,
    read_similar_items,
    verify_item_vector,
    verify_query_matches,
    verify_similar_items,
)
from agents.item.tools.items import search_output_path
from agents.item.vector_space import ItemIndex


def _write_vector(workspace: Path, payload: dict) -> Path:
    path = workspace / "vectors" / f"{payload['product_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_prepare_clears_stale_output_and_verifier_rejects_missing_file(
    index: ItemIndex, workspace: Path
) -> None:
    stale = workspace / "vectors" / "P001.json"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("{}", encoding="utf-8")

    goal, verify = prepare_item_task("P001", index, workspace)

    assert "P001" in goal
    assert "vectors/P001.json" in goal
    assert not stale.exists()
    passed, detail = verify()
    assert passed is False
    assert "chưa có file vector" in detail

    with pytest.raises(ValueError, match="Unknown product_id"):
        prepare_item_task("P999", index, workspace)


def test_verifier_accepts_exact_vector_and_rejects_tampering(
    index: ItemIndex, workspace: Path
) -> None:
    expected = index.vector_for("P001")
    _write_vector(workspace, expected.model_dump())
    passed, detail = verify_item_vector(workspace, expected)
    assert passed is True
    assert expected.vector_space_id in detail

    # Wrong weights.
    tampered = expected.model_dump()
    first_term = next(iter(tampered["vector"]))
    tampered["vector"][first_term] += 0.1
    _write_vector(workspace, tampered)
    passed, detail = verify_item_vector(workspace, expected)
    assert passed is False
    assert "trọng số lệch" in detail

    # Wrong vector space / dim.
    wrong_space = expected.model_dump()
    wrong_space["vector_space_id"] = "deadbeefdeadbeef"
    _write_vector(workspace, wrong_space)
    passed, detail = verify_item_vector(workspace, expected)
    assert passed is False
    assert "vector_space_id" in detail

    # Missing weight term (keys differ).
    missing_term = expected.model_dump()
    missing_term["vector"].pop(first_term)
    _write_vector(workspace, missing_term)
    passed, detail = verify_item_vector(workspace, expected)
    assert passed is False
    assert "tập term" in detail

    # Invalid JSON / schema.
    (workspace / "vectors" / "P001.json").write_text("{broken", encoding="utf-8")
    passed, _ = verify_item_vector(workspace, expected)
    assert passed is False

    # Non-finite weights must be rejected even though Python's json module accepts NaN.
    nan_payload = expected.model_dump()
    nan_term = next(iter(nan_payload["vector"]))
    nan_payload["vector"][nan_term] = float("nan")
    (workspace / "vectors" / "P001.json").write_text(json.dumps(nan_payload), encoding="utf-8")
    passed, detail = verify_item_vector(workspace, expected)
    assert passed is False
    assert "schema" in detail


def test_read_item_vector_returns_file_or_raises(index: ItemIndex, workspace: Path) -> None:
    expected = index.vector_for("P001")
    with pytest.raises(ValueError):
        read_item_vector(workspace, "P001")

    _write_vector(workspace, expected.model_dump())
    assert read_item_vector(workspace, "P001") == expected

    wrong_id = expected.model_dump()
    wrong_id["product_id"] = "P002"
    (workspace / "vectors" / "P001.json").write_text(json.dumps(wrong_id), encoding="utf-8")
    with pytest.raises(ValueError, match="product"):
        read_item_vector(workspace, "P001")


def _write_similar(workspace: Path, payload: dict) -> Path:
    path = workspace / "similar" / f"{payload['seed_product_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_prepare_similar_clears_stale_and_verifier_rejects_bad_file(
    index: ItemIndex, workspace: Path
) -> None:
    stale = workspace / "similar" / "P001.json"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("{}", encoding="utf-8")

    goal, verify = prepare_similar_task("P001", 2, None, index, workspace)
    assert "P001" in goal and "k=2" in goal and "similar/P001.json" in goal
    assert not stale.exists()
    passed, detail = verify()
    assert passed is False
    assert "chưa có file similar" in detail

    expected = index.similar_payload("P001", k=2)
    _write_similar(workspace, expected.model_dump())
    passed, detail = verify_similar_items(workspace, expected)
    assert passed is True
    assert expected.vector_space_id in detail

    # Tampered ordering / score / count / metadata.
    swapped = expected.model_dump()
    swapped["items"] = list(reversed(swapped["items"]))
    _write_similar(workspace, swapped)
    passed, detail = verify_similar_items(workspace, expected)
    assert passed is False
    assert "#1" in detail

    scored = expected.model_dump()
    scored["items"][0]["similarity"] += 0.05
    _write_similar(workspace, scored)
    passed, detail = verify_similar_items(workspace, expected)
    assert passed is False
    assert "similarity" in detail

    short = expected.model_dump()
    short["items"] = short["items"][:1]
    _write_similar(workspace, short)
    passed, detail = verify_similar_items(workspace, expected)
    assert passed is False
    assert "phải có đúng 2 item" in detail

    renamed = expected.model_dump()
    renamed["items"][0]["title"] = "Sản phẩm bịa"
    _write_similar(workspace, renamed)
    passed, detail = verify_similar_items(workspace, expected)
    assert passed is False
    assert "metadata" in detail

    with pytest.raises(ValueError, match="Unknown product_id"):
        prepare_similar_task("P999", 2, None, index, workspace)
    with pytest.raises(ValueError, match="k"):
        prepare_similar_task("P001", 0, None, index, workspace)


def test_prepare_similar_supports_category_filter_and_read_back(
    index: ItemIndex, workspace: Path
) -> None:
    goal, verify = prepare_similar_task("P001", 5, "  Hair Care  ", index, workspace)
    assert "Hair Care" in goal
    assert "category_filter='Hair Care'" in goal

    expected = index.similar_payload("P001", k=5, category_filter="Hair Care")
    assert expected.category_filter == "Hair Care"
    assert [item.product_id for item in expected.items] == ["P002"]
    _write_similar(workspace, expected.model_dump())
    passed, _ = verify()
    assert passed is True
    assert read_similar_items(workspace, "P001") == expected

    wrong_seed = expected.model_dump()
    wrong_seed["seed_product_id"] = "P002"
    (workspace / "similar" / "P001.json").write_text(json.dumps(wrong_seed), encoding="utf-8")
    with pytest.raises(ValueError, match="seed"):
        read_similar_items(workspace, "P001")


def _write_search(workspace: Path, payload: dict) -> Path:
    path = workspace / search_output_path(
        payload["query"], payload["k"], payload["category_filter"]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_prepare_query_clears_stale_and_verifier_rejects_bad_file(
    index: ItemIndex, workspace: Path
) -> None:
    query = "dầu gội bồ kết"
    stale = workspace / search_output_path(query, 2, None)
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("{}", encoding="utf-8")

    goal, verify = prepare_query_task(query, 2, None, index, workspace)
    assert query in goal and "k=2" in goal and search_output_path(query, 2, None) in goal
    assert not stale.exists()
    passed, detail = verify()
    assert passed is False
    assert "chưa có file search" in detail

    expected = index.search_payload(query, k=2)
    _write_search(workspace, expected.model_dump())
    passed, detail = verify_query_matches(workspace, expected)
    assert passed is True
    assert expected.vector_space_id in detail

    changed_query = expected.model_dump()
    changed_query["query"] = "dầu gội khác"
    stale_path = workspace / search_output_path(query, 2, None)
    stale_path.write_text(json.dumps(changed_query, ensure_ascii=False), encoding="utf-8")
    passed, detail = verify_query_matches(workspace, expected)
    assert passed is False
    assert "query phải giữ nguyên" in detail

    # Restore the correct file for the remaining tampering checks.
    _write_search(workspace, expected.model_dump())

    reordered = expected.model_dump()
    if len(reordered["items"]) >= 2:
        reordered["items"] = list(reversed(reordered["items"]))
        _write_search(workspace, reordered)
        passed, detail = verify_query_matches(workspace, expected)
        assert passed is False
        assert "#1" in detail
    _write_search(workspace, expected.model_dump())

    scored = expected.model_dump()
    scored["items"][0]["similarity"] += 0.05
    _write_search(workspace, scored)
    passed, detail = verify_query_matches(workspace, expected)
    assert passed is False
    assert "similarity" in detail

    short = expected.model_dump()
    short["items"] = []
    _write_search(workspace, short)
    passed, detail = verify_query_matches(workspace, expected)
    assert passed is False
    assert "phải có đúng" in detail

    with pytest.raises(ValueError, match="query must not be empty"):
        prepare_query_task("  ", 2, None, index, workspace)
    with pytest.raises(ValueError, match="k"):
        prepare_query_task(query, 0, None, index, workspace)


def test_prepare_query_normalizes_filter_and_reads_back(
    index: ItemIndex, workspace: Path
) -> None:
    goal, verify = prepare_query_task("  dầu gội bồ kết  ", 5, "  Hair Care  ", index, workspace)
    assert "<query>\ndầu gội bồ kết\n</query>" in goal
    assert "Hair Care" in goal
    assert "category_filter='Hair Care'" in goal

    expected = index.search_payload("dầu gội bồ kết", k=5, category_filter="Hair Care")
    assert expected.query == "dầu gội bồ kết"
    assert expected.category_filter == "Hair Care"
    assert [item.product_id for item in expected.items] == ["P002"]
    _write_search(workspace, expected.model_dump())
    passed, _ = verify()
    assert passed is True
    assert read_query_matches(workspace, "  dầu gội bồ kết  ", 5, " Hair Care ") == expected

    wrong = expected.model_dump()
    wrong["category_filter"] = None
    wrong_path = workspace / search_output_path("dầu gội bồ kết", 5, "Hair Care")
    wrong_path.write_text(json.dumps(wrong), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        read_query_matches(workspace, "dầu gội bồ kết", 5, "Hair Care")
