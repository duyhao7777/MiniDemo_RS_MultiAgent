"""Tools & sandbox: catalog lookup, vector output file, and path traversal protection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.item.schemas import ItemVector, QueryMatches, SimilarItems
from agents.item.tools import Sandbox, build_item_tools
from agents.item.vector_space import ItemIndex


def _tool_map(index: ItemIndex, workspace: Path) -> dict[str, object]:
    return {tool.name: tool for tool in build_item_tools(index, workspace)}


def test_list_products_and_get_product(index: ItemIndex, workspace: Path) -> None:
    tools = _tool_map(index, workspace)

    listed = tools["list_products"].invoke({"limit": 2})
    assert [item["product_id"] for item in listed] == ["P001", "P002"]
    assert set(listed[0]) >= {"product_id", "title", "category", "brand"}

    product = tools["get_product"].invoke({"product_id": " P003 "})
    assert product["product_id"] == "P003"
    assert product["tags"] == ["makeup", "son-moi", "dau-jojoba", "duong-am-moi", "moi-kho"]

    with pytest.raises(ValueError, match="Unknown product_id"):
        tools["get_product"].invoke({"product_id": "P999"})
    with pytest.raises(ValueError, match="limit"):
        tools["list_products"].invoke({"limit": 0})


def test_compute_item_vector_writes_valid_vector_and_summary(index: ItemIndex, workspace: Path) -> None:
    tools = _tool_map(index, workspace)

    summary = tools["compute_item_vector"].invoke({"product_id": "P002"})

    expected = index.vector_for("P002")
    output_path = workspace / "vectors" / "P002.json"
    assert output_path.is_file()
    stored = ItemVector.model_validate(json.loads(output_path.read_text(encoding="utf-8")))
    assert stored == expected
    assert summary["product_id"] == "P002"
    assert summary["vector_space_id"] == expected.vector_space_id
    assert summary["dim"] == expected.dim
    assert summary["nonzero_terms"] == len(expected.vector)
    assert summary["normalized"] is True
    assert summary["output_path"] == "vectors/P002.json"
    assert summary["top_terms"]
    assert summary["top_terms"][0]["weight"] >= summary["top_terms"][-1]["weight"]


def test_compute_item_vector_rejects_unknown_product(index: ItemIndex, workspace: Path) -> None:
    tools = _tool_map(index, workspace)

    with pytest.raises(ValueError, match="Unknown product_id"):
        tools["compute_item_vector"].invoke({"product_id": "P999"})

    assert not (workspace / "vectors").exists()


def test_find_similar_items_tool_writes_verified_payload(index: ItemIndex, workspace: Path) -> None:
    tools = _tool_map(index, workspace)
    assert "find_similar_items" in tools

    summary = tools["find_similar_items"].invoke({"product_id": "P001", "k": 2})

    expected = index.similar_payload("P001", k=2)
    output_path = workspace / "similar" / "P001.json"
    assert output_path.is_file()
    assert SimilarItems.model_validate(json.loads(output_path.read_text(encoding="utf-8"))) == expected
    assert summary["seed_product_id"] == "P001"
    assert summary["k"] == 2
    assert summary["category_filter"] is None
    assert summary["count"] == 2
    assert summary["output_path"] == "similar/P001.json"
    assert summary["vector_space_id"] == expected.vector_space_id
    assert summary["dim"] == expected.dim
    assert [item["product_id"] for item in summary["items"]] == [item.product_id for item in expected.items]
    assert summary["items"][0]["similarity"] == pytest.approx(expected.items[0].similarity)

    filtered = tools["find_similar_items"].invoke(
        {"product_id": "P001", "k": 5, "category_filter": "Hair Care"}
    )
    assert filtered["count"] == 1
    assert filtered["category_filter"] == "Hair Care"
    assert [item["product_id"] for item in filtered["items"]] == ["P002"]


def test_find_similar_items_tool_rejects_bad_inputs(index: ItemIndex, workspace: Path) -> None:
    tools = _tool_map(index, workspace)

    with pytest.raises(ValueError, match="Unknown product_id"):
        tools["find_similar_items"].invoke({"product_id": "P999"})
    with pytest.raises(ValueError, match="k"):
        tools["find_similar_items"].invoke({"product_id": "P001", "k": 0})
    assert not (workspace / "similar").exists()


def test_search_items_tool_writes_query_payload(index: ItemIndex, workspace: Path) -> None:
    tools = _tool_map(index, workspace)
    assert "search_items" in tools

    query = "dầu gội bồ kết"
    summary = tools["search_items"].invoke({"query": query, "k": 2})

    expected = index.search_payload(query, k=2)
    output_path = workspace / summary["output_path"]
    assert summary["output_path"].startswith("search/")
    assert summary["output_path"].endswith(".json")
    assert output_path.is_file()
    assert QueryMatches.model_validate(json.loads(output_path.read_text(encoding="utf-8"))) == expected
    assert summary["query"] == query
    assert summary["k"] == 2
    assert summary["category_filter"] is None
    assert summary["count"] == len(expected.items)
    assert summary["vector_space_id"] == expected.vector_space_id
    assert summary["dim"] == expected.dim
    assert [item["product_id"] for item in summary["items"]] == [
        item.product_id for item in expected.items
    ]
    assert summary["items"][0]["product_id"] == "P002"

    # Same query/k/filter maps to the same hashed audit path.
    again = tools["search_items"].invoke({"query": "  dầu gội bồ kết  ", "k": 2})
    assert again["output_path"] == summary["output_path"]

    filtered = tools["search_items"].invoke(
        {"query": "nước hoa", "k": 5, "category_filter": "  Fragrance  "}
    )
    assert filtered["category_filter"] == "Fragrance"
    assert filtered["count"] >= 1
    assert all(item["category"] == "Fragrance" for item in filtered["items"])


def test_search_items_tool_rejects_bad_inputs(index: ItemIndex, workspace: Path) -> None:
    tools = _tool_map(index, workspace)

    with pytest.raises(ValueError, match="query must not be empty"):
        tools["search_items"].invoke({"query": "   "})
    with pytest.raises(ValueError, match="k"):
        tools["search_items"].invoke({"query": "dầu gội", "k": 0})
    assert not (workspace / "search").exists()


def test_sandbox_blocks_traversal_and_symlink_escape(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP SECRET", encoding="utf-8")
    (workspace / "link.txt").symlink_to(outside)

    sandbox = Sandbox(workspace)
    with pytest.raises(ValueError, match="outside the sandbox"):
        sandbox.write_text("../escaped.txt", "nope")
    with pytest.raises(ValueError, match="outside the sandbox"):
        sandbox.read_text("link.txt")
    assert not (tmp_path / "escaped.txt").exists()

    with pytest.raises(ValueError):
        sandbox.write_text("vectors/../../escaped.txt", "nope")

    message = sandbox.write_text("vectors/P001.json", "{}")
    assert "vectors/P001.json" in message
    assert (workspace / "vectors" / "P001.json").read_text(encoding="utf-8") == "{}"
