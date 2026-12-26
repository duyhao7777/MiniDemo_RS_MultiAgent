"""Item vectorization task: goal text, code-based completion check, and result reader."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from ..schemas import ItemVector, VerifyFn
from ..tools.items import vector_output_path
from ..vector_space import ItemIndex

TOLERANCE = 1e-6

GOAL_TEMPLATE = """Tạo vector content-based (TF-IDF) cho sản phẩm {product_id} ("{title}") trong catalog.

Quy trình bắt buộc:
1. Dùng tool get_product để xem dữ liệu thật của sản phẩm {product_id}.
2. Dùng tool compute_item_vector để tính vector và ghi file {output_path} trong workspace.
3. Không tự bịa số liệu, không tự tính vector bằng tay và không tự ghi đè file vector.
4. Khi tool compute_item_vector báo thành công, dừng gọi tool và trả lời ngắn gọn:
   product_id, vector_space_id, số chiều (dim), số term khác 0 và đường dẫn file vector."""


def prepare_item_task(product_id: str, index: ItemIndex, workspace: Path) -> tuple[str, VerifyFn]:
    """Validate the product, clear any stale vector file, and return (goal, verify)."""
    product = index.get(product_id)
    expected = index.vector_for(product.product_id)
    relative_path = vector_output_path(product.product_id)
    target = workspace / relative_path
    if target.exists():
        target.unlink()

    goal = GOAL_TEMPLATE.format(
        product_id=product.product_id,
        title=product.title,
        output_path=relative_path,
    )

    def verify() -> tuple[bool, str]:
        return verify_item_vector(workspace, expected)

    return goal, verify


def _fail(relative_path: str, reason: str) -> tuple[bool, str]:
    return (
        False,
        f"File {relative_path} chưa đạt: {reason}. "
        "Hãy gọi lại tool compute_item_vector cho đúng product_id và không tự sửa file.",
    )


def verify_item_vector(workspace: Path, expected: ItemVector) -> tuple[bool, str]:
    """Completion criteria: the workspace file must match a fresh deterministic vector."""
    relative_path = vector_output_path(expected.product_id)
    path = workspace / relative_path
    if not path.is_file():
        return _fail(relative_path, "chưa có file vector trong workspace")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _fail(relative_path, f"không đọc được hoặc không phải JSON hợp lệ: {exc}")

    try:
        actual = ItemVector.model_validate(raw)
    except ValidationError as exc:
        return _fail(relative_path, f"sai schema ItemVector: {exc.errors(include_url=False)}")

    problems: list[str] = []
    if actual.product_id != expected.product_id:
        problems.append(f"product_id phải là {expected.product_id!r}")
    if actual.vector_space_id != expected.vector_space_id:
        problems.append(f"vector_space_id phải là {expected.vector_space_id!r}")
    if actual.dim != expected.dim:
        problems.append(f"dim phải là {expected.dim}")
    if actual.normalized is not True:
        problems.append("normalized phải là true")
    if set(actual.vector) != set(expected.vector):
        problems.append("tập term khác với vector tính từ catalog")
    else:
        max_diff = max(
            (abs(actual.vector[term] - expected.vector[term]) for term in expected.vector),
            default=0.0,
        )
        if max_diff > TOLERANCE:
            problems.append(f"trọng số lệch quá ngưỡng {TOLERANCE} (max diff {max_diff:.2e})")

    if problems:
        return _fail(relative_path, "; ".join(problems))
    return (
        True,
        f"File {relative_path} hợp lệ: đúng schema, đúng vector space "
        f"{expected.vector_space_id}, vector khớp kết quả tính lại từ catalog.",
    )


def read_item_vector(workspace: Path, product_id: str) -> ItemVector:
    """Read the verified vector file back; used by ItemAgent to return the vector."""
    relative_path = vector_output_path(product_id)
    path = workspace / relative_path
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read vector file {relative_path}: {exc}") from exc
    try:
        vector = ItemVector.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Invalid vector file {relative_path}: {exc}") from exc
    if vector.product_id != product_id:
        raise ValueError(f"Vector file {relative_path} is for product {vector.product_id!r}")
    return vector
