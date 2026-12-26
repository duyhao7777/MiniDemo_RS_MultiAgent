"""Item-item similarity task: goal text, code-based verification, and result reader."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from ..schemas import SimilarItems, VerifyFn
from ..tools.items import similar_output_path
from ..vector_space import ItemIndex
from .item_vector import TOLERANCE

SIMILAR_GOAL_TEMPLATE = """Tìm tối đa {k} sản phẩm tương tự (item-item similarity theo nội dung) với sản phẩm {product_id} ("{title}"){category_note}.

Quy trình bắt buộc:
1. Dùng tool find_similar_items với product_id="{product_id}", k={k}{category_arg} để tính cosine và ghi file {output_path} trong workspace.
2. Không tự bịa danh sách, thứ tự hay điểm similarity; không tự ghi file similar.
3. Khi tool find_similar_items báo thành công, dừng gọi tool và trả lời ngắn gọn:
   seed_product_id, k, số item tìm được, vector_space_id, dim và đường dẫn file."""


def prepare_similar_task(
    product_id: str,
    k: int,
    category_filter: str | None,
    index: ItemIndex,
    workspace: Path,
) -> tuple[str, VerifyFn]:
    """Validate inputs, clear any stale similar-items file, and return (goal, verify)."""
    expected = index.similar_payload(product_id, k=k, category_filter=category_filter)
    seed = index.get(expected.seed_product_id)
    relative_path = similar_output_path(expected.seed_product_id)
    target = workspace / relative_path
    if target.exists():
        target.unlink()

    category = expected.category_filter
    category_note = f', lọc theo danh mục "{category}"' if category else ""
    category_arg = f", category_filter={category!r}" if category else ""
    goal = SIMILAR_GOAL_TEMPLATE.format(
        k=expected.k,
        product_id=seed.product_id,
        title=seed.title,
        category_note=category_note,
        category_arg=category_arg,
        output_path=relative_path,
    )

    def verify() -> tuple[bool, str]:
        return verify_similar_items(workspace, expected)

    return goal, verify


def _fail(relative_path: str, reason: str) -> tuple[bool, str]:
    return (
        False,
        f"File {relative_path} chưa đạt: {reason}. "
        "Hãy gọi lại tool find_similar_items với đúng product_id, k, category_filter "
        "và không tự sửa file.",
    )


def verify_similar_items(workspace: Path, expected: SimilarItems) -> tuple[bool, str]:
    """Completion criteria: the workspace file must match a fresh deterministic ranking."""
    relative_path = similar_output_path(expected.seed_product_id)
    path = workspace / relative_path
    if not path.is_file():
        return _fail(relative_path, "chưa có file similar trong workspace")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _fail(relative_path, f"không đọc được hoặc không phải JSON hợp lệ: {exc}")

    try:
        actual = SimilarItems.model_validate(raw)
    except ValidationError as exc:
        return _fail(relative_path, f"sai schema SimilarItems: {exc.errors(include_url=False)}")

    problems: list[str] = []
    if actual.seed_product_id != expected.seed_product_id:
        problems.append(f"seed_product_id phải là {expected.seed_product_id!r}")
    if actual.vector_space_id != expected.vector_space_id:
        problems.append(f"vector_space_id phải là {expected.vector_space_id!r}")
    if actual.dim != expected.dim:
        problems.append(f"dim phải là {expected.dim}")
    if actual.k != expected.k:
        problems.append(f"k phải là {expected.k}")
    if actual.category_filter != expected.category_filter:
        problems.append(f"category_filter phải là {expected.category_filter!r}")
    if len(actual.items) != len(expected.items):
        problems.append(f"phải có đúng {len(expected.items)} item, hiện có {len(actual.items)}")
    else:
        for index, (got, want) in enumerate(zip(actual.items, expected.items), start=1):
            if got.product_id != want.product_id:
                problems.append(f"item #{index} phải là {want.product_id}, nhận {got.product_id}")
                continue
            if (
                got.title != want.title
                or got.category != want.category
                or got.sub_category != want.sub_category
                or got.brand != want.brand
                or got.price_vnd != want.price_vnd
                or got.rating != want.rating
            ):
                problems.append(f"metadata item #{index} ({want.product_id}) không khớp catalog")
            if abs(got.similarity - want.similarity) > TOLERANCE:
                problems.append(
                    f"similarity item #{index} ({want.product_id}) lệch quá {TOLERANCE}: "
                    f"{got.similarity} vs {want.similarity}"
                )

    if problems:
        return _fail(relative_path, "; ".join(problems))
    return (
        True,
        f"File {relative_path} hợp lệ: đúng schema, đúng vector space "
        f"{expected.vector_space_id}, đúng thứ tự {len(expected.items)} item tương tự "
        "và điểm cosine khớp kết quả tính lại từ catalog.",
    )


def read_similar_items(workspace: Path, seed_product_id: str) -> SimilarItems:
    """Read the verified similar-items file back; used by ItemAgent to return the list."""
    relative_path = similar_output_path(seed_product_id)
    path = workspace / relative_path
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read similar file {relative_path}: {exc}") from exc
    try:
        payload = SimilarItems.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Invalid similar file {relative_path}: {exc}") from exc
    if payload.seed_product_id != seed_product_id:
        raise ValueError(
            f"Similar file {relative_path} is for seed {payload.seed_product_id!r}"
        )
    return payload
