"""Natural-language query task: goal text, code-based verification, and result reader."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from ..schemas import QueryMatches, VerifyFn
from ..tools.items import normalize_filter, search_output_path
from ..vector_space import ItemIndex
from .item_vector import TOLERANCE

QUERY_GOAL_TEMPLATE = """Tìm tối đa {k} sản phẩm phù hợp nhất với truy vấn ngôn ngữ tự nhiên của người dùng{category_note}.

<query>
{query}
</query>

Quy trình bắt buộc:
1. Dùng tool search_items với query giữ nguyên chính xác như trong <query> ở trên, k={k}{category_arg} để tìm kiếm và ghi file {output_path} trong workspace.
2. Không tự viết lại query, không tự bịa danh sách, thứ tự hay điểm similarity; không tự ghi file search.
3. Khi tool search_items báo thành công, dừng gọi tool và trả lời ngắn gọn:
   query, k, số item tìm được, vector_space_id, dim và đường dẫn file."""


def prepare_query_task(
    query: str,
    k: int,
    category_filter: str | None,
    index: ItemIndex,
    workspace: Path,
) -> tuple[str, VerifyFn]:
    """Validate inputs, clear any stale search file, and return (goal, verify)."""
    expected = index.search_payload(query, k=k, category_filter=category_filter)
    relative_path = search_output_path(expected.query, expected.k, expected.category_filter)
    target = workspace / relative_path
    if target.exists():
        target.unlink()

    category = expected.category_filter
    category_note = f', lọc theo danh mục "{category}"' if category else ""
    category_arg = f", category_filter={category!r}" if category else ""
    goal = QUERY_GOAL_TEMPLATE.format(
        k=expected.k,
        query=expected.query,
        category_note=category_note,
        category_arg=category_arg,
        output_path=relative_path,
    )

    def verify() -> tuple[bool, str]:
        return verify_query_matches(workspace, expected)

    return goal, verify


def _fail(relative_path: str, reason: str) -> tuple[bool, str]:
    return (
        False,
        f"File {relative_path} chưa đạt: {reason}. "
        "Hãy gọi lại tool search_items với đúng query, k, category_filter "
        "và không tự sửa file.",
    )


def verify_query_matches(workspace: Path, expected: QueryMatches) -> tuple[bool, str]:
    """Completion criteria: the search file must match a fresh deterministic ranking."""
    relative_path = search_output_path(expected.query, expected.k, expected.category_filter)
    path = workspace / relative_path
    if not path.is_file():
        return _fail(relative_path, "chưa có file search trong workspace")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _fail(relative_path, f"không đọc được hoặc không phải JSON hợp lệ: {exc}")

    try:
        actual = QueryMatches.model_validate(raw)
    except ValidationError as exc:
        return _fail(relative_path, f"sai schema QueryMatches: {exc.errors(include_url=False)}")

    problems: list[str] = []
    if actual.query != expected.query:
        problems.append("query phải giữ nguyên chính xác")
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
        f"{expected.vector_space_id}, đúng query và thứ tự {len(expected.items)} item "
        "khớp kết quả tính lại từ catalog.",
    )


def read_query_matches(
    workspace: Path,
    query: str,
    k: int = 5,
    category_filter: str | None = None,
) -> QueryMatches:
    """Read the verified search file back; used by ItemAgent to return query matches."""
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    normalized_query = query.strip()
    relative_path = search_output_path(normalized_query, k, category_filter)
    path = workspace / relative_path
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read search file {relative_path}: {exc}") from exc
    try:
        payload = QueryMatches.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Invalid search file {relative_path}: {exc}") from exc
    if (
        payload.query != normalized_query
        or payload.k != k
        or payload.category_filter != normalize_filter(category_filter)
    ):
        raise ValueError(f"Search file {relative_path} does not match the requested query")
    return payload
