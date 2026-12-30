"""Shared pytest fixtures: a tiny catalog in a temp directory and an isolated workspace."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from agents.item.vector_space import ItemIndex, build_index

FIXTURE_ROWS = [
    {
        "product_id": "P001",
        "title": "Sữa rửa mặt Lụa Việt Trà Xanh & Bưởi – 150ml",
        "category": "Skin Care",
        "sub_category": "Sữa rửa mặt",
        "brand": "Lụa Việt",
        "description": (
            "Sữa rửa mặt Lụa Việt Trà Xanh & Bưởi giúp làm sạch sâu lỗ chân lông và bã nhờn "
            "cho da dầu mụn. Công thức chứa chiết xuất trà xanh, niacinamide và rau má, "
            "kết cấu gel tạo bọt mịn, phù hợp cho da nhạy cảm."
        ),
        "tags": "skin-care|sua-rua-mat|tra-xanh|lam-sach-sau|da-dau-mun",
        "price_vnd": "159000",
        "rating": "4.5",
        "review_count": "210",
    },
    {
        "product_id": "P002",
        "title": "Dầu gội Mộc Hương Bồ Kết & Sả Chanh – 500ml",
        "category": "Hair Care",
        "sub_category": "Dầu gội",
        "brand": "Mộc Hương",
        "description": (
            "Dầu gội Mộc Hương Bồ Kết & Sả Chanh làm sạch da đầu, giảm gãy rụng và kích thích mọc tóc. "
            "Thành phần bồ kết, tinh dầu sả chanh và keratin thủy phân giúp tóc bồng xốp, mềm mượt."
        ),
        "tags": "hair-care|dau-goi|bo-ket|giam-gay-rung|da-dau-nhay-cam",
        "price_vnd": "185000",
        "rating": "4.4",
        "review_count": "320",
    },
    {
        "product_id": "P003",
        "title": "Son môi Nắng Mai Đỏ Hồng Lụa – 3.5g",
        "category": "Makeup",
        "sub_category": "Son môi",
        "brand": "Nắng Mai",
        "description": (
            "Son môi Nắng Mai Đỏ Hồng Lụa dưỡng ẩm môi mềm mịn, lên màu chuẩn và che mờ vân môi. "
            "Công thức chứa dầu jojoba, bơ hạt mỡ và vitamin E, phù hợp cho môi khô nứt nẻ."
        ),
        "tags": "makeup|son-moi|dau-jojoba|duong-am-moi|moi-kho",
        "price_vnd": "169000",
        "rating": "4.6",
        "review_count": "180",
    },
    {
        "product_id": "P004",
        "title": "Nước hoa nữ Ngọc Lan Hương Hoa Hồng & Vani – 50ml",
        "category": "Fragrance",
        "sub_category": "Nước hoa nữ",
        "brand": "Ngọc Lan",
        "description": (
            "Nước hoa nữ Ngọc Lan Hương Hoa Hồng & Vani lưu hương quyến rũ suốt 8 giờ. "
            "Hương đầu quýt tươi mát, hương giữa hoa hồng và hoa nhài, hương cuối gỗ đàn và xạ hương trắng."
        ),
        "tags": "fragrance|nuoc-hoa-nu|hoa-hong|luu-huong-lau|nu-tinh",
        "price_vnd": "850000",
        "rating": "4.7",
        "review_count": "95",
    },
]

FIELDNAMES = [
    "product_id",
    "title",
    "category",
    "sub_category",
    "brand",
    "description",
    "tags",
    "price_vnd",
    "rating",
    "review_count",
]


def write_catalog(path: Path, rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def catalog_path(tmp_path: Path) -> Path:
    return write_catalog(tmp_path / "items.csv", FIXTURE_ROWS)


@pytest.fixture
def artifact_path(tmp_path: Path) -> Path:
    return tmp_path / "artifacts" / "item_vector_space.json"


@pytest.fixture
def index(catalog_path: Path, artifact_path: Path) -> ItemIndex:
    return build_index(catalog_path, artifact_path)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws
