"""Script tạo và import lặp lại được SQLite database cục bộ từ 3 file CSV.

Chạy từ thư mục gốc của repo:
    python scripts/import_sqlite.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.database import DEFAULT_DATA_DIR, DEFAULT_DB_PATH, import_csv_to_db


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import catalog.csv, users.csv, user_interactions.csv into local SQLite DB."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Đường dẫn file SQLite output (mặc định: data/demo.db)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Thư mục chứa 3 file CSV nguồn (mặc định: data/)",
    )
    args = parser.parse_args()

    counts = import_csv_to_db(db_path=args.db, data_dir=args.data_dir)
    print(
        f"Imported SQLite DB at {args.db}: "
        f"{counts['products']} products, "
        f"{counts['users']} users, "
        f"{counts['user_interactions']} interactions (FK check passed)."
    )


if __name__ == "__main__":
    main()
