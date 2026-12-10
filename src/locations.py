"""Phase 8: SQLite branch and ATM location storage and lookup."""

import argparse
import csv
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

from src.config import SQLITE_DB_PATH

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS locations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    location_type TEXT NOT NULL CHECK(location_type IN ('branch', 'atm')),
    district TEXT NOT NULL,
    area TEXT DEFAULT '',
    address TEXT NOT NULL,
    routing_number TEXT DEFAULT '',
    service_hours TEXT DEFAULT '',
    is_sample INTEGER DEFAULT 0
);
"""


def get_connection(db_path: Path = SQLITE_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA_SQL)
    return conn


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip())


def import_locations_csv(
    csv_path: Path,
    db_path: Path = SQLITE_DB_PATH,
    replace: bool = True,
) -> int:
    """Import and normalize branch/ATM records from CSV into SQLite."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Locations CSV not found: {csv_path}")

    with get_connection(db_path) as conn:
        if replace:
            conn.execute("DELETE FROM locations")

        inserted = 0
        with csv_path.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = normalize_text(row.get("name", ""))
                loc_type = normalize_text(row.get("location_type", "")).lower()
                district = normalize_text(row.get("district", ""))
                area = normalize_text(row.get("area", ""))
                address = normalize_text(row.get("address", ""))
                routing_number = normalize_text(row.get("routing_number", ""))
                service_hours = normalize_text(row.get("service_hours", ""))
                is_sample = int(row.get("is_sample", 0) or 0)

                if not name or loc_type not in {"branch", "atm"} or not district or not address:
                    continue

                conn.execute(
                    """
                    INSERT INTO locations (name, location_type, district, area, address, routing_number, service_hours, is_sample)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (name, loc_type, district, area, address, routing_number, service_hours, is_sample),
                )
                inserted += 1
        conn.commit()
    return inserted


def search_locations(
    query: str,
    location_type: Optional[str] = None,
    district: Optional[str] = None,
    limit: int = 10,
    db_path: Path = SQLITE_DB_PATH,
) -> List[Dict]:
    """Search branches and ATMs by name, district, area, or address."""
    if not db_path.exists():
        return []

    lowered = query.lower()
    inferred_type = location_type
    if not inferred_type:
        if "atm" in lowered and "branch" not in lowered:
            inferred_type = "atm"
        elif "branch" in lowered and "atm" not in lowered:
            inferred_type = "branch"

    cleaned_terms = [
        t for t in re.findall(r"[a-zA-Z0-9]+", lowered)
        if t not in {"branch", "branches", "atm", "atms", "location", "locations", "in", "at", "near", "the", "sonali", "bank", "find", "show", "me", "where", "is"}
    ]

    sql = "SELECT * FROM locations WHERE 1=1"
    params: List = []

    if inferred_type in {"branch", "atm"}:
        sql += " AND location_type = ?"
        params.append(inferred_type)

    if district:
        sql += " AND LOWER(district) LIKE ?"
        params.append(f"%{district.strip().lower()}%")

    for term in cleaned_terms:
        like_term = f"%{term}%"
        sql += " AND (LOWER(name) LIKE ? OR LOWER(district) LIKE ? OR LOWER(area) LIKE ? OR LOWER(address) LIKE ? OR LOWER(routing_number) LIKE ?)"
        params.extend([like_term, like_term, like_term, like_term, like_term])

    sql += " ORDER BY district ASC, name ASC LIMIT ?"
    params.append(limit)

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def locations_count(db_path: Path = SQLITE_DB_PATH) -> int:
    if not db_path.exists():
        return 0
    try:
        with get_connection(db_path) as conn:
            return conn.execute("SELECT COUNT(*) FROM locations").fetchone()[0]
    except Exception:
        return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manage Sonali Bank Branch & ATM SQLite database.")
    parser.add_argument("--import-csv", type=Path, default=None, help="CSV file to import into SQLite")
    parser.add_argument("--search", type=str, default=None, help="Test location search query")
    args = parser.parse_args()

    if args.import_csv:
        count = import_locations_csv(args.import_csv)
        print(f"Imported {count} location records into {SQLITE_DB_PATH}")

    if args.search:
        hits = search_locations(args.search)
        print(f"Found {len(hits)} matching record(s):")
        for h in hits:
            print(f"- [{h['location_type'].upper()}] {h['name']} | {h['district']} | {h['address']}")
