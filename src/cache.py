"""SQLite response cache for instant replies on repeated or similar questions."""

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

from src.config import CACHE_DB_PATH, CACHE_SIMILARITY_THRESHOLD

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "how", "can", "could", "tell", "me", "about", "please", "for", "of",
    "in", "on", "at", "to", "and", "or", "do", "does", "i", "my", "you",
}

CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS response_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    normalized_query TEXT NOT NULL,
    original_query TEXT NOT NULL,
    category_filter TEXT NOT NULL,
    kb_count INTEGER NOT NULL,
    answer TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    locations_json TEXT NOT NULL,
    intent TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


def _get_conn(db_path: Path = CACHE_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(CACHE_SCHEMA)
    return conn


def normalize_query(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _keywords(text: str) -> Set[str]:
    tokens = set(normalize_query(text).split())
    filtered = tokens - STOP_WORDS
    return filtered if filtered else tokens


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def get_cached_response(
    question: str,
    category_filter: Optional[str],
    kb_count: int,
    similarity_threshold: float = CACHE_SIMILARITY_THRESHOLD,
    db_path: Path = CACHE_DB_PATH,
) -> Optional[Dict]:
    """Return a cached response on exact or high-similarity match."""
    if not db_path.exists():
        return None

    cat = category_filter or "all"
    norm = normalize_query(question)
    if not norm:
        return None

    with _get_conn(db_path) as conn:
        # 1. Exact normalized match
        row = conn.execute(
            """
            SELECT * FROM response_cache
            WHERE normalized_query = ? AND category_filter = ? AND kb_count = ?
            ORDER BY id DESC LIMIT 1
            """,
            (norm, cat, kb_count),
        ).fetchone()

        if row:
            return _row_to_dict(row)

        # 2. Similarity match on key terms
        q_kw = _keywords(question)
        rows = conn.execute(
            """
            SELECT * FROM response_cache
            WHERE category_filter = ? AND kb_count = ?
            ORDER BY id DESC LIMIT 200
            """,
            (cat, kb_count),
        ).fetchall()

    best_row = None
    best_score = 0.0
    for r in rows:
        score = _jaccard(q_kw, _keywords(r["original_query"]))
        if score >= similarity_threshold and score > best_score:
            best_score = score
            best_row = r

    return _row_to_dict(best_row) if best_row else None


def _row_to_dict(row: sqlite3.Row) -> Dict:
    return {
        "answer": row["answer"],
        "intent": row["intent"],
        "sources": json.loads(row["sources_json"]),
        "locations": json.loads(row["locations_json"]),
        "status": "ok",
        "cached": True,
    }


def save_cached_response(
    question: str,
    category_filter: Optional[str],
    kb_count: int,
    result: Dict,
    db_path: Path = CACHE_DB_PATH,
) -> None:
    """Save a successful response to the SQLite cache."""
    if result.get("status") != "ok":
        return
    cat = category_filter or "all"
    norm = normalize_query(question)
    if not norm:
        return

    with _get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO response_cache (
                normalized_query, original_query, category_filter, kb_count,
                answer, sources_json, locations_json, intent, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                norm,
                question.strip(),
                cat,
                kb_count,
                result["answer"],
                json.dumps(result.get("sources", []), ensure_ascii=False),
                json.dumps(result.get("locations", []), ensure_ascii=False),
                result.get("intent", "rag"),
                time.time(),
            ),
        )
        conn.commit()


def cache_count(db_path: Path = CACHE_DB_PATH) -> int:
    if not db_path.exists():
        return 0
    try:
        with _get_conn(db_path) as conn:
            return conn.execute("SELECT COUNT(*) FROM response_cache").fetchone()[0]
    except Exception:
        return 0


def clear_cache(db_path: Path = CACHE_DB_PATH) -> None:
    if db_path.exists():
        with _get_conn(db_path) as conn:
            conn.execute("DELETE FROM response_cache")
            conn.commit()
