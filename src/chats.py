"""Persistent SQLite notebook (chat thread) and feedback storage for Gemini-style history."""

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from src.config import CHATS_DB_PATH


def _connect(db_path: Path = CHATS_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS notebooks (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            notebook_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            attachment_name TEXT,
            sources_json TEXT,
            locations_json TEXT,
            cached INTEGER NOT NULL DEFAULT 0,
            feedback INTEGER,
            created_at REAL NOT NULL,
            FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
        )
        """
    )
    conn.commit()
    return conn


def create_notebook(title: str = "New Chat", db_path: Path = CHATS_DB_PATH) -> str:
    notebook_id = uuid.uuid4().hex[:12]
    now = time.time()
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO notebooks (id, title, updated_at) VALUES (?, ?, ?)",
            (notebook_id, title, now),
        )
        conn.commit()
    return notebook_id


def list_notebooks(limit: int = 20, db_path: Path = CHATS_DB_PATH) -> List[Dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, title, updated_at FROM notebooks ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_notebook_messages(notebook_id: str, db_path: Path = CHATS_DB_PATH) -> List[Dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, role, content, attachment_name, sources_json, locations_json, cached, feedback
            FROM chat_messages
            WHERE notebook_id = ?
            ORDER BY id ASC
            """,
            (notebook_id,),
        ).fetchall()
    messages: List[Dict] = []
    for r in rows:
        messages.append(
            {
                "id": r["id"],
                "role": r["role"],
                "content": r["content"],
                "attachment_name": r["attachment_name"],
                "sources": json.loads(r["sources_json"]) if r["sources_json"] else [],
                "locations": json.loads(r["locations_json"]) if r["locations_json"] else [],
                "cached": bool(r["cached"]),
                "feedback": r["feedback"],
            }
        )
    return messages


def append_message(
    notebook_id: str,
    role: str,
    content: str,
    attachment_name: Optional[str] = None,
    sources: Optional[List[Dict]] = None,
    locations: Optional[List[Dict]] = None,
    cached: bool = False,
    db_path: Path = CHATS_DB_PATH,
) -> int:
    now = time.time()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO chat_messages (
                notebook_id, role, content, attachment_name, sources_json, locations_json, cached, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                notebook_id,
                role,
                content,
                attachment_name,
                json.dumps(sources or []),
                json.dumps(locations or []),
                1 if cached else 0,
                now,
            ),
        )
        msg_id = int(cur.lastrowid)

        # Auto-title notebook from its first user message
        row = conn.execute("SELECT title FROM notebooks WHERE id = ?", (notebook_id,)).fetchone()
        if row and row["title"] == "New Chat" and role == "user":
            clean_title = " ".join(content.strip().split())
            if len(clean_title) > 38:
                clean_title = clean_title[:35].rstrip() + "..."
            conn.execute(
                "UPDATE notebooks SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title or "New Chat", now, notebook_id),
            )
        else:
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, notebook_id))
        conn.commit()
    return msg_id


def set_message_feedback(message_id: int, rating: Optional[int], db_path: Path = CHATS_DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute("UPDATE chat_messages SET feedback = ? WHERE id = ?", (rating, message_id))
        conn.commit()


def feedback_summary(db_path: Path = CHATS_DB_PATH) -> Dict[str, int]:
    with _connect(db_path) as conn:
        up = conn.execute("SELECT COUNT(*) FROM chat_messages WHERE feedback = 1").fetchone()[0]
        down = conn.execute("SELECT COUNT(*) FROM chat_messages WHERE feedback = 0").fetchone()[0]
    return {"up": int(up), "down": int(down), "total": int(up + down)}


def clear_notebook_messages(notebook_id: str, db_path: Path = CHATS_DB_PATH) -> None:
    now = time.time()
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM chat_messages WHERE notebook_id = ?", (notebook_id,))
        conn.execute("UPDATE notebooks SET title = 'New Chat', updated_at = ? WHERE id = ?", (now, notebook_id))
        conn.commit()


def delete_notebook(notebook_id: str, db_path: Path = CHATS_DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM chat_messages WHERE notebook_id = ?", (notebook_id,))
        conn.execute("DELETE FROM notebooks WHERE id = ?", (notebook_id,))
        conn.commit()
