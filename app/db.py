"""SQLite persistence for ticket classifications, drafts and feedback.

Uses only the standard library. The database path is configurable via the
``DATABASE_PATH`` environment variable so tests can use a temporary file.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DATABASE_PATH = os.getenv("DATABASE_PATH", "data/tickets.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('classify', 'draft')),
    text TEXT NOT NULL,
    category TEXT,
    intent TEXT,
    confidence REAL,
    draft TEXT,
    citations TEXT NOT NULL DEFAULT '[]',
    retrieved TEXT NOT NULL DEFAULT '[]',
    needs_human_review INTEGER NOT NULL DEFAULT 0,
    review_reasons TEXT NOT NULL DEFAULT '[]',
    helpful INTEGER,
    created_at TEXT NOT NULL
)
"""


class TicketStore:
    """Thin wrapper around a SQLite database of processed tickets."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.getenv("DATABASE_PATH", DEFAULT_DATABASE_PATH))
        if self.path.parent and str(self.path.parent) not in ("", "."):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _insert(self, kind: str, text: str, result: dict) -> int:
        cursor = self._conn.execute(
            """
            INSERT INTO tickets (kind, text, category, intent, confidence, draft,
                                 citations, retrieved, needs_human_review,
                                 review_reasons, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                kind,
                text,
                result.get("category"),
                result.get("intent"),
                result.get("confidence"),
                result.get("draft"),
                json.dumps(result.get("citations", []), ensure_ascii=False),
                json.dumps(result.get("retrieved", []), ensure_ascii=False),
                int(bool(result.get("needs_human_review"))),
                json.dumps(result.get("review_reasons", []), ensure_ascii=False),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    def record_classification(self, text: str, result: dict) -> int:
        return self._insert("classify", text, result)

    def record_draft(self, text: str, result: dict) -> int:
        return self._insert("draft", text, result)

    @staticmethod
    def _to_dict(row: sqlite3.Row) -> dict:
        data = dict(row)
        data["citations"] = json.loads(data["citations"])
        data["retrieved"] = json.loads(data["retrieved"])
        data["review_reasons"] = json.loads(data["review_reasons"])
        data["needs_human_review"] = bool(data["needs_human_review"])
        data["helpful"] = None if data["helpful"] is None else bool(data["helpful"])
        return data

    def list_recent(self, limit: int = 20) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM tickets ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._to_dict(row) for row in rows]

    def get(self, ticket_id: int) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
        return self._to_dict(row) if row else None

    def set_feedback(self, ticket_id: int, helpful: bool) -> dict | None:
        cursor = self._conn.execute(
            "UPDATE tickets SET helpful = ? WHERE id = ?",
            (int(helpful), ticket_id),
        )
        self._conn.commit()
        if cursor.rowcount == 0:
            return None
        return self.get(ticket_id)
