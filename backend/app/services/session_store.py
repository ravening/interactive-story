from pathlib import Path
import sqlite3
from typing import Protocol

from app.models.session import SessionState


class SessionStore(Protocol):
    def save(self, session: SessionState) -> None: ...
    def get(self, session_id: str) -> SessionState | None: ...
    def list_by_child(self, child_profile_id: str) -> list[SessionState]: ...


class SqliteSessionStore:
    """Local SQLite-backed session store for zero-dependency persistence."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS story_sessions (
                    session_id TEXT PRIMARY KEY,
                    child_profile_id TEXT NOT NULL,
                    story_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save(self, session: SessionState) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO story_sessions (session_id, child_profile_id, story_id, status, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    status = excluded.status,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    session.sessionId,
                    session.childProfileId,
                    session.storyId,
                    session.status.value,
                    session.model_dump_json(),
                    session.lastActiveAt.isoformat(),
                ),
            )
            conn.commit()

    def get(self, session_id: str) -> SessionState | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM story_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if not row:
            return None
        return SessionState.model_validate_json(row[0])

    def list_by_child(self, child_profile_id: str) -> list[SessionState]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM story_sessions WHERE child_profile_id = ? ORDER BY updated_at DESC",
                (child_profile_id,),
            ).fetchall()
        return [SessionState.model_validate_json(r[0]) for r in rows]
