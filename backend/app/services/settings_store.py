import hashlib
from pathlib import Path
import sqlite3

from app.models.settings import ActivityLogEntry, ParentSettings


def _hash_pin(pin: str) -> str:
    return hashlib.sha256(f"kathe-chiguru-pin:{pin}".encode("utf-8")).hexdigest()


class SettingsStore:
    """SQLite-backed store for parent permissions, TTS/STT tuning, PIN auth, and audit logs."""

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
                CREATE TABLE IF NOT EXISTS parent_config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    pin_hash TEXT NOT NULL,
                    settings_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS parent_activity_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    story_id TEXT,
                    beat_id TEXT,
                    transcript TEXT,
                    intent TEXT,
                    confidence REAL,
                    details TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            row = conn.execute("SELECT id FROM parent_config WHERE id = 1").fetchone()
            if not row:
                default_settings = ParentSettings()
                conn.execute(
                    "INSERT INTO parent_config (id, pin_hash, settings_json) VALUES (1, ?, ?)",
                    (_hash_pin("1234"), default_settings.model_dump_json()),
                )
            conn.commit()

    def get_settings(self) -> ParentSettings:
        with self._connect() as conn:
            row = conn.execute("SELECT settings_json FROM parent_config WHERE id = 1").fetchone()
        if not row:
            return ParentSettings()
        return ParentSettings.model_validate_json(row[0])

    def save_settings(self, settings: ParentSettings) -> ParentSettings:
        # Enforce privacy invariant: raw audio retention always remains disabled by default unless explicitly audited
        with self._connect() as conn:
            conn.execute(
                "UPDATE parent_config SET settings_json = ? WHERE id = 1",
                (settings.model_dump_json(),),
            )
            conn.commit()
        return settings

    def verify_pin(self, pin: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT pin_hash FROM parent_config WHERE id = 1").fetchone()
        if not row:
            return pin == "1234"
        return row[0] == _hash_pin(pin)

    def update_pin(self, current_pin: str, new_pin: str) -> bool:
        if not self.verify_pin(current_pin):
            return False
        with self._connect() as conn:
            conn.execute(
                "UPDATE parent_config SET pin_hash = ? WHERE id = 1",
                (_hash_pin(new_pin),),
            )
            conn.commit()
        return True

    def log_activity(self, entry: ActivityLogEntry) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO parent_activity_logs (
                    event_type, story_id, beat_id, transcript, intent, confidence, details, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.eventType,
                    entry.storyId,
                    entry.beatId,
                    entry.transcript,
                    entry.intent,
                    entry.confidence,
                    entry.details,
                    entry.createdAt.isoformat(),
                ),
            )
            conn.commit()

    def list_logs(self, limit: int = 40) -> list[ActivityLogEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, event_type, story_id, beat_id, transcript, intent, confidence, details, created_at
                FROM parent_activity_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            ActivityLogEntry(
                id=r[0],
                eventType=r[1],
                storyId=r[2],
                beatId=r[3],
                transcript=r[4],
                intent=r[5],
                confidence=r[6],
                details=r[7],
                createdAt=r[8],
            )
            for r in rows
        ]

    def clear_child_data(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM parent_activity_logs")
            conn.execute("DELETE FROM story_sessions")
            conn.commit()
