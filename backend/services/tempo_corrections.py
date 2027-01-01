"""Persistent, library-scoped BPM corrections keyed by recording fingerprint."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from backend.sqlite_conn import ClosingConnection


class TempoCorrectionStore:
    def __init__(self, data_dir: str | Path):
        self._path = Path(data_dir) / "tempo_corrections.db"
        with self._conn() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS tempo_correction (
                    library TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    bpm REAL NOT NULL,
                    PRIMARY KEY (library, fingerprint)
                )
            """)

    def _conn(self) -> ClosingConnection:
        return ClosingConnection(sqlite3.connect(self._path))

    def snapshot(self, library: str) -> dict[str, float]:
        with self._conn() as db:
            return dict(db.execute(
                "SELECT fingerprint, bpm FROM tempo_correction WHERE library=?", (library,)
            ))

    def set(self, library: str, fingerprint: str, bpm: float | None) -> None:
        with self._conn() as db:
            if bpm is None:
                db.execute(
                    "DELETE FROM tempo_correction WHERE library=? AND fingerprint=?",
                    (library, fingerprint),
                )
            else:
                db.execute("""
                    INSERT INTO tempo_correction (library, fingerprint, bpm) VALUES (?, ?, ?)
                    ON CONFLICT(library, fingerprint) DO UPDATE SET bpm=excluded.bpm
                """, (library, fingerprint, bpm))
