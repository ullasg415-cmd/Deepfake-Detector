from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from dotenv import load_dotenv
import os


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
DATABASE_PATH = Path(os.environ.get("DATABASE_PATH", "backend/audit_log.db"))
if not DATABASE_PATH.is_absolute():
    DATABASE_PATH = PROJECT_ROOT / DATABASE_PATH


def _connect() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DATABASE_PATH)


def init_db() -> None:
    with _connect() as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                image_hash TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                image_path TEXT,
                heatmap_path TEXT,
                forensic_heatmap_path TEXT
            )
            """
        )
        existing_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(audit_log)").fetchall()
        }
        migrations = {
            "image_path": "ALTER TABLE audit_log ADD COLUMN image_path TEXT",
            "heatmap_path": "ALTER TABLE audit_log ADD COLUMN heatmap_path TEXT",
            "forensic_heatmap_path": "ALTER TABLE audit_log ADD COLUMN forensic_heatmap_path TEXT",
        }
        for column, statement in migrations.items():
            if column not in existing_columns:
                connection.execute(statement)
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_log(timestamp DESC)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_audit_label ON audit_log(predicted_label)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_audit_hash ON audit_log(image_hash)"
        )
        connection.commit()


def log_prediction(
    image_hash: str,
    label: str,
    confidence: float,
    image_path: str | None = None,
    heatmap_path: str | None = None,
    forensic_heatmap_path: str | None = None,
) -> int:
    with _connect() as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        cursor = connection.execute(
            """
            INSERT INTO audit_log
                (timestamp, image_hash, predicted_label, confidence,
                 image_path, heatmap_path, forensic_heatmap_path)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                image_hash,
                label,
                confidence,
                image_path,
                heatmap_path,
                forensic_heatmap_path,
            ),
        )
        connection.commit()
        return int(cursor.lastrowid)


def get_history(limit: int = 20, offset: int = 0) -> list[dict]:
    limit = max(1, min(limit, 100))
    offset = max(0, offset)
    with _connect() as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, timestamp, image_hash, predicted_label, confidence,
                   image_path, heatmap_path, forensic_heatmap_path
            FROM audit_log
            ORDER BY timestamp DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
        return [dict(row) for row in rows]


def get_history_count() -> int:
    with _connect() as connection:
        return int(connection.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0])


def get_prediction(prediction_id: int) -> dict | None:
    with _connect() as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            """
            SELECT id, timestamp, image_hash, predicted_label, confidence,
                   image_path, heatmap_path, forensic_heatmap_path
            FROM audit_log
            WHERE id = ?
            """,
            (prediction_id,),
        ).fetchone()
        return dict(row) if row else None
