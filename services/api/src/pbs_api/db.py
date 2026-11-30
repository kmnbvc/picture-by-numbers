"""SQLite persistence and the atomic job claim used by the M1 worker.

The production design uses Postgres with ``SELECT … FOR UPDATE SKIP LOCKED``.
For the spike, a single ``BEGIN IMMEDIATE`` transaction gives the same
claim-once guarantee with a single worker process/thread.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scans (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id    INTEGER NOT NULL REFERENCES projects(id),
    source_key    TEXT NOT NULL,
    source_name   TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'queued',
    quad_json     TEXT,
    rectified_key TEXT,
    label_key     TEXT,
    outline_key   TEXT,
    width         INTEGER,
    height        INTEGER,
    quality_json  TEXT,
    error         TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,
    ref_id      INTEGER NOT NULL,
    status      TEXT NOT NULL DEFAULT 'queued',
    attempts    INTEGER NOT NULL DEFAULT 0,
    run_at      TEXT NOT NULL,
    error       TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_claim_idx ON jobs(status, run_at, id);
CREATE TABLE IF NOT EXISTS tokens (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id      INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    token_no     INTEGER NOT NULL,
    bbox_json    TEXT NOT NULL,
    crop_key     TEXT NOT NULL,
    raster_id    INTEGER NOT NULL DEFAULT 0,
    suggestion   INTEGER,
    confidence   REAL NOT NULL DEFAULT 0,
    label_source TEXT NOT NULL DEFAULT '',
    label        INTEGER,
    UNIQUE(scan_id, token_no)
);
CREATE TABLE IF NOT EXISTS regions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id       INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    raster_id     INTEGER NOT NULL,
    number        INTEGER,
    polygon_json  TEXT NOT NULL,
    centroid_json TEXT NOT NULL,
    bbox_json     TEXT NOT NULL,
    area_px       REAL NOT NULL,
    needs_review  INTEGER NOT NULL DEFAULT 1,
    manual        INTEGER NOT NULL DEFAULT 0,
    UNIQUE(scan_id, raster_id)
);
CREATE TABLE IF NOT EXISTS palettes (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id      INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    name         TEXT NOT NULL,
    entries_json TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS templates (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id              INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    palette_id           INTEGER REFERENCES palettes(id),
    label_key            TEXT NOT NULL,
    outline_key          TEXT NOT NULL,
    export_key           TEXT,
    width                INTEGER NOT NULL,
    height               INTEGER NOT NULL,
    number_to_color_json TEXT NOT NULL,
    created_at           TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fills (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    template_id INTEGER NOT NULL REFERENCES templates(id) ON DELETE CASCADE,
    region_id   INTEGER NOT NULL,
    color_hex   TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE(template_id, region_id)
);
CREATE TABLE IF NOT EXISTS corrections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    region_id   INTEGER NOT NULL REFERENCES regions(id) ON DELETE CASCADE,
    old_number  INTEGER,
    new_number  INTEGER NOT NULL,
    created_at  TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def enqueue_job(conn: sqlite3.Connection, kind: str, ref_id: int, delay_seconds: float = 0) -> int:
    now = datetime.now(timezone.utc)
    run_at = (now + timedelta(seconds=delay_seconds)).isoformat(timespec="seconds").replace("+00:00", "Z")
    created = utc_now()
    cur = conn.execute(
        "INSERT INTO jobs(kind, ref_id, status, run_at, created_at, updated_at) "
        "VALUES (?, ?, 'queued', ?, ?, ?)",
        (kind, ref_id, run_at, created, created),
    )
    return int(cur.lastrowid)


def claim_job(conn: sqlite3.Connection) -> dict | None:
    """Atomically move the oldest due job to ``running`` and return it."""
    conn.execute("BEGIN IMMEDIATE")
    row = conn.execute(
        "SELECT id, kind, ref_id, attempts FROM jobs "
        "WHERE status = 'queued' AND run_at <= ? ORDER BY id LIMIT 1",
        (utc_now(),),
    ).fetchone()
    claimed = dict(row) if row is not None else None
    if claimed is not None:
        conn.execute(
            "UPDATE jobs SET status = 'running', attempts = attempts + 1, updated_at = ? WHERE id = ?",
            (utc_now(), claimed["id"]),
        )
        claimed["attempts"] += 1  # report the attempt number the caller now owns
    conn.execute("COMMIT")
    return claimed


def finish_job(conn: sqlite3.Connection, job_id: int, status: str, error: str | None = None) -> None:
    conn.execute(
        "UPDATE jobs SET status = ?, error = ?, updated_at = ? WHERE id = ?",
        (status, error, utc_now(), job_id),
    )


def requeue_job(conn: sqlite3.Connection, job_id: int, delay_seconds: float, error: str) -> None:
    run_at = (
        datetime.now(timezone.utc) + timedelta(seconds=delay_seconds)
    ).isoformat(timespec="seconds").replace("+00:00", "Z")
    conn.execute(
        "UPDATE jobs SET status = 'queued', run_at = ?, error = ?, updated_at = ? WHERE id = ?",
        (run_at, error[:2000], utc_now(), job_id),
    )
