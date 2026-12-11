"""Persistence layer.

M1 slice default: SQLite (atomic job claims via BEGIN IMMEDIATE).
M1 production port: Postgres is supported via DATABASE_URL/PBS_DATABASE_URL
using psycopg (SQL with ``%s`` params) and ``FOR UPDATE SKIP LOCKED``.
The service layer uses ``?`` placeholders; we translate for Postgres.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQLITE = """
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

SCHEMA_POSTGRES = """
CREATE TABLE IF NOT EXISTS projects (
    id          BIGSERIAL PRIMARY KEY,
    title       TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scans (
    id            BIGSERIAL PRIMARY KEY,
    project_id    BIGINT NOT NULL REFERENCES projects(id),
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
    id          BIGSERIAL PRIMARY KEY,
    kind        TEXT NOT NULL,
    ref_id      BIGINT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'queued',
    attempts    INTEGER NOT NULL DEFAULT 0,
    run_at      TEXT NOT NULL,
    error       TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_claim_idx ON jobs(status, run_at, id);
CREATE TABLE IF NOT EXISTS tokens (
    id           BIGSERIAL PRIMARY KEY,
    scan_id      BIGINT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    token_no     INTEGER NOT NULL,
    bbox_json    TEXT NOT NULL,
    crop_key     TEXT NOT NULL,
    raster_id    INTEGER NOT NULL DEFAULT 0,
    suggestion   INTEGER,
    confidence   DOUBLE PRECISION NOT NULL DEFAULT 0,
    label_source TEXT NOT NULL DEFAULT '',
    label        INTEGER,
    UNIQUE(scan_id, token_no)
);
CREATE TABLE IF NOT EXISTS regions (
    id            BIGSERIAL PRIMARY KEY,
    scan_id       BIGINT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    raster_id     INTEGER NOT NULL,
    number        INTEGER,
    polygon_json  TEXT NOT NULL,
    centroid_json TEXT NOT NULL,
    bbox_json     TEXT NOT NULL,
    area_px       DOUBLE PRECISION NOT NULL,
    needs_review  INTEGER NOT NULL DEFAULT 1,
    manual        INTEGER NOT NULL DEFAULT 0,
    UNIQUE(scan_id, raster_id)
);
CREATE TABLE IF NOT EXISTS palettes (
    id           BIGSERIAL PRIMARY KEY,
    scan_id      BIGINT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    name         TEXT NOT NULL,
    entries_json TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS templates (
    id                   BIGSERIAL PRIMARY KEY,
    scan_id              BIGINT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    palette_id           BIGINT REFERENCES palettes(id),
    label_key            TEXT NOT NULL,
    outline_key          TEXT NOT NULL,
    export_key           TEXT,
    width                INTEGER NOT NULL,
    height               INTEGER NOT NULL,
    number_to_color_json TEXT NOT NULL,
    created_at           TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fills (
    id          BIGSERIAL PRIMARY KEY,
    template_id BIGINT NOT NULL REFERENCES templates(id) ON DELETE CASCADE,
    region_id   BIGINT NOT NULL,
    color_hex   TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE(template_id, region_id)
);
CREATE TABLE IF NOT EXISTS corrections (
    id          BIGSERIAL PRIMARY KEY,
    region_id   BIGINT NOT NULL REFERENCES regions(id) ON DELETE CASCADE,
    old_number  INTEGER,
    new_number  INTEGER NOT NULL,
    created_at  TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _qmark_to_pg(sql: str) -> str:
    # Service code uses sqlite-style '?' placeholders.
    out: list[str] = []
    i = 0
    in_single = False
    for ch in sql:
        if ch == "'":
            in_single = not in_single
            out.append(ch)
        elif ch == "?" and not in_single:
            i += 1
            out.append(f"%s")
        else:
            out.append(ch)
    return "".join(out)


class _CompatCursor:
    def __init__(self, cursor: Any, pg: bool) -> None:
        self._cursor = cursor
        self._pg = pg

    @property
    def lastrowid(self) -> Any:
        # For postgres we set lastrowid manually when RETURNING is used.
        return getattr(self._cursor, "lastrowid", None)

    @property
    def rowcount(self) -> int:
        return self._cursor.rowcount

    def fetchone(self) -> Any:
        return self._cursor.fetchone()

    def fetchall(self) -> list[Any]:
        return self._cursor.fetchall()


class _CompatConn:
    def __init__(self, conn: Any, pg: bool) -> None:
        self._conn = conn
        self.pg = pg
        self._lastrowid: Any = None

    def execute(self, sql: str, params: tuple | list = ()):  # type: ignore[override]
        is_insert = sql.lstrip().upper().startswith("INSERT")
        if self.pg:
            sql2 = _qmark_to_pg(sql)
            if is_insert and "RETURNING" not in sql2.upper():
                sql2 = sql2.rstrip().rstrip(";") + " RETURNING id"
            cur = self._conn.cursor()
            cur.execute(sql2, params)
            if is_insert:
                row = cur.fetchone()
                if row is not None:
                    self._lastrowid = row["id"] if isinstance(row, dict) else row[0]
                    # Keep cursor positioned as if RETURNING wasn't consumed by callers.
                    # Callers in this codebase don't fetch INSERT results.
                    class _InsertCursor:
                        lastrowid = self._lastrowid
                        rowcount = cur.rowcount
                        def fetchone(self): return None
                        def fetchall(self): return []
                    return _InsertCursor()
            return cur
        cur = self._conn.execute(sql, params)
        return cur

    def executescript(self, sql: str) -> None:
        if self.pg:
            cur = self._conn.cursor()
            cur.execute(sql)
            return
        self._conn.executescript(sql)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


def _normalize_database_url(url: str) -> str:
    url = url.strip()
    # Accept SQLAlchemy-style DSNs, but psycopg.connect() expects a plain PostgreSQL URI/conninfo.
    for prefix in ("postgresql+psycopg://", "postgres+psycopg://", "postgresql+psycopg2://"):
        if url.startswith(prefix):
            return "postgresql://" + url[len(prefix):]
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://"):]
    return url


class Database:
    def __init__(self, path: str | Path, database_url: str = "") -> None:
        self.database_url = _normalize_database_url(database_url or os.getenv("PBS_DATABASE_URL", os.getenv("DATABASE_URL", "")))
        self.path = Path(path)
        self.pg = bool(self.database_url)
        if not self.pg:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.connect() as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(SCHEMA_SQLITE)
        else:
            self._init_postgres()

    def _init_postgres(self) -> None:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("psycopg is required for Postgres: pip install 'psycopg[binary]' ") from exc
        with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
            conn.execute(SCHEMA_POSTGRES)
            conn.commit()

    @contextmanager
    def connect(self) -> Iterator[Any]:
        if self.pg:
            import psycopg
            from psycopg.rows import dict_row

            conn = psycopg.connect(self.database_url, row_factory=dict_row)
            wrapped = _CompatConn(conn, pg=True)
            try:
                yield wrapped
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            return

        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        wrapped = _CompatConn(conn, pg=False)
        # Expose raw sqlite execute behavior directly for compatibility.
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def enqueue_job(conn: Any, kind: str, ref_id: int, delay_seconds: float = 0) -> int:
    now = datetime.now(timezone.utc)
    run_at = (now + timedelta(seconds=delay_seconds)).isoformat(timespec="seconds").replace("+00:00", "Z")
    created = utc_now()
    cur = conn.execute(
        "INSERT INTO jobs(kind, ref_id, status, run_at, created_at, updated_at) "
        "VALUES (?, ?, 'queued', ?, ?, ?)",
        (kind, ref_id, run_at, created, created),
    )
    return int(cur.lastrowid)


def claim_job(conn: Any) -> dict | None:
    """Atomically claim the oldest due job."""
    is_pg = isinstance(conn, _CompatConn) and conn.pg
    if is_pg:
        # Use the underlying psycopg connection; autocommit is off.
        raw = conn._conn
        with raw.cursor() as cur:
            cur.execute(
                "SELECT id, kind, ref_id, attempts FROM jobs "
                "WHERE status = 'queued' AND run_at <= %s ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED",
                (utc_now(),),
            )
            row = cur.fetchone()
            if row is None:
                return None
            claimed = dict(row)
            cur.execute(
                "UPDATE jobs SET status = 'running', attempts = attempts + 1, updated_at = %s WHERE id = %s",
                (utc_now(), claimed["id"]),
            )
        claimed["attempts"] += 1
        return claimed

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
        claimed["attempts"] += 1
    conn.execute("COMMIT")
    return claimed


def finish_job(conn: Any, job_id: int, status: str, error: str | None = None) -> None:
    conn.execute(
        "UPDATE jobs SET status = ?, error = ?, updated_at = ? WHERE id = ?",
        (status, error, utc_now(), job_id),
    )


def requeue_job(conn: Any, job_id: int, delay_seconds: float, error: str) -> None:
    run_at = (
        datetime.now(timezone.utc) + timedelta(seconds=delay_seconds)
    ).isoformat(timespec="seconds").replace("+00:00", "Z")
    conn.execute(
        "UPDATE jobs SET status = 'queued', run_at = ?, error = ?, updated_at = ? WHERE id = ?",
        (run_at, error[:2000], utc_now(), job_id),
    )
