"""Persistence layer.

Uses SQLAlchemy for engine/connection management and schema metadata, with
Alembic migrations as the schema evolution path. The service layer keeps using
small raw-SQL operations for stability, so connections expose a DBAPI-like
execute() interface and return dict rows.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from .models import Base

SCHEMA_SQLITE = ""  # kept for reference; schema is managed by SQLAlchemy models/migrations.


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _normalize_database_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return ""
    # Accept SQLAlchemy-style DSNs or plain postgres URLs.
    if url.startswith("postgresql+psycopg://"):
        return "postgresql+psycopg://" + url[len("postgresql+psycopg://"):]
    if url.startswith("postgres+psycopg://"):
        return "postgresql+psycopg://" + url[len("postgres+psycopg://"):]
    if url.startswith("postgresql+psycopg2://"):
        # Normalize to psycopg v3 driver used by this project.
        return "postgresql+psycopg://" + url[len("postgresql+psycopg2://"):]
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def _qmark_to_pg(sql: str) -> str:
    out: list[str] = []
    in_single = False
    for ch in sql:
        if ch == "'":
            in_single = not in_single
            out.append(ch)
        elif ch == "?" and not in_single:
            out.append("%s")
        else:
            out.append(ch)
    return "".join(out)


class _Row(dict):
    """Dict row that also supports attribute access for compatibility."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class _Result:
    def __init__(self, cursor: Any, pg: bool, lastrowid: Any = None):
        self._cursor = cursor
        self._pg = pg
        self.lastrowid = lastrowid
        self.rowcount = getattr(cursor, "rowcount", -1)

    def _coerce(self, row: Any) -> Any:
        if row is None:
            return None
        if isinstance(row, dict):
            return _Row(row)
        try:
            return _Row(dict(row))
        except Exception:
            cols = [d[0] for d in self._cursor.description]
            return _Row(dict(zip(cols, row)))

    def fetchone(self) -> Any:
        row = self._cursor.fetchone()
        return self._coerce(row) if row is not None else None

    def fetchall(self) -> list[Any]:
        return [self._coerce(row) for row in self._cursor.fetchall()]

    def __iter__(self):
        for row in self._cursor:
            yield self._coerce(row)


class _CompatConn:
    def __init__(self, raw_conn: Any, pg: bool):
        self._conn = raw_conn
        self.pg = pg

    def execute(self, sql: str, params: tuple | list = ()):
        is_insert = sql.lstrip().upper().startswith("INSERT")
        if self.pg:
            sql2 = _qmark_to_pg(sql)
            wants_returning = is_insert and "RETURNING" not in sql2.upper()
            if wants_returning:
                sql2 = sql2.rstrip().rstrip(";") + " RETURNING id"
            cur = self._conn.cursor()
            cur.execute(sql2, params)
            if wants_returning:
                row = cur.fetchone()
                lastrowid = None
                if row is not None:
                    lastrowid = row["id"] if isinstance(row, dict) else row[0]
                return _Result(cur, pg=True, lastrowid=lastrowid)
            return _Result(cur, pg=True, lastrowid=getattr(cur, "lastrowid", None))
        cur = self._conn.execute(sql, params)
        return _Result(cur, pg=False, lastrowid=getattr(cur, "lastrowid", None))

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


class Database:
    def __init__(self, path: str | Path, database_url: str = "", *, auto_migrate: bool = True) -> None:
        self.path = Path(path)
        self.database_url = _normalize_database_url(database_url or os.getenv("PBS_DATABASE_URL", os.getenv("DATABASE_URL", "")))
        self.pg = self.database_url.startswith("postgresql")
        self.engine = self._create_engine()
        if auto_migrate:
            self.migrate()

    def _create_engine(self) -> Engine:
        if self.pg:
            return create_engine(self.database_url, pool_pre_ping=True, future=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Use sqlite file URL.
        url = f"sqlite:///{self.path}"
        return create_engine(url, future=True)

    def migrate(self) -> None:
        """Apply schema migrations.

        Prefers Alembic migrations (source of truth). Falls back to
        ``Base.metadata.create_all`` only when Alembic config is unavailable
        (e.g. minimal package install without migration scripts).
        """
        cfg_path = Path(__file__).resolve().parents[2] / "alembic.ini"
        scripts_path = Path(__file__).resolve().parents[2] / "alembic"
        if cfg_path.is_file() and scripts_path.is_dir():
            self.upgrade_head()
            return

        if not self.pg:
            with self.engine.begin() as conn:
                conn.exec_driver_sql("PRAGMA journal_mode=WAL")
                conn.exec_driver_sql("PRAGMA foreign_keys=ON")
        Base.metadata.create_all(self.engine)

    def upgrade_head(self) -> None:
        """Run Alembic migrations up to head (used by deployment/startup)."""
        from alembic import command
        from alembic.config import Config

        cfg_path = Path(__file__).resolve().parents[2] / "alembic.ini"
        cfg = Config(str(cfg_path))
        cfg.set_main_option("script_location", str(Path(__file__).resolve().parents[2] / "alembic"))
        cfg.set_main_option("sqlalchemy.url", self.sqlalchemy_url)
        command.upgrade(cfg, "head")

    def _alembic_config(self):
        from alembic.config import Config

        cfg_path = Path(__file__).resolve().parents[2] / "alembic.ini"
        scripts_path = Path(__file__).resolve().parents[2] / "alembic"
        if not cfg_path.is_file() or not scripts_path.is_dir():
            return None
        cfg = Config(str(cfg_path))
        cfg.set_main_option("script_location", str(scripts_path))
        cfg.set_main_option("sqlalchemy.url", self.sqlalchemy_url)
        return cfg

    def migration_status(self) -> dict[str, Any]:
        """Return Alembic migration status; safe to call for health checks."""
        cfg = self._alembic_config()
        if cfg is None:
            # Fallback mode (no alembic assets packaged): schema is create_all-managed.
            self.ping()
            return {"ok": True, "mode": "create_all", "current": None, "heads": [], "pending": []}

        from alembic.runtime.migration import MigrationContext
        from alembic.script import ScriptDirectory

        script = ScriptDirectory.from_config(cfg)
        heads = list(script.get_heads())
        with self.engine.connect() as conn:
            context = MigrationContext.configure(conn)
            current = context.get_current_heads()
        pending = sorted(set(heads) - set(current))
        return {
            "ok": len(pending) == 0,
            "mode": "alembic",
            "current": current,
            "heads": heads,
            "pending": pending,
        }

    def ping(self) -> None:
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    def readiness_status(self) -> dict[str, Any]:
        status: dict[str, Any] = {"ok": True, "checks": {}}
        try:
            self.ping()
            status["checks"]["db"] = {"ok": True}
        except Exception as exc:
            status["ok"] = False
            status["checks"]["db"] = {"ok": False, "error": str(exc)}
            status["checks"]["migrations"] = {"ok": False, "error": "skipped: database unavailable"}
            return status

        try:
            migrations = self.migration_status()
            status["checks"]["migrations"] = migrations
            if not migrations.get("ok", False):
                status["ok"] = False
        except Exception as exc:
            status["ok"] = False
            status["checks"]["migrations"] = {"ok": False, "error": str(exc)}
        return status

    @property
    def sqlalchemy_url(self) -> str:
        if self.pg:
            return self.database_url
        return f"sqlite:///{self.path}"

    @contextmanager
    def connect(self) -> Iterator[Any]:
        if self.pg:
            import psycopg
            from psycopg.rows import dict_row

            raw = psycopg.connect(self.database_url.replace("postgresql+psycopg://", "postgresql://", 1), row_factory=dict_row)
            conn = _CompatConn(raw, pg=True)
            try:
                yield conn
                raw.commit()
            except Exception:
                raw.rollback()
                raise
            finally:
                raw.close()
            return

        raw = sqlite3.connect(self.path, timeout=30)
        raw.row_factory = sqlite3.Row
        raw.execute("PRAGMA foreign_keys=ON")
        conn = _CompatConn(raw, pg=False)
        try:
            yield conn
            raw.commit()
        except Exception:
            raw.rollback()
            raise
        finally:
            raw.close()


def enqueue_job(conn: Any, kind: str, ref_id: int, delay_seconds: float = 0) -> int:
    now = datetime.now(timezone.utc)
    run_at = (now + timedelta(seconds=delay_seconds)).isoformat(timespec="seconds").replace("+00:00", "Z")
    created = utc_now()
    cur = conn.execute(
        "INSERT INTO jobs(kind, ref_id, status, attempts, run_at, created_at, updated_at) "
        "VALUES (?, ?, 'queued', 0, ?, ?, ?)",
        (kind, ref_id, run_at, created, created),
    )
    return int(cur.lastrowid)


def claim_job(conn: Any) -> dict | None:
    """Atomically claim the oldest due job."""
    is_pg = bool(getattr(conn, "pg", False))
    if is_pg:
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
