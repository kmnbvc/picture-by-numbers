"""Persistence layer (PostgreSQL).

Uses SQLAlchemy for engine/connection management and Alembic migrations as the
schema evolution path. The service layer keeps using small raw-SQL operations
for stability, so connections expose a DBAPI-like execute() interface and return
dict rows.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from .models import Base


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _normalize_database_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        return ""
    # Accept SQLAlchemy-style DSNs or plain postgres URLs.
    if url.startswith("postgresql+psycopg://"):
        return url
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
    def __init__(self, cursor: Any, lastrowid: Any = None):
        self._cursor = cursor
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
    def __init__(self, raw_conn: Any):
        self._conn = raw_conn
        self.pg = True

    def execute(self, sql: str, params: tuple | list = ()):
        is_insert = sql.lstrip().upper().startswith("INSERT")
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
            return _Result(cur, lastrowid=lastrowid)
        return _Result(cur, lastrowid=getattr(cur, "lastrowid", None))

    def executescript(self, sql: str) -> None:
        cur = self._conn.cursor()
        cur.execute(sql)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


class Database:
    def __init__(self, database_url: str = "", *, auto_migrate: bool = True) -> None:
        self.database_url = _normalize_database_url(
            database_url or os.getenv("PBS_DATABASE_URL", "")
        )
        if not self.database_url.startswith("postgresql"):
            raise ValueError(
                "PBS_DATABASE_URL must be set to a PostgreSQL URL"
            )
        self.pg = True
        self.engine = self._create_engine()
        if auto_migrate:
            self.migrate()

    def _create_engine(self) -> Engine:
        return create_engine(self.database_url, pool_pre_ping=True, future=True)

    def migrate(self) -> None:
        """Apply Alembic migrations up to head."""
        self.upgrade_head()

    def upgrade_head(self) -> None:
        """Run Alembic migrations up to head (used by deployment/startup)."""
        from alembic import command
        from alembic.config import Config

        cfg_path = Path(__file__).resolve().parents[2] / "alembic.ini"
        cfg = Config(str(cfg_path))
        # Prevent alembic.ini from overriding the app's structured logging.
        cfg.attributes["configure_logger"] = False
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
        cfg.attributes["configure_logger"] = False
        cfg.set_main_option("script_location", str(scripts_path))
        cfg.set_main_option("sqlalchemy.url", self.sqlalchemy_url)
        return cfg

    def migration_status(self) -> dict[str, Any]:
        """Return Alembic migration status; safe to call for health checks."""
        cfg = self._alembic_config()
        if cfg is None:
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
        return self.database_url

    @contextmanager
    def connect(self) -> Iterator[Any]:
        import psycopg
        from psycopg.rows import dict_row

        raw = psycopg.connect(
            self.database_url.replace("postgresql+psycopg://", "postgresql://", 1),
            row_factory=dict_row,
        )
        conn = _CompatConn(raw)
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
    """Atomically claim the oldest due job (Postgres SKIP LOCKED)."""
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
