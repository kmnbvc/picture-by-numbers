"""Single-worker scan job runner (extractable into its own process later)."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from . import db, service
from .config import Settings
from .db import Database
from .observability import capture_exception, configure_logging, init_sentry, metrics
from .storage import Storage

logger = logging.getLogger("pbs.worker")


class ScanWorker:
    def __init__(
        self,
        database: Database,
        storage: Storage,
        ocr_backend: str = "auto",
        poll_interval: float = 0.5,
        max_attempts: int = 3,
        *,
        sentry_dsn: str = "",
        sentry_environment: str = "",
        sentry_release: str = "",
    ) -> None:
        self.db = database
        self.storage = storage
        self.ocr_backend = ocr_backend
        self.poll_interval = poll_interval
        self.max_attempts = max_attempts
        self._ocr: Any = None
        self.sentry_dsn = sentry_dsn
        self.sentry_environment = sentry_environment
        self.sentry_release = sentry_release

    def _ocr_engine(self) -> Any:
        # Imported lazily so the API process/image does not need worker CV/OCR
        # dependencies when PBS_WORKER=0.
        if self._ocr is None:
            from pbs_spike.ocr import build_ocr

            self._ocr = build_ocr(self.ocr_backend)
        return self._ocr


    def process_one(self) -> bool:
        """Process one due job. Returns False when the queue is empty."""
        with self.db.connect() as conn:
            job = db.claim_job(conn)
        if job is None:
            return False

        scan_id = int(job["ref_id"])
        job_id = int(job["id"])
        started = time.perf_counter()
        logger.info("job_started", extra={"job_id": job_id, "scan_id": scan_id, "kind": job.get("kind")})
        try:
            if job["kind"] != "scan":
                raise ValueError(f"unknown job kind: {job['kind']}")
            from pbs_spike.scan import run_scan

            with self.db.connect() as conn:
                scan = service.get_scan(conn, scan_id)
            result = run_scan(
                self.storage.path(scan["source_key"]),
                self.storage.path(self.storage.scan_dir_key(scan_id)),
                self._ocr_engine(),
                quad=scan.get("requested_quad"),
            )
            with self.db.connect() as conn:
                service.persist_scan_result(conn, scan_id, result, self.storage)
                db.finish_job(conn, job_id, "done")
            duration = time.perf_counter() - started
            metrics.inc("pbs_scan_jobs_total", 1, {"status": "done", "kind": str(job.get("kind"))})
            metrics.observe_duration("pbs_scan_job_duration_seconds", duration, {"status": "done"})
            logger.info(
                "scan_ready",
                extra={
                    "job_id": job_id,
                    "scan_id": scan_id,
                    "duration_ms": round(duration * 1000, 2),
                    "status": "done",
                },
            )
        except Exception as exc:  # keep the worker alive on bad uploads
            duration = time.perf_counter() - started
            logger.exception("scan_failed", extra={"job_id": job_id, "scan_id": scan_id, "duration_ms": round(duration * 1000, 2)})
            capture_exception(exc)
            with self.db.connect() as conn:
                if int(job["attempts"]) < self.max_attempts:
                    delay = max(1, 2 ** (int(job["attempts"]) - 1))
                    db.requeue_job(conn, job_id, delay, str(exc))
                    conn.execute(
                        "UPDATE scans SET status = 'queued', error = ?, updated_at = ? WHERE id = ?",
                        (str(exc)[:2000], db.utc_now(), scan_id),
                    )
                    metrics.inc("pbs_scan_jobs_total", 1, {"status": "retry", "kind": str(job.get("kind"))})
                    logger.warning(
                        "scan_requeued",
                        extra={"job_id": job_id, "scan_id": scan_id, "attempts": int(job["attempts"]), "reason": str(exc)[:500]},
                    )
                else:
                    db.finish_job(conn, job_id, "failed", str(exc))
                    service.fail_scan(conn, scan_id, str(exc))
                    metrics.inc("pbs_scan_jobs_total", 1, {"status": "failed", "kind": str(job.get("kind"))})
                    metrics.observe_duration("pbs_scan_job_duration_seconds", duration, {"status": "failed"})
                    logger.error(
                        "scan_failed_terminal",
                        extra={"job_id": job_id, "scan_id": scan_id, "attempts": int(job["attempts"])},
                    )
        return True

    def run_forever(self, stop_event: threading.Event | None = None) -> None:
        stop = stop_event or threading.Event()
        logger.info("worker started (ocr=%s)", self.ocr_backend)
        while not stop.is_set():
            try:
                worked = self.process_one()
            except Exception:  # pragma: no cover - defensive against DB outages
                logger.exception("worker loop error")
                worked = False
            if not worked:
                stop.wait(self.poll_interval)
        logger.info("worker stopped")


def main() -> None:
    settings = Settings.from_env()
    configure_logging(settings.log_level, settings.log_format)
    init_sentry(
        dsn=settings.sentry_dsn,
        environment=settings.sentry_environment,
        release=settings.sentry_release,
        service="worker",
    )
    try:
        database = Database(settings.database_url, auto_migrate=True)
    except Exception as exc:
        capture_exception(exc)
        raise SystemExit(f"pbs-worker: database migration/startup check failed: {exc}") from exc

    readiness = database.readiness_status()
    if not readiness.get("ok"):
        raise SystemExit(f"pbs-worker: database not ready: {readiness}")

    worker = ScanWorker(
        database,
        Storage(settings.storage_root),
        settings.ocr_backend,
        settings.poll_interval,
        sentry_dsn=settings.sentry_dsn,
        sentry_environment=settings.sentry_environment,
        sentry_release=settings.sentry_release,
    )
    logger.info(
        "worker_ready",
        extra={
            "path": str(settings.data_dir),
            "ocr_backend": settings.ocr_backend,
            "db_ok": readiness.get("checks", {}).get("db", {}).get("ok"),
            "migrations_ok": readiness.get("checks", {}).get("migrations", {}).get("ok"),
        },
    )
    try:
        worker.run_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":  # pragma: no cover
    main()
