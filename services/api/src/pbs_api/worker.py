"""Single-worker scan job runner (extractable into its own process later)."""

from __future__ import annotations

import logging
import threading

from pbs_spike.ocr import DigitOCR, build_ocr
from pbs_spike.scan import run_scan

from . import db, service
from .config import Settings
from .db import Database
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
    ) -> None:
        self.db = database
        self.storage = storage
        self.ocr_backend = ocr_backend
        self.poll_interval = poll_interval
        self.max_attempts = max_attempts
        self._ocr: DigitOCR | None = None

    def _ocr_engine(self) -> DigitOCR:
        # Loaded lazily: initialising PaddleOCR is expensive and only needed
        # when there is an actual scan to process.
        if self._ocr is None:
            self._ocr = build_ocr(self.ocr_backend)
        return self._ocr

    def _connect(self):
        # Compatibility: Database.connect() yields raw sqlite connections for the
        # SQLite path, and a wrapped connection for Postgres.
        return self.db.connect()

    def process_one(self) -> bool:
        """Process one due job. Returns False when the queue is empty."""
        with self.db.connect() as conn:
            job = db.claim_job(conn)
        if job is None:
            return False

        scan_id = int(job["ref_id"])
        try:
            if job["kind"] != "scan":
                raise ValueError(f"unknown job kind: {job['kind']}")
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
                db.finish_job(conn, int(job["id"]), "done")
            logger.info("scan %s ready (%d regions)", scan_id, len(result["regions"]))
        except Exception as exc:  # keep the worker alive on bad uploads
            logger.exception("scan %s failed", scan_id)
            with self.db.connect() as conn:
                if int(job["attempts"]) < self.max_attempts:
                    delay = max(1, 2 ** (int(job["attempts"]) - 1))
                    db.requeue_job(conn, int(job["id"]), delay, str(exc))
                    conn.execute(
                        "UPDATE scans SET status = 'queued', error = ?, updated_at = ? WHERE id = ?",
                        (str(exc)[:2000], db.utc_now(), scan_id),
                    )
                else:
                    db.finish_job(conn, int(job["id"]), "failed", str(exc))
                    service.fail_scan(conn, scan_id, str(exc))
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings.from_env()
    try:
        database = Database(settings.db_path, settings.database_url, auto_migrate=True)
    except Exception as exc:
        raise SystemExit(f"pbs-worker: database migration/startup check failed: {exc}") from exc

    readiness = database.readiness_status()
    if not readiness.get("ok"):
        raise SystemExit(f"pbs-worker: database not ready: {readiness}")

    worker = ScanWorker(
        database,
        Storage(settings.storage_root),
        settings.ocr_backend,
        settings.poll_interval,
    )
    logger.info(
        "pbs-worker ready (data_dir=%s ocr=%s db=%s migrations=%s)",
        settings.data_dir,
        settings.ocr_backend,
        readiness.get("checks", {}).get("db", {}).get("ok"),
        readiness.get("checks", {}).get("migrations", {}).get("ok"),
    )
    try:
        worker.run_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":  # pragma: no cover
    main()
