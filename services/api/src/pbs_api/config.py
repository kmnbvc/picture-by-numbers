"""Runtime settings (all overridable via environment)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DATA_DIR = REPO_ROOT / "var"


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path = DEFAULT_DATA_DIR
    # "auto" uses the M0 default backend (PaddleOCR, with fallbacks).
    # "none" skips OCR suggestions (useful for tests and fast demos).
    ocr_backend: str = "auto"
    worker_enabled: bool = True
    poll_interval: float = 0.5
    max_upload_bytes: int = 25 * 1024 * 1024
    # Optional single-password gate for the M1 production slice.
    auth_password: str = ""
    # Postgres connection URL (required for runtime).
    database_url: str = ""
    # Observability
    log_level: str = "INFO"
    log_format: str = "json"  # json|plain
    sentry_dsn: str = ""
    sentry_environment: str = ""
    sentry_release: str = ""

    @property
    def storage_root(self) -> Path:
        return self.data_dir / "storage"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            data_dir=Path(os.getenv("PBS_DATA_DIR", str(DEFAULT_DATA_DIR))).expanduser(),
            ocr_backend=os.getenv("PBS_OCR_BACKEND", "auto"),
            worker_enabled=_bool("PBS_WORKER", True),
            poll_interval=float(os.getenv("PBS_POLL_INTERVAL", "0.5")),
            max_upload_bytes=int(os.getenv("PBS_MAX_UPLOAD_BYTES", str(25 * 1024 * 1024))),
            auth_password=os.getenv("PBS_AUTH_PASSWORD", ""),
            database_url=os.getenv("PBS_DATABASE_URL", ""),
            log_level=os.getenv("PBS_LOG_LEVEL", "INFO"),
            log_format=os.getenv("PBS_LOG_FORMAT", "json"),
            sentry_dsn=os.getenv("PBS_SENTRY_DSN", os.getenv("SENTRY_DSN", "")),
            sentry_environment=os.getenv("PBS_SENTRY_ENVIRONMENT", os.getenv("SENTRY_ENVIRONMENT", "")),
            sentry_release=os.getenv("PBS_SENTRY_RELEASE", os.getenv("SENTRY_RELEASE", "")),
        )
