"""Logging, Sentry and lightweight operational metrics.

This module intentionally uses only stdlib for metrics/log formatting so the API
and worker can run in minimal environments. Sentry is optional and enabled only
when a DSN is configured and the SDK is installed.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import uuid
from contextvars import ContextVar
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import Request, Response
    from fastapi import FastAPI

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


def _utc_iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts or time.time()))


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": _utc_iso(record.created),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        request_id = getattr(record, "request_id", None) or request_id_ctx.get("-")
        if request_id and request_id != "-":
            payload["request_id"] = request_id
        # Include common structured extras when present.
        for key in (
            "method",
            "path",
            "status",
            "duration_ms",
            "scan_id",
            "job_id",
            "kind",
            "attempts",
            "bytes",
            "reason",
            "ocr_backend",
        ):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_logging(level: str = "INFO", fmt: str = "json") -> None:
    """Configure root logging once (idempotent enough for app/worker startup)."""
    level_name = (level or "INFO").upper()
    resolved = getattr(logging, level_name, logging.INFO)
    root = logging.getLogger()
    handler = logging.StreamHandler(sys.stdout)
    if (fmt or "json").lower() == "plain":
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    else:
        handler.setFormatter(JsonFormatter())
    root.handlers[:] = [handler]
    root.setLevel(resolved)

    # Alembic's fileConfig() can disable existing loggers (e.g. pbs.api),
    # which would silently drop request logs. Re-enable all loggers.
    for name in list(logging.root.manager.loggerDict.keys()):
        lg = logging.getLogger(name)
        lg.disabled = False

    # Keep uvicorn loggers consistent.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers[:] = [handler]
        logger.setLevel(resolved)
        logger.propagate = False
    # Alembic is chatty during migration status checks; keep warnings+ by default.
    logging.getLogger("alembic.runtime.migration").setLevel(max(resolved, logging.WARNING))


def init_sentry(*, dsn: str, environment: str = "", release: str = "", service: str = "api") -> bool:
    dsn = (dsn or "").strip()
    if not dsn:
        return False
    try:
        import sentry_sdk
        from sentry_sdk.integrations.logging import LoggingIntegration
    except Exception:
        logging.getLogger("pbs.observability").warning(
            "sentry_dsn_configured_but_sdk_missing",
            extra={"reason": "sentry-sdk not installed"},
        )
        return False

    # Sample every trace in local/dev environments; start low in production.
    env_name = (environment or "").strip().lower()
    traces_sample_rate = 1.0 if env_name in {"local", "dev", "development", "test"} else 0.1

    sentry_sdk.init(
        dsn=dsn,
        environment=environment or None,
        release=release or None,
        # SDK 3.x equivalent of send_default_pii=False: keep user info, bodies,
        # query parameters, cookies and local variables out of events.
        data_collection={
            "user_info": False,
            "http_bodies": [],
            "graphql": {"document": False, "variables": False},
            "gen_ai": {"inputs": False, "outputs": False},
            "mcp": {"inputs": False, "outputs": False},
            "database_query_data": False,
            "queues": False,
            "stack_frame_variables": {"mode": "denylist"},
            "http_headers": {
                "request": {
                    "mode": "denylist",
                    "terms": ["forwarded", "-ip", "remote-", "via", "-user"],
                },
            },
            "cookies": {
                "mode": "denylist",
                "terms": ["forwarded", "-ip", "remote-", "via", "-user"],
            },
            "url_query_params": {
                "mode": "denylist",
                "terms": ["forwarded", "-ip", "remote-", "via", "-user"],
            },
        },
        traces_sample_rate=traces_sample_rate,
        integrations=[LoggingIntegration()],
        default_integrations=True,
    )
    sentry_sdk.set_tag("service", service)
    logging.getLogger("pbs.observability").info("sentry_enabled", extra={"service": service})
    return True


def capture_exception(exc: BaseException) -> None:
    try:
        import sentry_sdk
    except Exception:
        return
    try:
        sentry_sdk.capture_exception(exc)
    except Exception:
        return


class Metrics:
    """Tiny in-memory Prometheus-style metrics registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()

    @staticmethod
    def _key(name: str, labels: dict[str, str] | None) -> tuple[str, tuple[tuple[str, str], ...]]:
        items = tuple(sorted((str(k), str(v)) for k, v in (labels or {}).items()))
        return (name, items)

    def inc(self, name: str, value: float = 1.0, labels: dict[str, str] | None = None) -> None:
        key = self._key(name, labels)
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + value

    def set_gauge(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        key = self._key(name, labels)
        with self._lock:
            self._gauges[key] = float(value)

    def observe_duration(self, name: str, seconds: float, labels: dict[str, str] | None = None) -> None:
        # Minimal histogram approximation: _sum + _count (+ a few fixed buckets).
        buckets = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120)
        base = dict(labels or {})
        self.inc(name + "_count", 1, base)
        self.inc(name + "_sum", seconds, base)
        for le in buckets:
            if seconds <= le:
                b = dict(base)
                b["le"] = str(le)
                self.inc(name + "_bucket", 1, b)
        b = dict(base)
        b["le"] = "+Inf"
        self.inc(name + "_bucket", 1, b)

    def render_prometheus(self) -> str:
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
        lines: list[str] = []

        def emit(name: str, mtype: str, samples: dict[tuple[str, tuple[tuple[str, str], ...]], float]) -> None:
            seen = False
            for (metric_name, labels), value in sorted(samples.items()):
                if metric_name != name:
                    continue
                if not seen:
                    lines.append(f"# TYPE {name} {mtype}")
                    seen = True
                if labels:
                    label_str = ",".join(f'{k}="{_escape_label(v)}"' for k, v in labels)
                    lines.append(f"{name}{{{label_str}}} {format_value(value)}")
                else:
                    lines.append(f"{name} {format_value(value)}")

        # Counters/histogram fragments
        names = sorted({name for name, _ in counters.keys()} | {name for name, _ in gauges.keys()})
        for name in names:
            if name.endswith("_bucket") or name.endswith("_sum") or name.endswith("_count"):
                # declared as part of histogram base
                continue
            if (name in {n for n, _ in gauges.keys()}):
                emit(name, "gauge", gauges)
            else:
                emit(name, "counter", counters)

        # Histogram buckets/sum/count
        hist_bases = sorted({name[:-7] for name, _ in counters.keys() if name.endswith("_bucket")})
        for base in hist_bases:
            lines.append(f"# TYPE {base} histogram")
            for suffix in ("_bucket", "_sum", "_count"):
                metric = base + suffix
                for (metric_name, labels), value in sorted(counters.items()):
                    if metric_name != metric:
                        continue
                    if labels:
                        label_str = ",".join(f'{k}="{_escape_label(v)}"' for k, v in labels)
                        lines.append(f"{metric}{{{label_str}}} {format_value(value)}")
                    else:
                        lines.append(f"{metric} {format_value(value)}")
        return "\n".join(lines) + ("\n" if lines else "")


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def format_value(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return repr(value)


metrics = Metrics()


def install_metrics_middleware(app: Any) -> None:
    @app.middleware("http")
    async def _metrics_and_logging_middleware(request: Any, call_next):  # type: ignore[no-untyped-def]
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = req_id
            return response
        except Exception:
            status = 500
            logging.getLogger("pbs.api").exception(
                "request_failed",
                extra={"method": request.method, "path": request.url.path, "status": status},
            )
            raise
        finally:
            duration = time.perf_counter() - start
            path = _route_label(request)
            labels = {"method": request.method, "path": path, "status": str(status)}
            metrics.inc("pbs_http_requests_total", 1, labels)
            metrics.observe_duration("pbs_http_request_duration_seconds", duration, {"method": request.method, "path": path})
            logging.getLogger("pbs.api").info(
                "request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "duration_ms": round(duration * 1000, 2),
                },
            )
            request_id_ctx.reset(token)


def _route_label(request: Any) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str) and path:
        return path
    return request.url.path
