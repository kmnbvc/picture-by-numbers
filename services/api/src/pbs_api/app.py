"""FastAPI app for Picture by Numbers."""

from __future__ import annotations

import hmac
import hashlib
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from psycopg import Error as PsycopgError
from sqlalchemy.exc import SQLAlchemyError
import shutil

from . import service
from .config import Settings
from .db import Database
from .observability import capture_exception, configure_logging, init_sentry, install_metrics_middleware, metrics
from .palettes import PRESETS
from .schemas import FillBatchRequest, LabelPatch, PaletteRequest, ProjectCreate, TemplateColorRequest
from .storage import ALLOWED_SUFFIXES, Storage
from .worker import ScanWorker

logger = logging.getLogger("pbs.api")

AUTH_COOKIE_NAME = "pbs_auth"


def _db(request: Request) -> Database:
    db = getattr(request.app.state, "db", None)
    if db is None:
        detail = getattr(request.app.state, "db_error", None) or "database is not configured"
        raise HTTPException(status_code=503, detail=f"Database unavailable: {detail}")
    return db


def _storage(request: Request) -> Storage:
    return request.app.state.storage


def _file(storage: Storage, key: str | None, media_type: str) -> FileResponse:
    if not key:
        raise HTTPException(status_code=404, detail="artifact not available")
    path = storage.path(key)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="artifact not found")
    return FileResponse(path, media_type=media_type)


def _scan_urls(scan_id: int) -> dict[str, str]:
    return {
        "detail": f"/v1/scans/{scan_id}",
        "rectified": f"/v1/scans/{scan_id}/rectified.png",
        "label": f"/v1/scans/{scan_id}/label.png",
        "outline": f"/v1/scans/{scan_id}/outline.png",
    }


def _decorate_cluster(scan_id: int, cluster: dict) -> dict:
    cluster["medoid_url"] = f"/v1/scans/{scan_id}/clusters/{cluster['id']}/crop.png"
    for token in cluster["tokens"]:
        token["crop_url"] = f"/v1/scans/{scan_id}/tokens/{token['id']}/crop.png"
    return cluster


def _decorate_template(template: dict) -> dict:
    tid = template["id"]
    template["urls"] = {
        "label": f"/v1/templates/{tid}/label.png",
        "outline": f"/v1/templates/{tid}/outline.png",
        "export": f"/v1/templates/{tid}/export.png",
    }
    return template


def create_app(settings: Settings | None = None, start_worker: bool | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level, settings.log_format)
    init_sentry(
        dsn=settings.sentry_dsn,
        environment=settings.sentry_environment,
        release=settings.sentry_release,
        service="api",
    )
    db_error: str | None = None
    try:
        database = Database(settings.database_url, auto_migrate=True)
    except Exception as exc:
        database = None
        db_error = str(exc)
        logger.exception("database_init_failed")
        capture_exception(exc)
    storage = Storage(settings.storage_root)
    worker = (
        ScanWorker(
            database,
            storage,
            settings.ocr_backend,
            settings.poll_interval,
            sentry_dsn=settings.sentry_dsn,
            sentry_environment=settings.sentry_environment,
            sentry_release=settings.sentry_release,
        )
        if database is not None
        else None
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Re-apply after uvicorn's default logging config (uvicorn CLI can override on startup).
        configure_logging(settings.log_level, settings.log_format)
        logger.info("api_starting", extra={"ocr_backend": settings.ocr_backend, "worker_enabled": bool(worker and (settings.worker_enabled if start_worker is None else start_worker))})
        stop: threading.Event | None = None
        thread: threading.Thread | None = None
        should_start = settings.worker_enabled if start_worker is None else start_worker
        if should_start and worker is not None:
            stop = threading.Event()
            thread = threading.Thread(
                target=worker.run_forever, args=(stop,), daemon=True, name="pbs-worker"
            )
            thread.start()
        try:
            yield
        finally:
            if stop is not None and thread is not None:
                stop.set()
                thread.join(timeout=3)

    app = FastAPI(
        title="Picture by Numbers API",
        version="0.1.0",
        description="Upload a canvas photo, review number clusters, finalize a template with randomly assigned colors.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.db = database
    app.state.db_error = db_error
    app.state.storage = storage
    app.state.worker = worker
    install_metrics_middleware(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _auth_token(password: str) -> str:
        # Don't store the raw password in the cookie value.
        return hashlib.sha256(f"pbs-auth:{password}".encode("utf-8")).hexdigest()

    def _is_authenticated(request: Request) -> bool:
        password = request.app.state.settings.auth_password
        if not password:
            return True
        token = request.cookies.get(AUTH_COOKIE_NAME, "")
        return hmac.compare_digest(token, _auth_token(password))

    def require_auth(request: Request) -> None:
        if not _is_authenticated(request):
            raise HTTPException(status_code=401, detail="authentication required")

    auth = [Depends(require_auth)]

    @app.exception_handler(service.NotFoundError)
    async def not_found(_: Request, exc: service.NotFoundError):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(service.StateError)
    async def bad_state(_: Request, exc: service.StateError):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    async def db_unavailable(request: Request, exc: Exception):
        # DB connection/query failures surface as a clear 503 instead of a 500 traceback.
        metrics.inc("pbs_api_db_errors_total", 1, {"path": request.url.path})
        logger.warning("db_unavailable", extra={"path": request.url.path, "reason": str(exc)})
        capture_exception(exc)
        return JSONResponse(status_code=503, content={"detail": f"Database unavailable: {exc}"})

    for _exc in (PsycopgError, SQLAlchemyError, OSError):
        app.add_exception_handler(_exc, db_unavailable)

    @app.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception):
        metrics.inc("pbs_api_unhandled_exceptions_total", 1, {"path": request.url.path})
        logger.exception("unhandled_exception", extra={"path": request.url.path})
        capture_exception(exc)
        return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})

    @app.get("/v1/auth/status")
    def auth_status(request: Request) -> dict:
        enabled = bool(request.app.state.settings.auth_password)
        return {"auth_enabled": enabled, "authenticated": _is_authenticated(request)}

    @app.post("/v1/auth/login")
    def login(request: Request, body: dict):
        password = request.app.state.settings.auth_password
        if not password:
            return {"ok": True, "auth": "disabled", "auth_enabled": False, "authenticated": True}
        supplied = body.get("password") if isinstance(body, dict) else None
        if not isinstance(supplied, str) or not hmac.compare_digest(supplied, password):
            raise HTTPException(status_code=401, detail="invalid password")
        response = JSONResponse({"ok": True, "auth_enabled": True, "authenticated": True})
        response.set_cookie(
            AUTH_COOKIE_NAME,
            _auth_token(password),
            httponly=True,
            samesite="lax",
            secure=bool(request.app.state.settings.auth_cookie_secure),
            path="/",
        )
        return response

    @app.post("/v1/auth/logout")
    def logout(request: Request) -> JSONResponse:
        response = JSONResponse({"ok": True})
        response.delete_cookie(
            AUTH_COOKIE_NAME,
            path="/",
            secure=bool(request.app.state.settings.auth_cookie_secure),
            samesite="lax",
        )
        return response

    # --- health ------------------------------------------------------------

    @app.get("/")
    def root() -> dict:
        return {"ok": True, "service": "picture-by-numbers-api"}

    @app.get("/healthz")
    def healthz() -> dict:
        # Liveness: process is up.
        return {"ok": True}

    @app.get("/readyz")
    def readyz(request: Request):
        # Readiness: DB reachable and migrations are at head.
        status = _db(request).readiness_status()
        code = 200 if status.get("ok") else 503
        return JSONResponse(status_code=code, content=status)

    @app.get("/v1/health")
    def health(request: Request):
        # Detailed health for operators; does not require auth.
        ready = _db(request).readiness_status()
        db_status = ready.get("checks", {}).get("db", {})
        migrations = ready.get("checks", {}).get("migrations", {})
        return {
            "ok": bool(db_status.get("ok")),
            "ready": bool(ready.get("ok")),
            "db": db_status,
            "migrations": migrations,
        }

    @app.get("/metrics")
    def metrics_endpoint(request: Request) -> Response:
        # Prometheus-style text metrics (no auth; expose internally or behind proxy).
        # Include DB-derived gauges when available (works across API/worker processes).
        db = getattr(request.app.state, "db", None)
        if db is not None:
            try:
                with db.connect() as conn:
                    for row in conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status"):
                        metrics.set_gauge("pbs_jobs", float(row["n"]), {"status": str(row["status"])})
                    for row in conn.execute("SELECT status, COUNT(*) AS n FROM scans GROUP BY status"):
                        metrics.set_gauge("pbs_scans", float(row["n"]), {"status": str(row["status"])})
                    total = conn.execute("SELECT COUNT(*) AS n FROM templates").fetchone()["n"]
                    metrics.set_gauge("pbs_templates_total", float(total))
                    regions = conn.execute("SELECT COUNT(*) AS n FROM regions WHERE needs_review = 1").fetchone()["n"]
                    metrics.set_gauge("pbs_regions_needs_review_total", float(regions))
            except Exception:
                # Metrics should still be served even if DB is temporarily unavailable.
                logger.debug("metrics_db_gauges_unavailable", exc_info=True)

        # Basic storage visibility (helps confirm volume/limits operationally).
        try:
            usage = shutil.disk_usage(str(request.app.state.settings.data_dir))
            metrics.set_gauge("pbs_storage_disk_total_bytes", float(usage.total))
            metrics.set_gauge("pbs_storage_disk_used_bytes", float(usage.used))
            metrics.set_gauge("pbs_storage_disk_free_bytes", float(usage.free))
        except Exception:
            logger.debug("metrics_disk_usage_unavailable", exc_info=True)
        metrics.set_gauge("pbs_upload_max_bytes", float(request.app.state.settings.max_upload_bytes))
        return Response(metrics.render_prometheus(), media_type="text/plain; version=0.0.4; charset=utf-8")

    # --- projects and uploads ---------------------------------------------

    @app.get("/v1/palettes", dependencies=auth)
    def palettes() -> list[dict]:
        return PRESETS

    @app.post("/v1/projects", status_code=201, dependencies=auth)
    def create_project(body: ProjectCreate, request: Request) -> dict:
        with _db(request).connect() as conn:
            return service.create_project(conn, body.title)

    @app.get("/v1/projects", dependencies=auth)
    def projects(request: Request) -> list[dict]:
        with _db(request).connect() as conn:
            return service.list_projects(conn)

    @app.get("/v1/projects/{project_id}", dependencies=auth)
    def project(project_id: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            scans = service.list_scans(conn, project_id)
            # lightweight resume info: attach template id and region/review counts
            for scan in scans:
                row = conn.execute(
                    "SELECT id FROM templates WHERE scan_id = ? ORDER BY id DESC LIMIT 1",
                    (scan["id"],),
                ).fetchone()
                scan["template_id"] = int(row["id"]) if row else None
                scan["regions_total"] = conn.execute(
                    "SELECT COUNT(*) AS n FROM regions WHERE scan_id = ?", (scan["id"],)
                ).fetchone()["n"]
                scan["regions_needs_review"] = service.count_needs_review(conn, scan["id"])
            return service.get_project(conn, project_id) | {"scans": scans}

    @app.post("/v1/projects/{project_id}/scans", status_code=202, dependencies=auth)
    async def upload_scan(
        project_id: int,
        request: Request,
        file: UploadFile = File(...),
        quad_form: str | None = Form(None, alias="quad"),
    ) -> dict:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(status_code=415, detail=f"unsupported file type: {suffix}")
        limit = request.app.state.settings.max_upload_bytes
        data = await file.read(limit + 1)
        if len(data) > limit:
            metrics.inc(
                "pbs_upload_rejected_total",
                1,
                {"reason": "too_large", "suffix": suffix or "unknown"},
            )
            logger.warning(
                "upload_rejected",
                extra={"reason": "too_large", "bytes": len(data), "limit": limit, "path": str(request.url.path)},
            )
            raise HTTPException(status_code=413, detail="upload exceeds size limit")
        if not data:
            metrics.inc("pbs_upload_rejected_total", 1, {"reason": "empty", "suffix": suffix or "unknown"})
            raise HTTPException(status_code=422, detail="empty upload")

        quad = None
        quad_raw = (request.query_params.get("quad") or quad_form or "").strip()
        if quad_raw:
            try:
                quad = json.loads(quad_raw)
            except Exception as exc:
                raise HTTPException(status_code=422, detail="quad must be valid JSON") from exc

        try:
            with _db(request).connect() as conn:
                scan = service.create_scan(conn, project_id, file.filename or "source.jpg", quad=quad)
                _storage(request).write(scan["source_key"], data)
        except service.StateError as exc:
            metrics.inc("pbs_upload_rejected_total", 1, {"reason": "invalid_input", "suffix": suffix or "unknown"})
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        metrics.inc("pbs_uploads_total", 1, {"suffix": suffix or "unknown"})
        metrics.inc("pbs_upload_bytes_total", len(data), {"suffix": suffix or "unknown"})
        logger.info(
            "scan_uploaded",
            extra={"scan_id": scan.get("id"), "bytes": len(data), "path": str(request.url.path)},
        )
        return scan

    @app.get("/v1/scans/{scan_id}", dependencies=auth)
    def scan_status(scan_id: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            scan = service.get_scan(conn, scan_id)
            job = conn.execute(
                "SELECT status, attempts, error FROM jobs WHERE ref_id = ? ORDER BY id DESC LIMIT 1",
                (scan_id,),
            ).fetchone()
            result = scan | {
                "urls": _scan_urls(scan_id),
                "job": dict(job) if job else None,
                "regions_total": conn.execute(
                    "SELECT COUNT(*) AS n FROM regions WHERE scan_id = ?", (scan_id,)
                ).fetchone()["n"],
                "regions_needs_review": service.count_needs_review(conn, scan_id),
            }
        return result

    @app.delete("/v1/scans/{scan_id}", status_code=204, dependencies=auth)
    def delete_scan(scan_id: int, request: Request) -> Response:
        with _db(request).connect() as conn:
            deleted = service.delete_scan(conn, scan_id)
        storage = _storage(request)
        storage.remove_tree(storage.scan_dir_key(scan_id))
        for template_id in deleted["template_ids"]:
            storage.remove_tree(storage.template_dir_key(template_id))
        return Response(status_code=204)

    @app.get("/v1/scans/{scan_id}/rectified.png", dependencies=auth)
    def rectified(scan_id: int, request: Request) -> FileResponse:
        with _db(request).connect() as conn:
            scan = service.get_scan(conn, scan_id)
        return _file(_storage(request), scan["rectified_key"], "image/png")

    @app.get("/v1/scans/{scan_id}/label.png", dependencies=auth)
    def scan_label(scan_id: int, request: Request) -> FileResponse:
        with _db(request).connect() as conn:
            scan = service.get_scan(conn, scan_id)
        return _file(_storage(request), scan["label_key"], "image/png")

    @app.get("/v1/scans/{scan_id}/outline.png", dependencies=auth)
    def scan_outline(scan_id: int, request: Request) -> FileResponse:
        with _db(request).connect() as conn:
            scan = service.get_scan(conn, scan_id)
        return _file(_storage(request), scan["outline_key"], "image/png")

    # --- cluster / token review -------------------------------------------

    @app.get("/v1/scans/{scan_id}/clusters", dependencies=auth)
    def clusters(scan_id: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            service.get_scan(conn, scan_id)
            items = [_decorate_cluster(scan_id, c) for c in service.list_clusters(conn, scan_id)]
        return {"clusters": items}

    @app.get("/v1/scans/{scan_id}/clusters/{cluster_id}/crop.png", dependencies=auth)
    def cluster_crop(scan_id: int, cluster_id: int, request: Request) -> FileResponse:
        with _db(request).connect() as conn:
            cluster = service._get_cluster(conn, scan_id, cluster_id)
        return _file(_storage(request), cluster["medoid_key"], "image/png")

    @app.patch("/v1/scans/{scan_id}/clusters/{cluster_id}", dependencies=auth)
    def relabel_cluster(
        scan_id: int, cluster_id: int, body: LabelPatch, request: Request
    ) -> dict:
        with _db(request).connect() as conn:
            cluster = service.set_cluster_label(conn, scan_id, cluster_id, body.label)
        return _decorate_cluster(scan_id, cluster)

    @app.get("/v1/scans/{scan_id}/tokens", dependencies=auth)
    def tokens(scan_id: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            service.get_scan(conn, scan_id)
            items = service.list_tokens(conn, scan_id)
        for token in items:
            token["crop_url"] = f"/v1/scans/{scan_id}/tokens/{token['id']}/crop.png"
        return {"tokens": items}

    @app.get("/v1/scans/{scan_id}/tokens/{token_id}/crop.png", dependencies=auth)
    def token_crop(scan_id: int, token_id: int, request: Request) -> FileResponse:
        with _db(request).connect() as conn:
            token = next(
                (t for t in service.list_tokens(conn, scan_id) if t["id"] == token_id), None
            )
        if token is None:
            raise HTTPException(status_code=404, detail="token not found")
        return _file(_storage(request), token["crop_key"], "image/png")

    @app.patch("/v1/scans/{scan_id}/tokens/{token_id}", dependencies=auth)
    def relabel_token(
        scan_id: int, token_id: int, body: LabelPatch, request: Request
    ) -> dict:
        with _db(request).connect() as conn:
            return service.set_token_label(conn, scan_id, token_id, body.label)

    # --- regions, palette, template ---------------------------------------

    @app.get("/v1/scans/{scan_id}/regions", dependencies=auth)
    def regions(scan_id: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            service.get_scan(conn, scan_id)
            return {
                "regions": service.list_regions(conn, scan_id),
                "numbers": service.list_numbers(conn, scan_id),
                "needs_review": service.count_needs_review(conn, scan_id),
            }

    @app.get("/v1/scans/{scan_id}/region-at", dependencies=auth)
    def region_at(scan_id: int, x: int, y: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            scan = service.get_scan(conn, scan_id)
            if not scan.get("label_key"):
                raise HTTPException(status_code=404, detail="label raster not available")
            if x < 0 or y < 0 or x >= int(scan["width"]) or y >= int(scan["height"]):
                return {"raster_id": None, "region": None}
            # Contract: id = R | G << 8 | B << 16 (saved as RGB PNG).
            from PIL import Image
            import numpy as np
            label = np.asarray(Image.open(_storage(request).path(scan["label_key"])).convert("RGB"))
            pixel = label[y, x]
            raster_id = int(pixel[0]) | (int(pixel[1]) << 8) | (int(pixel[2]) << 16)
            if raster_id == 0:
                return {"raster_id": None, "region": None}
            row = conn.execute(
                "SELECT * FROM regions WHERE scan_id = ? AND raster_id = ?",
                (scan_id, raster_id),
            ).fetchone()
            if row is None:
                return {"raster_id": raster_id, "region": None}
            region = dict(row)
            for field in ("polygon", "centroid", "bbox"):
                region[field] = service._load(region[f"{field}_json"])
                del region[f"{field}_json"]
            region["needs_review"] = bool(region["needs_review"])
            return {"raster_id": raster_id, "region": region}

    @app.patch("/v1/scans/{scan_id}/regions/{region_id}", dependencies=auth)
    def relabel_region(
        scan_id: int, region_id: int, body: LabelPatch, request: Request
    ) -> dict:
        with _db(request).connect() as conn:
            return service.set_region_number(conn, scan_id, region_id, body.label)

    @app.get("/v1/scans/{scan_id}/palette", dependencies=auth)
    def palette(scan_id: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            return {"palette": service.get_palette(conn, scan_id)}

    @app.post("/v1/scans/{scan_id}/palette", dependencies=auth)
    def save_palette(
        scan_id: int, body: PaletteRequest, request: Request
    ) -> dict:
        with _db(request).connect() as conn:
            return service.save_palette(
                conn,
                scan_id,
                palette_id=body.paletteId,
                entries=body.entries,
            )

    @app.post("/v1/scans/{scan_id}/finalize", status_code=201, dependencies=auth)
    def finalize(scan_id: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            return _decorate_template(service.finalize_scan(conn, _storage(request), scan_id))

    @app.get("/v1/scans/{scan_id}/template", dependencies=auth)
    def scan_template(scan_id: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            template = service.get_template_for_scan(conn, scan_id)
            if template is None:
                raise HTTPException(status_code=404, detail="template not found for scan")
            return _decorate_template(template)

    @app.get("/v1/templates/{template_id}", dependencies=auth)
    def template(template_id: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            return _decorate_template(service.get_template(conn, template_id))

    @app.post("/v1/templates/{template_id}/colors/shuffle", dependencies=auth)
    def shuffle_template_colors(template_id: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            return _decorate_template(service.shuffle_template_colors(conn, _storage(request), template_id))

    @app.patch("/v1/templates/{template_id}/colors/{number}", dependencies=auth)
    def set_template_color(template_id: int, number: int, body: TemplateColorRequest, request: Request) -> dict:
        with _db(request).connect() as conn:
            return _decorate_template(
                service.set_template_color(conn, _storage(request), template_id, number, body.color_hex)
            )

    @app.get("/v1/templates/{template_id}/fills", dependencies=auth)
    def template_fills(template_id: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            tpl = service.get_template(conn, template_id)
            return {"template_id": template_id, "fills": tpl["fills"], "progress": tpl["progress"]}

    @app.put("/v1/templates/{template_id}/fills", dependencies=auth)
    def put_template_fills(template_id: int, body: FillBatchRequest, request: Request) -> dict:
        with _db(request).connect() as conn:
            tpl = service.apply_fill_deltas(conn, template_id, [f.model_dump() for f in body.fills])
            return {"template_id": template_id, "fills": tpl["fills"], "progress": tpl["progress"]}

    @app.delete("/v1/templates/{template_id}/fills", dependencies=auth)
    def delete_template_fills(template_id: int, request: Request) -> dict:
        with _db(request).connect() as conn:
            tpl = service.clear_fills(conn, template_id)
            return {"template_id": template_id, "fills": tpl["fills"], "progress": tpl["progress"]}

    @app.get("/v1/templates/{template_id}/label.png", dependencies=auth)
    def template_label(template_id: int, request: Request) -> FileResponse:
        with _db(request).connect() as conn:
            template = service.get_template(conn, template_id)
        return _file(_storage(request), template["label_key"], "image/png")

    @app.get("/v1/templates/{template_id}/outline.png", dependencies=auth)
    def template_outline(template_id: int, request: Request) -> FileResponse:
        with _db(request).connect() as conn:
            template = service.get_template(conn, template_id)
        return _file(_storage(request), template["outline_key"], "image/png")

    @app.get("/v1/templates/{template_id}/export.png", dependencies=auth)
    def template_export(template_id: int, request: Request) -> FileResponse:
        with _db(request).connect() as conn:
            template = service.get_template(conn, template_id)
        return _file(_storage(request), template["export_key"], "image/png")

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(
        "pbs_api.app:create_app",
        factory=True,
        host=os.getenv("PBS_HOST", "127.0.0.1"),
        port=int(os.getenv("PBS_PORT", "8000")),
        log_config=None,  # keep our JSON logging/formatting
        access_log=False,  # we emit structured request logs via middleware
    )


if __name__ == "__main__":  # pragma: no cover
    main()
