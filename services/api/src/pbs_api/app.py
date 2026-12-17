"""FastAPI app for Picture by Numbers."""

from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from psycopg import Error as PsycopgError
from sqlalchemy.exc import SQLAlchemyError

from . import service
from .config import Settings
from .db import Database
from .palettes import PRESETS
from .schemas import LabelPatch, PaletteRequest, ProjectCreate
from .storage import ALLOWED_SUFFIXES, Storage
from .worker import ScanWorker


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
    db_error: str | None = None
    try:
        database = Database(settings.database_url, auto_migrate=True)
    except Exception as exc:
        database = None
        db_error = str(exc)
    storage = Storage(settings.storage_root)
    worker = ScanWorker(database, storage, settings.ocr_backend, settings.poll_interval) if database is not None else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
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
        description="Upload a canvas photo, review number clusters, map a palette, finalize a template.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.db = database
    app.state.db_error = db_error
    app.state.storage = storage
    app.state.worker = worker

    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.getenv("PBS_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _is_authenticated(request: Request) -> bool:
        password = request.app.state.settings.auth_password
        if not password:
            return True
        return request.cookies.get("pbs_auth") == password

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

    async def db_unavailable(_: Request, exc: Exception):
        # DB connection/query failures surface as a clear 503 instead of a 500 traceback.
        return JSONResponse(status_code=503, content={"detail": f"Database unavailable: {exc}"})

    for _exc in (PsycopgError, SQLAlchemyError, OSError):
        app.add_exception_handler(_exc, db_unavailable)

    @app.get("/v1/auth/status")
    def auth_status(request: Request) -> dict:
        enabled = bool(request.app.state.settings.auth_password)
        return {"auth_enabled": enabled, "authenticated": _is_authenticated(request)}

    @app.post("/v1/auth/login")
    def login(request: Request, body: dict):
        password = request.app.state.settings.auth_password
        if not password:
            return {"ok": True, "auth": "disabled", "auth_enabled": False, "authenticated": True}
        if body.get("password") != password:
            raise HTTPException(status_code=401, detail="invalid password")
        response = JSONResponse({"ok": True, "auth_enabled": True, "authenticated": True})
        response.set_cookie("pbs_auth", password, httponly=True, samesite="lax", path="/")
        return response

    @app.post("/v1/auth/logout")
    def logout() -> JSONResponse:
        response = JSONResponse({"ok": True})
        response.delete_cookie("pbs_auth", path="/")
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
            # lightweight resume info: attach template id when present
            for scan in scans:
                row = conn.execute(
                    "SELECT id FROM templates WHERE scan_id = ? ORDER BY id DESC LIMIT 1",
                    (scan["id"],),
                ).fetchone()
                scan["template_id"] = int(row["id"]) if row else None
            return service.get_project(conn, project_id) | {"scans": scans}

    @app.post("/v1/projects/{project_id}/scans", status_code=202, dependencies=auth)
    async def upload_scan(
        project_id: int, request: Request, file: UploadFile = File(...)
    ) -> dict:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(status_code=415, detail=f"unsupported file type: {suffix}")
        limit = request.app.state.settings.max_upload_bytes
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(status_code=413, detail="upload exceeds size limit")
        if not data:
            raise HTTPException(status_code=422, detail="empty upload")

        quad = None
        quad_raw = (request.query_params.get("quad") or "").strip()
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
            raise HTTPException(status_code=422, detail=str(exc)) from exc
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
    )


if __name__ == "__main__":  # pragma: no cover
    main()
