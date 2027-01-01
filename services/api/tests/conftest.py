import os
from dataclasses import replace

os.environ.setdefault("PBS_WORKER", "0")

import pytest
from fastapi.testclient import TestClient

try:
    from testcontainers.community.postgres import PostgresContainer
except ImportError:
    try:
        from testcontainers.modules.postgres import PostgresContainer
    except ImportError:
        from testcontainers.postgres import PostgresContainer

from pbs_api.app import create_app
from pbs_api.config import Settings


class StubOCR:
    """Lightweight OCR test double: no model downloads and no auto-labels."""

    name = "stub"

    def suggest_image(self, image):
        return []

    def suggest_boxes(self, image, boxes):
        return [(None, 0.0)] * len(boxes)


@pytest.fixture(scope="session")
def postgres_url():
    with PostgresContainer("postgres:16-alpine") as pg:
        url = pg.get_connection_url()
        # testcontainers may return psycopg2 driver; normalize to psycopg v3.
        if url.startswith("postgresql+psycopg2://"):
            url = "postgresql+psycopg://" + url[len("postgresql+psycopg2://"):]
        elif url.startswith("postgresql://"):
            url = "postgresql+psycopg://" + url[len("postgresql://"):]
        yield url


@pytest.fixture
def client(tmp_path, postgres_url):
    settings = replace(
        Settings.from_env(),
        data_dir=tmp_path / "data",
        worker_enabled=False,
        database_url=postgres_url,
    )
    app = create_app(settings, start_worker=False)
    if app.state.worker is not None:
        app.state.worker._ocr = StubOCR()
    with TestClient(app) as test_client:
        # start from a clean schema state for each test
        db = test_client.app.state.db
        with db.engine.begin() as conn:
            conn.exec_driver_sql(
                "TRUNCATE corrections, fills, templates, palettes, regions, tokens, jobs, scans, projects RESTART IDENTITY CASCADE"
            )
        yield test_client


def drain_queue(client: TestClient) -> int:
    """Run queued scan jobs synchronously in the test process."""
    worker = client.app.state.worker
    worker.max_attempts = 1
    processed = 0
    while worker.process_one():
        processed += 1
    return processed
