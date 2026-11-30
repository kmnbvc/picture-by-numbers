import os
from dataclasses import replace

os.environ.setdefault("PBS_WORKER", "0")

import pytest
from fastapi.testclient import TestClient

from pbs_api.app import create_app
from pbs_api.config import Settings


@pytest.fixture
def client(tmp_path):
    settings = replace(
        Settings.from_env(),
        data_dir=tmp_path / "data",
        ocr_backend="none",
        worker_enabled=False,
    )
    app = create_app(settings, start_worker=False)
    with TestClient(app) as test_client:
        yield test_client


def drain_queue(client: TestClient) -> int:
    """Run queued scan jobs synchronously in the test process."""
    worker = client.app.state.worker
    worker.max_attempts = 1
    processed = 0
    while worker.process_one():
        processed += 1
    return processed
