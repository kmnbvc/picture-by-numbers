from pbs_api.config import Settings


def test_default_ocr_backend_is_auto(monkeypatch):
    monkeypatch.delenv("PBS_OCR_BACKEND", raising=False)

    assert Settings.from_env().ocr_backend == "auto"


def test_ocr_backend_can_be_disabled(monkeypatch):
    monkeypatch.setenv("PBS_OCR_BACKEND", "none")

    assert Settings.from_env().ocr_backend == "none"


def test_database_url_from_env(monkeypatch):
    monkeypatch.setenv("PBS_DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/pbs")

    assert Settings.from_env().database_url == "postgresql+psycopg://u:p@localhost:5432/pbs"
