from pbs_api.config import Settings


def test_ocr_backend_setting_is_removed(monkeypatch):
    monkeypatch.setenv("PBS_OCR_BACKEND", "none")

    assert not hasattr(Settings.from_env(), "ocr_backend")


def test_database_url_from_env(monkeypatch):
    monkeypatch.setenv("PBS_DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/pbs")

    assert Settings.from_env().database_url == "postgresql+psycopg://u:p@localhost:5432/pbs"
