from pbs_api.worker import ScanWorker


def test_scan_worker_uses_injected_ocr():
    stub = object()
    worker = ScanWorker(None, None, ocr=stub)

    assert worker._ocr_engine() is stub
