"""Local-file artifact storage for the spike (swap for S3/R2 later)."""

from __future__ import annotations

import shutil
from pathlib import Path

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class Storage:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        target = (self.root / key).resolve()
        if not target.is_relative_to(self.root):
            raise ValueError(f"invalid storage key: {key}")
        return target

    def write(self, key: str, data: bytes) -> str:
        target = self.path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return key

    def read(self, key: str) -> bytes:
        return self.path(key).read_bytes()

    def remove_tree(self, key: str) -> None:
        target = self.path(key)
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()

    def scan_dir_key(self, scan_id: int) -> str:
        return f"scans/{scan_id}"

    def template_dir_key(self, template_id: int) -> str:
        return f"templates/{template_id}"
