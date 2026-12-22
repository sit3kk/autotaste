"""Content-addressed cache for results and embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def default_dir() -> Path:
    base = os.environ.get("AUTOTASTE_CACHE") or os.environ.get("XDG_CACHE_HOME")
    if os.environ.get("AUTOTASTE_CACHE"):
        return Path(base)
    return Path(base or Path.home() / ".cache") / "autotaste"


class Cache:
    def __init__(self, root: str | Path | None = None, enabled: bool = True) -> None:
        self.root = Path(root) if root else default_dir()
        self.enabled = enabled

    @staticmethod
    def key(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    def _path(self, kind: str, key: str, suffix: str) -> Path:
        return self.root / kind / key[:2] / f"{key}{suffix}"

    def _write(self, path: Path, write) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                write(f)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def get_text(self, key: str) -> str | None:
        p = self._path("results", key, ".json")
        return p.read_text("utf-8") if self.enabled and p.exists() else None

    def put_text(self, key: str, text: str) -> None:
        if self.enabled:
            self._write(self._path("results", key, ".json"), lambda f: f.write(text.encode()))

    def array(self, key: str, compute) -> np.ndarray:
        p = self._path("embeddings", key, ".npy")
        if self.enabled and p.exists():
            try:
                return np.load(p, allow_pickle=False)
            except (ValueError, EOFError, OSError):
                pass  # damaged file: compute again
        x = np.asarray(compute())
        if self.enabled:
            self._write(p, lambda f: np.save(f, x, allow_pickle=False))
        return x
