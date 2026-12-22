"""Audio container shared by all evaluators."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr


@dataclass(eq=False)
class Audio:
    """Float audio with shape (channels, samples). `start` is the offset within the source file."""

    samples: np.ndarray
    sr: int
    path: str | None = None
    start: float = 0.0
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.samples = np.atleast_2d(np.asarray(self.samples, dtype=np.float32))
        if self.samples.shape[1] == 0:
            raise ValueError("audio is empty")
        if self.samples.shape[0] > self.samples.shape[1]:
            raise ValueError("expected (channels, samples), got more channels than samples")
        if not np.all(np.isfinite(self.samples)):
            raise ValueError("audio contains NaN or infinite samples")

    @classmethod
    def load(cls, path: str | Path) -> Audio:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return cls(data.T, sr, path=str(path))

    def save(self, path: str | Path, subtype: str = "PCM_24") -> None:
        sf.write(str(path), self.samples.T, self.sr, subtype=subtype)

    @property
    def duration(self) -> float:
        return self.samples.shape[1] / self.sr

    @property
    def channels(self) -> int:
        return self.samples.shape[0]

    def memo(self, key, fn):
        """Compute `fn()` once per Audio instance; used to share features between evaluators."""
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def mono(self, sr: int | None = None) -> np.ndarray:
        def compute() -> np.ndarray:
            y = self.samples.mean(axis=0)
            return y if sr in (None, self.sr) else soxr.resample(y, self.sr, sr)

        return self.memo(("mono", sr or self.sr), compute)

    def slice(self, start: float, end: float) -> Audio:
        """Cut [start, end) seconds, relative to this clip."""
        i, j = max(0, round(start * self.sr)), min(self.samples.shape[1], round(end * self.sr))
        if j <= i:
            raise ValueError(f"empty range {start}-{end}s in {self.duration:.2f}s clip")
        if i == 0 and j == self.samples.shape[1]:
            return self
        return Audio(self.samples[:, i:j], self.sr, self.path, self.start + i / self.sr)

    @property
    def digest(self) -> str:
        def compute() -> str:
            h = hashlib.sha256(f"{self.sr}:{self.samples.shape}".encode())
            h.update(self.samples.tobytes())
            return h.hexdigest()

        return self.memo("digest", compute)
