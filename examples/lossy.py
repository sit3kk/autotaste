"""Do faults put into real tracks survive lossy coding? Needs ffmpeg.

python examples/lossy.py tracks/ --skip 40 --count 40 -o docs/results/lossy.json
"""

import argparse
import io
import json
import random
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from autotaste import Audio, Engine

CODECS = {
    "wav": None,
    "mp3_192": ("mp3", "libmp3lame", "192k"),
    "mp3_128": ("mp3", "libmp3lame", "128k"),
    "mp3_64": ("mp3", "libmp3lame", "64k"),
    "aac_128": ("adts", "aac", "128k"),
    "opus_96": ("ogg", "libopus", "96k"),
}
SECONDS = 15


def coded(x: np.ndarray, sr: int, codec: str) -> np.ndarray:
    if not CODECS[codec]:
        return x
    fmt, encoder, rate = CODECS[codec]
    wav = io.BytesIO()
    sf.write(wav, x.T, sr, format="WAV", subtype="PCM_16")
    ffmpeg = ["ffmpeg", "-v", "error", "-i", "-"]
    small = subprocess.run(
        [*ffmpeg, "-c:a", encoder, "-b:a", rate, "-f", fmt, "-"],
        input=wav.getvalue(),
        capture_output=True,
        check=True,
    ).stdout
    raw = subprocess.run(
        [*ffmpeg, "-ar", str(sr), "-ac", str(len(x)), "-f", "f32le", "-"],
        input=small,
        capture_output=True,
        check=True,
    ).stdout
    y = np.frombuffer(raw, np.float32).reshape(-1, len(x)).T
    return aligned(y, x, sr)


def aligned(y: np.ndarray, x: np.ndarray, sr: int) -> np.ndarray:
    """Remove the delay added by the encoder, up to 0.2 s, so that the fault times still match."""
    n = max(x.shape[1], y.shape[1]) + int(0.2 * sr)
    match = np.fft.irfft(np.fft.rfft(y.mean(0), 2 * n) * np.conj(np.fft.rfft(x.mean(0), 2 * n)))
    return y[:, int(np.argmax(match[: int(0.2 * sr)])) :]


def limited(x: np.ndarray, sr: int, db: float) -> np.ndarray:
    """A 5 ms limiter: as loud as clipping, but it does not flatten peaks."""
    n = int(0.005 * sr) | 1
    gain = np.minimum(1, np.abs(x).max() / 10 ** (db / 20) / np.maximum(np.abs(x).max(0), 1e-9))
    return x * uniform_filter1d(minimum_filter1d(gain, n), n)


def fault_times(rng) -> np.ndarray:
    """Three times at least 1 s apart."""
    while True:
        t = np.sort(rng.uniform(1, SECONDS - 1.3, 3))
        if np.diff(t).min() >= 1:
            return t


def matched(starts: list[float], times) -> int:
    """How many faults were found, with each report used once."""
    left, found = sorted(starts), 0
    for t in times:
        near = [s for s in left if abs(s - t) < 0.06]
        if near:
            left.remove(near[0])
            found += 1
    return found


def versions(x: np.ndarray, sr: int, rng):
    """Name, audio and true fault times."""
    peak = np.abs(x).max()
    at = (fault_times(rng) * sr).astype(int)
    yield "clean", x, []
    yield "limiter_6db", limited(x, sr, 6), []
    for db in (3, 6):
        top = peak / 10 ** (db / 20)
        yield f"clipping_{db}db", np.clip(x, -top, top), []
    y = x.copy()
    for i in at:
        y[:, i : i + int(0.05 * sr)] = 0
    yield "dropout_50ms", y, at / sr
    y = x.copy()
    for i in at:
        y[:, i] += 0.7 * peak * rng.choice([-1, 1])
    yield "click", np.clip(y, -1, 1), at / sr


def check(job) -> list[dict]:
    seed, path = job
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    start = min(5 * sr, max(0, len(x) - SECONDS * sr))
    x = x[start : start + SECONDS * sr].T
    x = x * (0.9 / max(np.abs(x).max(), 1e-6))
    engine, out = Engine(["defects"], cache=False), []
    for name, y, times in versions(x, sr, np.random.default_rng(seed)):
        for codec in CODECS:
            report = engine.analyze(Audio(coded(y, sr, codec), sr))
            # The excerpt itself starts and ends abruptly.
            found = [f for f in report.findings if f.end > 0.1 and f.start < SECONDS - 0.1]
            row = {"version": name, "codec": codec}
            row["clipping"] = any(f.code.startswith("clipping") for f in found)
            for code in ("dropout", "click"):
                starts = [f.start for f in found if f.code == code]
                row[code] = bool(starts)
                if name.startswith(code):
                    row["found"] = matched(starts, times)
            out.append(row)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--count", type=int, default=40)
    p.add_argument("-j", "--workers", type=int, default=4)
    p.add_argument("-o", "--out", type=Path)
    a = p.parse_args()
    files = sorted(f for f in a.folder.iterdir() if f.suffix in (".mp3", ".wav", ".flac"))
    random.Random(1).shuffle(files)
    jobs = list(enumerate(files))[a.skip : a.skip + a.count]
    short = [path.name for _, path in jobs if sf.info(path).duration < SECONDS]
    jobs = [job for job in jobs if job[1].name not in short]
    if not jobs:
        p.error(f"no audio of {SECONDS} s or more")
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for part in pool.map(check, jobs) for r in part]
    result = {"tracks": len(jobs), "too_short": len(short), "faults_per_track": 3, "codecs": {}}
    for codec in CODECS:

        def files_with(version, key, codec=codec):
            return sum(r[key] for r in rows if (r["version"], r["codec"]) == (version, codec))

        result["codecs"][codec] = {
            "dropouts_found": files_with("dropout_50ms", "found"),
            "clicks_found": files_with("click", "found"),
            "tracks_with_clipping_6db_found": files_with("clipping_6db", "clipping"),
            "tracks_with_clipping_3db_found": files_with("clipping_3db", "clipping"),
            "false_dropout": files_with("clean", "dropout"),
            "false_click": files_with("clean", "click"),
            "false_clipping": files_with("clean", "clipping"),
            "false_clipping_limiter": files_with("limiter_6db", "clipping"),
        }
    text = json.dumps(result, indent=2)
    print(text)
    if a.out:
        a.out.write_text(text + "\n", "utf-8")


if __name__ == "__main__":
    main()
