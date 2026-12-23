"""Signal measurements. No knowledge of evaluators or profiles."""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from .audio import Audio

EPS = 1e-12
BANDS = {
    "sub": (20, 60),
    "bass": (60, 150),
    "low_mid": (150, 500),
    "mid": (500, 2000),
    "high_mid": (2000, 6000),
    "high": (6000, 16000),
}


def db(power, floor: float = EPS):
    return 10 * np.log10(np.maximum(power, floor))


# --- loudness: ITU-R BS.1770-4 / EBU Tech 3341, 3342 ---------------------------------------------


def k_weighting(sr: int) -> np.ndarray:
    """Second-order sections of the BS.1770 pre-filter and RLB filter for any sample rate."""
    f0, gain, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * f0 / sr)
    vh = 10 ** (gain / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = [
        (vh + vb * k / q + k * k) / a0,
        2 * (k * k - vh) / a0,
        (vh - vb * k / q + k * k) / a0,
        1,
        2 * (k * k - 1) / a0,
        (1 - k / q + k * k) / a0,
    ]
    f0, q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * f0 / sr)
    a0 = 1 + k / q + k * k
    highpass = [1, -2, 1, 1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return np.array([shelf, highpass])


def block_power(audio: Audio, block: float, hop: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """K-weighted channel-summed power per block. Returns (block centre times, power)."""

    def cumulative() -> np.ndarray:
        x = audio.samples if audio.channels <= 2 else audio.samples[:2]
        if audio.channels == 1:  # a mono file plays from both speakers
            x = np.repeat(x, 2, axis=0)
        y = signal.sosfilt(k_weighting(audio.sr), x.astype(np.float64), axis=1)
        return np.concatenate([[0.0], np.cumsum((y**2).sum(axis=0))])

    c = audio.memo("kcum", cumulative)
    n, h = round(block * audio.sr), round(hop * audio.sr)
    n = min(n, len(c) - 1)
    starts = np.arange(0, len(c) - n, h)
    return (starts + n / 2) / audio.sr, np.maximum((c[starts + n] - c[starts]) / n, 0)


def lufs(power):
    return -0.691 + db(power)


def integrated_loudness(audio: Audio) -> float:
    _, p = block_power(audio, 0.4)
    p = p[lufs(p) > -70]
    if len(p) == 0:
        return float("-inf")
    p = p[lufs(p) > lufs(p.mean()) - 10]
    return float(lufs(p.mean()))


def loudness_range(audio: Audio) -> float | None:
    if audio.duration < 6:
        return None
    _, p = block_power(audio, 3.0)
    p = p[lufs(p) > -70]
    if len(p) == 0:
        return None
    level = lufs(p[lufs(p) > lufs(p.mean()) - 20])
    return float(np.percentile(level, 95) - np.percentile(level, 10))


def true_peak_db(audio: Audio) -> float:
    """4x oversampled peak (BS.1770 Annex 2)."""

    def compute() -> float:
        peak = 0.0
        step, pad = audio.sr * 20, 64
        for i in range(0, audio.samples.shape[1], step):
            start = max(0, i - pad)
            up = signal.resample_poly(audio.samples[:, start : i + step + pad], 4, 1, axis=1)
            # The filter rings where the chunk was cut, so only its own part counts.
            own = up[:, 4 * (i - start) : 4 * (i - start + step)]
            peak = max(peak, float(np.abs(own).max()))
        return 20 * np.log10(max(peak, EPS))

    return audio.memo("true_peak", compute)


# --- defects ------------------------------------------------------------------------------------


def clipped_runs(x: np.ndarray, sr: int, min_run: int = 3) -> list[tuple[int, int]]:
    """Flat-topped runs near the local peak that are entered or left too steeply to be a smooth
    crest. Works at any gain, so audio clipped first and attenuated later is still found."""
    a = np.abs(x.astype(np.float64))
    out = []
    win = sr
    for base in range(0, len(a), win):
        seg = a[base : base + win]
        peak = seg.max(initial=0)
        if peak < 1e-3:
            continue
        eps = 2e-4 * peak + 3e-5
        idx = np.flatnonzero(seg >= peak - eps)
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            n = len(run)
            i, j = base + run[0], base + run[-1]
            if n < min_run or i < 2 or j + 2 >= len(a) or np.sign(x[i]) != np.sign(x[j]):
                continue
            step = max(a[i] - a[i - 2], a[j] - a[j + 2])
            if step > 3 * 4 * eps * (2 * n + 4) / n**2:
                out.append((int(i), int(j) + 1))
    return out


def flat_peaks(x: np.ndarray, sr: int) -> float | None:
    """Percentage points by which flat tops are more common among the loudest waves than among
    quieter ones of the same length. Clipping still shows here after lossy coding; a limiter, which
    lowers whole waves, does not. None if the audio is too short or too quiet to tell."""
    a = np.abs(x.astype(np.float64))
    sign = np.signbit(x)
    start = np.concatenate([[0], np.flatnonzero(sign[1:] != sign[:-1]) + 1])
    n = np.diff(np.append(start, len(a)))
    peak = np.maximum.reduceat(a, start)
    # A sine spends 35 % of a half-wave above 0.85 of its peak.
    flat = np.add.reduceat(a >= 0.85 * np.repeat(peak, n), start) > 0.5 * n
    keep = n >= 6
    n, peak, flat, second = n[keep], peak[keep], flat[keep], start[keep] // sr
    if len(n) < 200 or peak.max() < 1e-3:
        return None
    # The ceiling is the level where peaks pile up instead of getting rarer.
    ref = np.sort(peak)[-max(5, len(peak) // 5000)]
    edges = np.arange(-12, 2.01, 0.5)
    count = np.histogram(db((peak / ref) ** 2), edges)[0]
    pile = [
        (count[i] + 3) / (count[i - 5 : i - 2].mean() + 3) if count[i] >= 12 else 0
        for i in range(6, len(count))
    ]
    i = int(np.argmax(pile))
    if pile[i] < 1.15:
        return 0.0
    ceiling = ref * 10 ** (edges[i + 6] / 20)
    top = (peak >= 0.97 * ceiling) & (peak < 1.09 * ceiling)
    lower = (peak > 0.4 * ceiling) & (peak < 0.8 * ceiling)
    excess, total = np.zeros((2, second.max() + 1))
    for shortest in (6, 12, 24, 48, 96, 192):
        same = (n >= shortest) & (n < 2 * shortest)
        a, b = top & same, lower & same
        if a.sum() >= 5 and b.sum() >= 20:
            np.add.at(excess, second[a], flat[a] - flat[b].mean())
            np.add.at(total, second[a], 1)
    # One loud note can have flat tops of its own, so the worst second does not count.
    rest = np.arange(len(excess)) != np.argmax(excess)
    return max(0.0, 100 * excess[rest].sum() / total[rest].sum()) if total[rest].any() else 0.0


def gaps(x: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """Silent gaps, and gaps that lossy coding filled with noise."""
    out = silent_gaps(x, sr)
    out += [d for d in level_dips(x, sr) if not any(d[0] < b and a < d[1] for a, b in out)]
    return sorted(out)


def level_dips(
    x: np.ndarray, sr: int, drop: float = 25.0, min_s=0.01, max_s=2.0
) -> list[tuple[float, float]]:
    """Places where the level falls by `drop` dB and comes back, each within a few milliseconds."""
    hop = max(1, sr // 1000)
    n = len(x) // hop
    context, fall = 50, 4
    if n < 2 * context:
        return []
    p = (x[: n * hop].astype(np.float64).reshape(n, hop) ** 2).mean(axis=1)
    level = db(uniform_filter1d(p, 2))
    total = np.concatenate([[0], np.cumsum(p)])
    at = np.arange(context, n - fall)
    before = db((total[at] - total[at - context]) / context)
    near = db(np.max([p[at - k] for k in range(1, 6)], axis=0))
    # A note that ends by itself is already fading here; a cut one is not.
    trend = db((total[at] - total[at - 10]) / 10) - before
    falls = (
        (before > -50)
        & (trend > -6)
        & (near > before - 10)
        & (level[at] < near - 8)
        & (level[at + fall] < np.minimum(before, near) - drop)
    )
    out, end = [], 0
    for i, ref in zip(at[falls], before[falls], strict=True):
        if i < end:
            continue
        back = np.flatnonzero(level[i + fall :] > ref - drop + 3)
        if not len(back):
            break
        end = i + fall + int(back[0])
        if end + context > n or not min_s <= (end - i) * hop / sr <= max_s:
            continue
        floor = np.median(level[i + fall : end]) if end > i + fall else level[i + fall]
        # A note that fades in is still quiet a few milliseconds later; resumed audio is not.
        after = min(ref, db(p[end : end + context].mean()))
        if db(p[end : end + 10].max()) > floor + drop and db(p[end : end + 5].max()) > after - 8:
            out.append((i * hop / sr, end * hop / sr))
    # Three or more close together are short notes or a gate, not dropouts.
    starts = np.array([a for a, _ in out])
    return [d for d in out if np.sum(np.abs(starts - d[0]) <= 1.5) < 3]


def silent_gaps(x: np.ndarray, sr: int, min_s=0.01, max_s=2.0) -> list[tuple[float, float]]:
    """Near-digital silence that starts and ends abruptly inside otherwise audible material."""
    hop = max(1, sr // 1000)
    n = len(x) // hop
    level = db((x[: n * hop].astype(np.float64).reshape(n, hop) ** 2).mean(axis=1))
    padded = np.concatenate([[False], level < -80, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(int))).reshape(-1, 2)
    out = []
    for i, j in edges:
        if not min_s <= (j - i) * hop / sr <= max_s or i < 20 or j + 20 > n:
            continue
        # A release into silence is musical; a drop from full level within 3 ms is not.
        before = level[max(0, i - 3) : i].max()
        context = db(np.mean(10 ** (level[max(0, i - 50) : i] / 10)))
        if before > -50 and before > context - 12:
            out.append((i * hop / sr, j * hop / sr))
    return out


def clicks(x: np.ndarray, sr: int, ratio: float = 25.0) -> list[tuple[float, float]]:
    """Isolated sample-level discontinuities: (time, ratio of the jump to surrounding activity)."""
    d = np.abs(np.diff(x.astype(np.float64), 2))
    w, guard = max(8, sr // 1000), 4
    c = np.concatenate([[0.0], np.cumsum(d)])
    i = np.arange(len(d))
    lo, hi = np.maximum(i - guard, 0), np.minimum(i + guard + 1, len(d))
    left = (c[lo] - c[np.maximum(lo - w, 0)]) / w
    right = (c[np.minimum(hi + w, len(d))] - c[hi]) / w
    around = np.maximum(left, right)
    hit = np.flatnonzero((d > ratio * np.maximum(around, 1e-6)) & (d > 0.01))
    out: list[tuple[float, float]] = []
    for i in hit:
        t = (i + 1) / sr
        if not out or t - out[-1][0] > 0.005:
            out.append((t, float(d[i] / max(around[i], 1e-6))))
    return out


def drum_attacks(
    x: np.ndarray, sr: int, times: list[float], rise_db: float = 6.0, match: float = 0.8
) -> np.ndarray:
    """Which discontinuities start a drum hit: the level rises after them, or the sound recurs.

    A sustained tone recurs too, so the sound must also differ from the 100 ms before the jump.
    A splice from a quiet to a loud part looks like an attack and is reported as one.
    """
    guard, near, w, before = (int(s * sr) for s in (0.002, 0.01, 0.05, 0.1))
    slack, most = 5, 500
    edge = before + w + guard + slack
    pad = np.pad(x.astype(np.float32), edge)
    at = np.round(np.asarray(times, float) * sr).astype(int) + edge
    out = np.zeros(len(at), bool)

    def windows(at: np.ndarray, start: int, n: int) -> np.ndarray:
        return pad[at[:, None] + start + np.arange(n)]

    def level(y: np.ndarray) -> np.ndarray:
        return db((y.astype(np.float64) ** 2).mean(axis=1), 1e-10)

    def unit(y: np.ndarray) -> np.ndarray:
        y = y - y.mean(axis=1, keepdims=True)
        return y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-9)

    # Thousands of candidates are compared with an even sample of them.
    pick = np.unique(np.linspace(0, len(at) - 1, min(most, len(at))).astype(int))
    others = [unit(windows(at[pick], guard + k, w)) for k in range(-slack, slack + 1)]
    for i in range(0, len(at), 512):
        a = at[i : i + 512]
        # Two windows: a click may still ring in the first, a hit lasts through both.
        louder = np.minimum(level(windows(a, guard, near)), level(windows(a, guard + near, near)))
        rise = louder - level(windows(a, -guard - near, near))
        attack = (rise > rise_db) & (a - edge >= guard + near)
        after = unit(windows(a, guard, w))
        r = np.max([np.abs(after @ o.T) for o in others], axis=0)
        r[(np.arange(len(a)) + i)[:, None] == pick] = 0
        for k in np.flatnonzero((r.max(axis=1) > match) & ~attack):
            past = pad[a[k] - guard - before - w : a[k] - guard].astype(np.float64)
            c = np.concatenate([[0], np.cumsum(past)])
            c2 = np.concatenate([[0], np.cumsum(past**2)])
            var = np.maximum(c2[w:] - c2[:-w] - (c[w:] - c[:-w]) ** 2 / w, 1e-9)
            same = np.abs(signal.correlate(past, after[k], "valid", "fft")) / np.sqrt(var)
            attack[k] = same.max() <= match
        out[i : i + 512] = attack
    return out


def stutters(audio: Audio, threshold: float = 0.995) -> list[tuple[float, float, float]]:
    """Waveform repeating itself exactly at one lag of 30 ms to 1 s: (start, end, lag).

    Sustained tones also correlate with themselves, but at many lags; those are ignored.
    """
    sr = 8000
    x = audio.mono(sr).astype(np.float64)
    n, max_lag, min_lag = sr // 2, sr, int(0.03 * sr)
    out: list[tuple[float, float, float]] = []
    power = np.concatenate([[0], np.cumsum(x**2)])
    for i in range(max_lag, len(x) - n, n // 2):
        seg = x[i : i + n]
        e = power[i + n] - power[i]
        if e / n < 1e-6:
            continue
        past = x[i - max_lag : i + n - min_lag]
        c = signal.correlate(past, seg, "valid", method="fft")
        start = np.arange(len(c)) + i - max_lag
        ncc = c / np.sqrt(np.maximum((power[start + n] - power[start]) * e, 1e-12))
        k = int(ncc.argmax())
        # A piece repeated many times matches equally well at every multiple of its length.
        ties = signal.find_peaks(ncc, height=ncc[k] - 1e-3)[0]
        k = int(ties[-1]) if len(ties) else k
        lag = (len(c) - 1 - k + min_lag) / sr
        if ncc[k] > threshold and _single_lag(ncc, lag, len(c) - 1 + min_lag, sr):
            t0, t1 = i / sr - lag, (i + n) / sr
            if out and t0 <= out[-1][1]:
                out[-1] = (out[-1][0], t1, out[-1][2])
            else:
                out.append((t0, t1, lag))
    return out


def _single_lag(ncc: np.ndarray, lag: float, last: int, sr: int) -> bool:
    """True if every strong correlation peak is a multiple of `lag`."""
    peaks = signal.find_peaks(ncc, height=0.9)[0]
    ratio = (last - peaks) / sr / lag
    return bool(np.all(np.abs(ratio - np.round(ratio)) * lag < 0.003) and np.all(ratio > 0.5))


# --- spectrum -----------------------------------------------------------------------------------


def spectrogram(audio: Audio, sr: int = 22050, n_fft: int = 2048, hop: int = 512):
    """Mono power spectrogram: (freqs, times, power[f, t])."""

    def compute():
        y = audio.mono(sr)
        if len(y) < n_fft:
            y = np.pad(y, (0, n_fft - len(y)))
        f, t, z = signal.stft(y, sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="even")
        return f, t, np.abs(z) ** 2

    return audio.memo(("spec", sr, n_fft, hop), compute)


def long_term_spectrum(audio: Audio):
    def compute():
        n = min(8192, audio.samples.shape[1])
        f, p = signal.welch(audio.samples, audio.sr, nperseg=n, axis=1)
        return f, p.mean(axis=0)

    return audio.memo("ltas", compute)


def band_shares(audio: Audio) -> dict[str, float]:
    f, p = long_term_spectrum(audio)
    energy = {n: float(p[(f >= lo) & (f < hi)].sum()) for n, (lo, hi) in BANDS.items()}
    total = sum(energy.values()) or EPS
    return {n: e / total for n, e in energy.items()}


def spectral_tilt(audio: Audio) -> float | None:
    """Slope of the long-term spectrum in dB/octave between 100 Hz and 10 kHz."""
    f, p = long_term_spectrum(audio)
    edges = np.geomspace(100, min(10000, audio.sr * 0.45), 21)
    centres, level = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (f >= lo) & (f < hi)
        if m.any():
            centres.append(np.log2(np.sqrt(lo * hi)))
            level.append(db(p[m].mean(), 1e-16))
    if len(level) < 5 or max(level) < -120:
        return None
    return float(np.polyfit(centres, level, 1)[0])


def bandwidth(audio: Audio) -> float | None:
    """Highest frequency within 60 dB of the 1-4 kHz level."""
    f, p = long_term_spectrum(audio)
    ref = p[(f >= 1000) & (f < 4000)].mean() if audio.sr > 8000 else 0
    if ref < 1e-14:
        return None
    level = db(signal.medfilt(p, 9) / ref)
    above = np.flatnonzero(level > -60)
    return float(f[above[-1]]) if len(above) else None


def band_levels(audio: Audio, n_bands: int = 8, frame: float = 0.05):
    """Log-spaced band levels in dB, one row per `frame` seconds. Returns (times, [t, band])."""
    f, t, p = spectrogram(audio)
    edges = np.geomspace(40, 10000, n_bands + 1)
    m = np.stack(
        [p[(f >= lo) & (f < hi)].sum(axis=0) for lo, hi in zip(edges[:-1], edges[1:], strict=True)],
        axis=1,
    )
    step = max(1, round(frame / (t[1] - t[0]))) if len(t) > 1 else 1
    n = len(t) // step
    if n == 0:
        return t[:1], db(m[:1], 1e-10)
    return t[: n * step].reshape(n, step).mean(1), db(
        m[: n * step].reshape(n, step, -1).mean(axis=1), 1e-10
    )


def step_change(level: np.ndarray, frames: int) -> np.ndarray:
    """Mean of the `frames` rows after each boundary minus the `frames` rows before it."""
    level = level if level.ndim == 2 else level[:, None]
    n = len(level)
    out = np.zeros_like(level)
    if n < 2 * frames:
        return out
    c = np.concatenate([np.zeros((1, level.shape[1])), np.cumsum(level, axis=0)])
    i = np.arange(frames, n - frames + 1)
    out_i = (c[i + frames] - 2 * c[i] + c[i - frames]) / frames
    out[i[i < n]] = out_i[i < n]
    return out
