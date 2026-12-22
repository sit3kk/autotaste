"""Adapters for pretrained preference and aesthetics models.

Every checkpoint is pinned to a revision. Weights are downloaded on first use and never bundled.
"""

from __future__ import annotations

import hashlib
import urllib.request
from functools import lru_cache, partial
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from ..cache import default_dir
from ..evaluator import HIGHER, PREF, Evaluator, register, spec
from ..schemas import EvaluatorInfo

GENERAL = [
    "Trained on ratings of mostly AI-generated clips; accuracy on other material is unknown.",
    "Scores are relative. Compare clips of similar length scored by the same model.",
]


class MissingDependency(RuntimeError):
    pass


def require(module: str, extra: str) -> None:
    if find_spec(module) is None:
        raise MissingDependency(f"install with: pip install 'autotaste[{extra}]'")


def split(y: np.ndarray, sr: int, window: float, tail: float, limit: int | None = None):
    """Non-overlapping windows; a trailing one shorter than `tail` is dropped unless it is alone."""
    n = int(window * sr)
    parts = [y[i : i + n] for i in range(0, len(y), n)]
    parts = [p for i, p in enumerate(parts) if i == 0 or len(p) >= tail * sr]
    return parts[:limit]


class ModelEvaluator(Evaluator):
    extra: str
    module: str

    def cache_key(self, ctx):
        return f"{ctx.device}"

    def embed(self, audio, ctx, name: str, compute) -> np.ndarray:
        return ctx.cache.array(ctx.cache.key(audio.digest, name, ctx.device), compute)

    def evaluate(self, audio, ctx):
        require(self.module, self.extra)
        return super().evaluate(audio, ctx)


# --- TuneJury -----------------------------------------------------------------------------------

_TJ_HEAD_REVISION = "5282b1e937d0d74c24a9bf9272060e2ec086b55e"
_TJ = {
    "small": (
        "B1S_clap2_small_audio_only.pt",
        "laion/clap2-small-audioxl-s1B",
        "56bdd36775531b9b22ee7681437da32830bb50dd",
        512,
    ),
    "large": (
        "B1L_clap2_large_audio_only.pt",
        "laion/clap2-large-audioxl-s1B",
        "1fc47b9ed155a3da812a4976b07ae83ce0d26183",
        960,
    ),
}


@lru_cache(maxsize=2)
def _clap2(size: str, device: str):
    import open_clip
    from huggingface_hub import snapshot_download

    _, repo, revision, _ = _TJ[size]
    local = snapshot_download(repo, revision=revision, ignore_patterns=["model.safetensors"])
    model, preprocess = open_clip.create_model_from_pretrained("local-dir:" + local)
    return model.to(device).eval(), preprocess()


@lru_cache(maxsize=2)
def _tunejury_head(size: str):
    import torch
    from huggingface_hub import hf_hub_download
    from torch import nn

    file, _, _, dim = _TJ[size]
    layers, prev = [], dim
    for width in (1024, 512, 256, 128):
        layers += [nn.Linear(prev, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(0.5)]
        prev = width
    head = nn.ModuleDict({"net": nn.Sequential(*layers, nn.Linear(prev, 1))})
    path = hf_hub_download("TuneJury/tunejury", file, revision=_TJ_HEAD_REVISION)
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return head["net"].eval()


def clap2_embedding(audio, ctx, size: str = "small") -> np.ndarray:
    """Pooled CLAP2 embedding, preprocessed as in TuneJury training."""
    import torch

    model, preprocess = _clap2(size, ctx.device)
    parts = []
    with torch.inference_mode():
        for w in split(audio.mono(), audio.sr, 30.0, 5.0, limit=4):
            feats = preprocess((torch.from_numpy(w.copy())[None], audio.sr))
            batch = {k: v[None].to(ctx.device) for k, v in feats.items()}
            parts.append(model.encode_audio(batch, normalize=True).float().cpu().numpy()[0])
    e = np.mean(parts, axis=0)
    return e / np.linalg.norm(e)


@register
class TuneJury(ModelEvaluator):
    """Pairwise preference reward model (arXiv:2606.17006), CLAP2 audio-only heads."""

    module, extra = "open_clip", "tunejury"
    info = EvaluatorInfo(
        name="tunejury",
        version="1",
        category="preference",
        optional=True,
        devices=["cpu", "cuda", "mps"],
        channels="mono",
        min_duration_s=1.0,
        max_duration_s=120.0,
        license="Apache-2.0 (head and encoder)",
        metrics=[
            spec(
                "tunejury_reward",
                "logit",
                PREF,
                HIGHER,
                "Preference score; sigmoid(a - b) estimates P(a preferred to b)",
            )
        ],
        limitations=[
            *GENERAL,
            "Only the first 120 s are scored, as in training.",
            "Published accuracy on newer generators is near 0.55 (chance is 0.5).",
            "Training data includes sources with non-commercial terms.",
        ],
    )
    defaults = {"size": "small"}

    def run(self, audio, ctx, out):
        import torch

        size = self.params["size"]
        if size not in _TJ:
            raise ValueError(f"size must be one of {sorted(_TJ)}")
        e = self.embed(
            audio, ctx, f"clap2-{size}-{_TJ[size][2]}", lambda: clap2_embedding(audio, ctx, size)
        )
        with torch.inference_mode():
            score = _tunejury_head(size)(torch.from_numpy(e.astype(np.float32))[None]).item()
        out.metric("tunejury_reward", score)
        out.details["checkpoint"] = _TJ[size][0]


# --- LAION music aesthetics ---------------------------------------------------------------------

_LAION = ("laion/music-aesthetics", "f26ef77d263e664eca54379aee04ae0113061832")
_WHISPER = ("laion/music-whisper", "23dfa367927599130a7be9cfc33d1205d6e4b427")
_SONG_AXES = ["Coherence", "Musicality", "Memorability", "Clarity", "Naturalness"]


@lru_cache(maxsize=1)
def _laion(device: str):
    import torch
    from huggingface_hub import hf_hub_download
    from torch import nn
    from transformers import WhisperFeatureExtractor, WhisperModel

    extractor = WhisperFeatureExtractor.from_pretrained(_WHISPER[0], revision=_WHISPER[1])
    encoder = WhisperModel.from_pretrained(_WHISPER[0], revision=_WHISPER[1]).encoder

    def load(module, file, prefix=""):
        path = hf_hub_download(_LAION[0], file, revision=_LAION[1])
        state = torch.load(path, map_location="cpu", weights_only=True)
        module.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        )
        return module.eval()

    trunk = load(
        nn.Sequential(
            nn.Linear(23040, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.LayerNorm(256),
        ),
        "stage1_bottleneck.pt",
        "bottleneck.",
    )
    heads = {
        a: load(nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1)), f"expert_{a}.pt")
        for a in _SONG_AXES
    }
    return extractor, encoder.float().to(device).eval(), trunk, heads


@register
class LaionAesthetics(ModelEvaluator):
    """SongEval axes predicted from LAION music-whisper features."""

    module, extra = "transformers", "laion"
    info = EvaluatorInfo(
        name="laion_aesthetics",
        version="1",
        category="preference",
        optional=True,
        devices=["cpu", "cuda", "mps"],
        sample_rate=16000,
        channels="mono",
        min_duration_s=1.0,
        license="CC-BY-NC-SA-4.0 (head), Apache-2.0 (encoder)",
        metrics=[
            spec(f"laion_{a.lower()}", "score", PREF, HIGHER, f"{a}, 1 to 5", (1, 5))
            for a in _SONG_AXES
        ],
        limitations=[
            *GENERAL,
            "Non-commercial weights.",
            "Clips under 30 s are zero-padded, which the model did not see in training.",
        ],
    )

    def run(self, audio, ctx, out):
        import torch

        extractor, encoder, trunk, heads = _laion(ctx.device)

        def compute():
            rows = []
            for w in split(audio.mono(16000), 16000, 30.0, 10.0):
                w = np.pad(w, (0, 480000 - len(w)))
                x = extractor(w, sampling_rate=16000, return_tensors="pt").input_features
                h = encoder(x.to(ctx.device)).last_hidden_state.view(10, 150, 768)
                pooled = torch.cat([h.mean(1), h.amax(1), h.amin(1)], dim=1)
                rows.append(pooled.flatten().float().cpu().numpy())
            return np.stack(rows)

        with torch.inference_mode():
            e = torch.from_numpy(self.embed(audio, ctx, f"whisper-{_WHISPER[1]}", compute))
            z = trunk(e)
            for a, head in heads.items():
                out.metric(f"laion_{a.lower()}", head(z).mean().item())


# --- MuQ: SongEval and MuQ-Eval ------------------------------------------------------------------

_MUQ = ("OpenMuQ/MuQ-large-msd-iter", "0562a57814f6f8bbd9fdea0a25921a2fce1a841a")
_MUQ_EVAL = ("zhudi2825/MuQ-Eval-A1", "0e5ca7e28862da62d9bff68dadbc27b47f279c2d")
_SONGEVAL_URL = (
    "https://raw.githubusercontent.com/ASLP-lab/SongEval/"
    "848fb2ff3a2a9d64dcb20d46f07238c28abd7add/ckpt/model.safetensors"
)
_SONGEVAL_SHA = "0cb1eb8be02b96e9949ca3a2b66997c5ac7d9da3567240df4dbfc2048eb98efd"


def _muq_model():
    from muq import MuQ

    return MuQ.from_pretrained(_MUQ[0], revision=_MUQ[1])


def _fetch(url: str, sha256: str):
    path = default_dir() / "weights" / sha256[:16]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != sha256:
            tmp.unlink()
            raise RuntimeError(f"checksum mismatch for {url}")
        tmp.rename(path)
    return path


@lru_cache(maxsize=1)
def _songeval(device: str):
    import torch
    from safetensors.torch import load_file
    from torch import nn

    class Generator(nn.Module):
        """Head architecture of ASLP-lab/SongEval."""

        def __init__(self, d=1024):
            super().__init__()
            self.attn = nn.ModuleList(
                [nn.MultiheadAttention(d, 8, dropout=0.2, batch_first=True) for _ in range(4)]
            )
            self.ffd = nn.Sequential(nn.Linear(d, 4096), nn.ReLU(), nn.Linear(4096, d))
            self.fc = nn.Linear(2 * d, 5)

        def forward(self, x):
            x = h = self.ffd(x)
            for attn in self.attn:
                h, _ = attn(h, h, h, need_weights=False)
            return torch.tanh(self.fc(torch.cat([h.mean(1), x.amax(1)], 1))) * 2 + 3

    head = Generator()
    head.load_state_dict(load_file(_fetch(_SONGEVAL_URL, _SONGEVAL_SHA)))
    return _muq_model().to(device).eval(), head.to(device).eval()


@register
class SongEval(ModelEvaluator):
    """Song aesthetics on five axes (arXiv:2505.10793)."""

    module, extra = "muq", "muq"
    info = EvaluatorInfo(
        name="songeval",
        version="1",
        category="preference",
        optional=True,
        whole_track=True,
        devices=["cpu", "cuda", "mps"],
        sample_rate=24000,
        channels="mono",
        min_duration_s=5.0,
        license="CC-BY-NC-SA-4.0 (head), CC-BY-NC-4.0 (MuQ encoder)",
        metrics=[
            spec(f"songeval_{a.lower()}", "score", PREF, HIGHER, f"{a}, 1 to 5", (1, 5))
            for a in _SONG_AXES
        ],
        limitations=[
            *GENERAL,
            "Non-commercial weights.",
            "Trained on full songs with vocals; excerpts and instrumentals are out of domain.",
            "Memory grows with duration.",
        ],
    )

    def run(self, audio, ctx, out):
        import torch

        muq, head = _songeval(ctx.device)
        with torch.inference_mode():
            x = torch.from_numpy(audio.mono(24000).copy())[None].to(ctx.device)
            h = muq(x, output_hidden_states=True)["hidden_states"][6]
            for a, v in zip(_SONG_AXES, head(h)[0].tolist(), strict=True):
                out.metric(f"songeval_{a.lower()}", v)


@lru_cache(maxsize=1)
def _muq_eval(device: str):
    import torch
    from huggingface_hub import hf_hub_download
    from torch import nn

    path = hf_hub_download(_MUQ_EVAL[0], "model_state_dict.pt", revision=_MUQ_EVAL[1])
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    def part(prefix):
        return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}

    # The checkpoint has its own batch-norm statistics, so the stock encoder is not equivalent.
    encoder = _muq_model()
    encoder.load_state_dict(part("encoder.encoder."))
    pool = nn.Sequential(nn.Linear(1024, 128), nn.Tanh(), nn.Linear(128, 1))
    pool.load_state_dict(part("encoder.pooling.attention."))
    head = nn.Sequential(nn.Linear(1024, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))
    head.load_state_dict(part("heads.MI.mlp."))
    return tuple(m.float().to(device).eval() for m in (encoder, pool, head))


@register
class MuQEval(ModelEvaluator):
    """Musical impression MOS (arXiv:2603.22677, checkpoint A1)."""

    module, extra = "muq", "muq"
    info = EvaluatorInfo(
        name="muq_eval",
        version="1",
        category="preference",
        optional=True,
        devices=["cpu", "cuda", "mps"],
        sample_rate=24000,
        channels="mono",
        min_duration_s=2.0,
        license="MIT (head), CC-BY-NC-4.0 (MuQ encoder)",
        metrics=[
            spec("muq_eval_impression", "MOS", PREF, HIGHER, "Musical impression, 1 to 5", (1, 5))
        ],
        limitations=[
            *GENERAL,
            "Non-commercial encoder weights.",
            "Its authors report insensitivity to pitch and tempo errors.",
            "Scored in 10 s windows and averaged.",
            "The text-alignment head is not exposed because it never sees the prompt.",
        ],
    )

    def run(self, audio, ctx, out):
        import torch

        encoder, pool, head = _muq_eval(ctx.device)
        scores = []
        with torch.inference_mode():
            for w in split(audio.mono(24000), 24000, 10.0, 5.0):
                h = encoder(torch.from_numpy(w.copy())[None].to(ctx.device)).last_hidden_state
                scores.append(head((torch.softmax(pool(h), dim=1) * h).sum(1)).item())
        out.metric("muq_eval_impression", np.mean(scores))
        out.curve("muq_eval_impression", "MOS", np.arange(len(scores)) * 10.0 + 5, scores)


# --- Audiobox Aesthetics --------------------------------------------------------------------------


_AUDIOBOX_REVISION = "9b1dd8e5df9af7216e836a98974fe3b82c56ded6"


@lru_cache(maxsize=1)
def _audiobox():
    from audiobox_aesthetics import infer

    # The package has no revision argument.
    pinned = partial(infer.AesMultiOutput.from_pretrained, revision=_AUDIOBOX_REVISION)
    with patch.object(infer.AesMultiOutput, "from_pretrained", pinned):
        return infer.initialize_predictor()


@register
class Audiobox(ModelEvaluator):
    """Meta Audiobox Aesthetics (arXiv:2502.05139)."""

    module, extra = "audiobox_aesthetics", "audiobox"
    AXES = {
        "PQ": "production_quality",
        "PC": "production_complexity",
        "CE": "content_enjoyment",
        "CU": "content_usefulness",
    }
    info = EvaluatorInfo(
        name="audiobox",
        version="1",
        category="preference",
        optional=True,
        devices=["cpu", "cuda", "mps"],
        sample_rate=16000,
        channels="mono",
        min_duration_s=1.0,
        license="CC-BY-4.0",
        metrics=[
            spec(
                f"audiobox_{n}",
                "score",
                PREF,
                HIGHER,
                n.replace("_", " ").capitalize() + ", 1 to 10",
                (1, 10),
            )
            for n in AXES.values()
        ],
        limitations=[
            *GENERAL,
            "The package picks its own device: CUDA, then MPS, then CPU.",
            "Audio above 8 kHz is not seen.",
        ],
    )

    def run(self, audio, ctx, out):
        import torch

        batch = [{"path": torch.from_numpy(audio.samples.copy()), "sample_rate": audio.sr}]
        for axis, v in _audiobox().forward(batch)[0].items():
            out.metric(f"audiobox_{self.AXES[axis]}", v)
