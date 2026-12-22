"""Text critique from an audio language model behind a local OpenAI-compatible server."""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.request
from urllib.parse import urlparse

import soundfile as sf

from ..audio import Audio
from ..evaluator import EXP, NONE, Evaluator, register, spec
from ..schemas import EvaluatorInfo, Severity

PROMPT = (
    "Listen to this music and list audible problems in mixing, timing, harmony, transitions and "
    "structure. Write one problem per line as [MM:SS] description. Do not guess the genre or the "
    "artist. If there are no problems, write NONE."
)
STAMP = re.compile(r"\[?\b(\d{1,2}):(\d{2})(?:\.\d+)?\b\]?")


def parse(text: str, duration: float) -> tuple[list[tuple[float, str]], int]:
    """Timestamped claims, and the number of claims that point outside the audio."""
    found, outside = [], 0
    for line in text.splitlines():
        m = STAMP.search(line)
        if not m:
            continue
        t = 60 * int(m[1]) + int(m[2])
        claim = re.sub(r"^\s*\d+[.)]", "", STAMP.sub("", line)).strip(" -*:\u2013\t")
        if t > duration:
            outside += 1
        elif claim:
            found.append((float(t), claim))
    return found, outside


@register
class Critique(Evaluator):
    cacheable = False  # the server can change its model
    info = EvaluatorInfo(
        name="critique",
        version="1",
        category="critique",
        optional=True,
        sample_rate=16000,
        channels="mono",
        min_duration_s=2.0,
        metrics=[
            spec("critique_claims", "count", EXP, NONE, "Timestamped claims made by the model"),
            spec("critique_invalid_times", "count", EXP, NONE, "Claims timed outside the audio"),
        ],
        limitations=[
            "Claims are unverified model output. Check them by listening or against the metrics.",
            "Language models name problems in clean audio too; the count is not a quality score.",
        ],
    )
    defaults = {
        "url": "http://127.0.0.1:8080/v1",
        "model": "default",
        "prompt": PROMPT,
        "max_tokens": 400,
        "timeout_s": 1800,
        "allow_remote": False,
    }

    def run(self, audio: Audio, ctx, out):
        host = urlparse(self.params["url"]).hostname
        if host not in ("127.0.0.1", "localhost", "::1") and not self.params["allow_remote"]:
            raise ValueError(f"{host} is not local; set allow_remote to upload audio there")
        buf = io.BytesIO()
        sf.write(buf, audio.mono(16000), 16000, format="WAV", subtype="PCM_16")
        clip = {"data": base64.b64encode(buf.getvalue()).decode(), "format": "wav"}
        body = {
            "model": self.params["model"],
            "temperature": 0,
            "seed": ctx.seed,
            "max_tokens": self.params["max_tokens"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_audio", "input_audio": clip},
                        {"type": "text", "text": self.params["prompt"]},
                    ],
                }
            ],
        }
        request = urllib.request.Request(
            self.params["url"].rstrip("/") + "/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.params["timeout_s"]) as r:
            reply = json.load(r)
        text = reply["choices"][0]["message"]["content"] or ""
        claims, outside = parse(text, audio.duration)
        out.details["model"] = reply.get("model")
        out.details["text"] = text
        out.metric("critique_claims", len(claims))
        out.metric("critique_invalid_times", outside)
        for t, claim in claims:
            out.finding(
                "model_claim",
                t,
                min(t + 1, audio.duration),
                f"unverified: {claim}",
                kind=EXP,
                severity=Severity.INFO,
            )
