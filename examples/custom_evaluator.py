"""Add an evaluator without touching the package: python examples/custom_evaluator.py track.wav"""

import sys

import numpy as np

from autotaste import Engine, Evaluator, register
from autotaste.evaluator import NONE, TECH, spec
from autotaste.schemas import EvaluatorInfo


@register
class Crest(Evaluator):
    info = EvaluatorInfo(
        name="crest",
        version="1",
        category="audio",
        metrics=[spec("crest_db", "dB", TECH, NONE, "Peak over RMS level")],
    )

    def run(self, audio, ctx, out):
        y = audio.mono()
        rms = np.sqrt((y**2).mean())
        out.metric("crest_db", 20 * np.log10(np.abs(y).max() / rms) if rms > 0 else None)


if __name__ == "__main__":
    report = Engine(["crest", "levels"]).analyze(sys.argv[1])
    for name in ("crest_db", "integrated_lufs"):
        print(name, report.metric(name))
