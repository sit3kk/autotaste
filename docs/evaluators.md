# Writing an evaluator

```python
from autotaste import Evaluator, register
from autotaste.evaluator import LOWER, TECH, spec
from autotaste.schemas import EvaluatorInfo


@register
class DcOffset(Evaluator):
    info = EvaluatorInfo(
        name="dc_offset",
        version="1",
        category="audio",
        metrics=[spec("dc_offset", "ratio", TECH, LOWER, "Largest channel mean")],
        limitations=["Very low frequencies can look like an offset in short files."],
    )
    defaults = {"limit": 0.01}

    def run(self, audio, ctx, out):
        v = abs(audio.samples.mean(axis=1)).max()
        out.metric("dc_offset", v)
        if v > self.params["limit"]:
            out.finding("dc_offset", 0, audio.duration, f"DC offset {v:.3f}")
```

Import the module before creating `Engine`, or expose it from a package so the CLI finds it:

```toml
[project.entry-points."autotaste.evaluators"]
dc_offset = "my_package.dc_offset"
```

- `audio.samples` is float32, `[channel, sample]`, at the file's own rate. `audio.mono(sr)` resamples.
- Times passed to `out.finding` and `out.curve` are relative to `audio`.
- Call `out.metric(name, None, reason="...")` when a value is undefined.
- `requires` accepts `transition`, `tracks`, `stems` and `references`. Without them the evaluator is skipped.
- Set `whole_track=True` if windows make no sense for it, and `optional=True` to keep it off by default.
- Raise an exception on failure. The engine records it and runs the other evaluators.

Add a mutation in `benchmark/mutations.py` that should move the metric, then run
`music-eval validate-evaluators`. If the metric does not react reliably, mark it `EXP`.
