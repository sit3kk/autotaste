# Architecture

```
Audio.load -> Engine.analyze -> Evaluator.run (whole file, then each window) -> Report -> JSON / HTML
```

| Module | Role |
|---|---|
| `audio.py` | Decoding, slicing, mono/resampled views, in-memory feature cache |
| `dsp.py`, `beats.py`, `tonal.py` | Signal analysis. No dependency on PyTorch, except the optional beat_this backend |
| `evaluator.py` | `Evaluator`, `Context`, `Output`, registry |
| `engine.py` | Windows, caching, error isolation, comparison |
| `profiles.py` | Acceptance ranges by context, evaluator parameters, optional composite score |
| `benchmark/` | Synthetic fixtures, mutations, evaluator validation |
| `dataset.py` | Agreement with human ratings |
| `human/` | Blind listening test |
| `regression.py` | YAML tests |

## Metric kinds

| Kind | Meaning |
|---|---|
| `technical` | Property of the signal, for example clipping. Usually a fault in any genre |
| `contextual` | Depends on genre and intent, for example loudness or beat alignment |
| `preference` | Output of a model trained on human ratings |
| `experimental` | Not validated, or failed part of the validation |

A metric that cannot be measured is `null` with a `reason`. Beatless music has no tempo, not a bad tempo.

## Profiles

A profile holds acceptance ranges. It never changes a measurement. `genre` is stored in the report
and does not affect any metric. The ranges in the built-in profiles are starting values and are not
calibrated; `music-eval calibrate` derives bounds from files you already accept.

There is no overall score. A profile can define one with explicit weights:

```yaml
name: mine
composite:
  true_peak_dbtp: {weight: 1, worst: 0, best: -1}
  beat_alignment_error_ms: {weight: 2, worst: 50, best: 0}
```

It is not computed if any of its metrics is missing.

## Cache

Results are stored under `~/.cache/autotaste` (`AUTOTASTE_CACHE` overrides it). The key contains the
audio hash, package and evaluator versions, parameters, seed, device and context. Increase
`EvaluatorInfo.version` when an evaluator's output changes.
