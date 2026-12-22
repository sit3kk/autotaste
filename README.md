# autotaste

Measures the quality of rendered music: signal faults, loudness, rhythm, harmony, structure and DJ
transitions. Optional pretrained models predict human preference. Runs locally on CPU.

It answers "what is wrong and where" and "which version is better". It does not output one quality
score.

## Install

Python 3.11 or newer. Tested on Linux and on macOS with Apple Silicon. `tunejury` and `models` need
PyTorch 2.6, which has no build for Intel Macs.

```bash
git clone https://github.com/sit3kk/autotaste && cd autotaste
pip install -e .
```

Optional extras: `beats` (beat_this, recommended for transitions), `tunejury`, `laion`, `audiobox`,
`muq`, `models` (all of them), `parquet`.

```bash
pip install -e '.[beats,tunejury]'
```

Model licences differ and some forbid commercial use: [docs/models.md](docs/models.md).

## Use

```bash
music-eval analyze track.wav --html report.html -o report.json
music-eval analyze track.wav --windows sliding:10:5 --profile streaming_master
music-eval analyze track.wav -e +tunejury

music-eval compare a.wav b.wav -e +tunejury

music-eval transition mix.wav --start 30 --end 60
music-eval transition mix.wav --start 30 --end 60 --track-a a.wav --track-b b.wav --b-at 30:0
```

`-e` selects evaluators; `+name` adds one to the defaults. `music-eval evaluators` lists every metric.
`--b-at 30:0` means that second 0 of track B plays at second 30 of the mix.

```python
from autotaste import Engine

report = Engine(["levels", "defects", "rhythm"]).analyze("track.wav")
report.metric("true_peak_dbtp")
for f in report.findings:
    print(f.start, f.end, f.message)
```

| Command | |
|---|---|
| `test tests.yaml` | Regression tests. Exits with 1 on failure ([example](examples/regression.yaml)) |
| `calibrate accepted/ --metrics integrated_lufs,psr_db` | Writes such a test from files you accept |
| `listen study.yaml` | Blind A/B listening test in the browser ([example](examples/study.yaml)) |
| `agreement study.yaml ratings.jsonl` | Agreement between raters, and between raters and metrics |
| `benchmark --dataset dir` | Agreement with your own ratings in `manifest.jsonl` |
| `validate-evaluators` | Checks that metrics react to known faults |
| `report results/` | HTML from saved JSON |
| `synth out/` | Test audio with known tempo and key |

## What to trust

**Signal and transition metrics** were tested on synthetic audio with known faults (976 runs). The metric
moved in the expected direction in 90-100 % of cases for clipping, dropouts, clicks, level jumps,
timing and tempo, beat offset, key distance and gaps. Weaker: two bass lines 78-89 %, repeated
buffers 75 %, shuffled segments 65 %. Beat offset in a mix is measured with a median error of 0.6 ms.

**Preference models** are weak predictors. On 240 real listener choices from Music Arena, TuneJury
matched the listener in 58 % of pairs (95 % CI 51-64 %, chance is 50 %). Choosing the louder track
matched in 66 %. Do not use these models as the only criterion.

Method, full tables and weak spots: [docs/benchmark.md](docs/benchmark.md).

## Limits

- Validation uses synthetic audio in eight styles. Results on real recordings can be worse.
- Phrase alignment, bass overlap and changeover time need both source tracks.
- Beat alignment needs a constant tempo near the transition. Beatless music gets no value.
- Profile ranges are starting values. Calibrate them on your own material.
- `critique` sends audio to a local audio language model (for example Music Flamingo in llama.cpp).
  In a test with Music Flamingo it described a chord progression as one unchanging chord and missed
  the dropouts. Experimental.

## Docs

[Architecture](docs/architecture.md) · [Writing an evaluator](docs/evaluators.md) ·
[Benchmark](docs/benchmark.md) · [Models and licences](docs/models.md) ·
[Contributing](CONTRIBUTING.md)

Apache-2.0
