<img src="docs/img/banner.png" alt="autotaste" width="100%">

# autotaste

[![CI](https://github.com/sit3kk/autotaste/actions/workflows/ci.yml/badge.svg)](https://github.com/sit3kk/autotaste/actions/workflows/ci.yml)

Finds faults in rendered music and DJ transitions, and says where they are. Runs locally on CPU.

```
$ music-eval transition mix.wav --start 15.48 --end 23.23 --track-a a.wav --track-b b.wav
...
findings
    18.47-  22.47  warning both basslines play at similar level
```

<img src="docs/img/two_basses.svg" alt="Two basslines at once, marked by autotaste" width="100%">

## What it catches

| In a track | In a DJ transition |
|---|---|
| [Clipping](docs/examples.md#clipping) | [Beats that do not line up](docs/examples.md#beats-do-not-line-up) |
| [Clicks](docs/examples.md#click) and [dropouts](docs/examples.md#dropout) | [Different tempo](docs/examples.md#different-tempo) |
| [Repeated buffers](docs/examples.md#repeated-buffer) | [Two basslines at once](docs/examples.md#two-basslines-at-once) |
| [Level jumps](docs/examples.md#level-jump) | [Clashing keys](docs/examples.md#clashing-keys) |
| [Broken beat](docs/examples.md#broken-beat) | [Holes and sudden cuts](docs/examples.md#hole-in-the-transition) |
| [Channels out of phase](docs/examples.md#channels-out-of-phase) | [Tracks at different levels](docs/examples.md#next-track-too-quiet) |

Each link has the numbers and a command you can repeat, and MP3 files to compare by ear. The same page lists
[what it does not catch](docs/examples.md#what-it-does-not-catch).

It does not tell you if music is good. There is no overall score.

## Install

Python 3.11 or newer, Linux or macOS with Apple Silicon.

```bash
git clone https://github.com/sit3kk/autotaste && cd autotaste
pip install -e '.[beats]'
```

`beats` adds the beat tracker recommended for transitions. Other extras and Intel Macs:
[Getting started](docs/getting-started.md#install).

## Use

```bash
music-eval analyze track.wav --html report.html
music-eval compare a.wav b.wav
music-eval transition mix.wav --start 30 --end 60
music-eval test quality.yaml
```

```python
from autotaste import Engine

report = Engine(["levels", "defects", "rhythm"]).analyze("track.wav")
report.metric("true_peak_dbtp")
for f in report.findings:
    print(f.start, f.end, f.message)
```

## Documentation

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Install, first report, how to read it |
| [What it catches](docs/examples.md) | One example per fault |
| [Checking transitions](docs/transitions.md) | Mix alone or with both tracks, how to read each number |
| [Tests and listening](docs/testing.md) | Fail a build on bad audio, blind A/B tests, your own ratings |
| [Metrics](docs/metrics.md) | Every metric, its unit and limits |
| [Models and licences](docs/models.md) | Optional pretrained models. Some forbid commercial use |
| [Benchmark](docs/benchmark.md) | How it was tested and where it fails |
| [Writing an evaluator](docs/evaluators.md) | Add your own metric |
| [Architecture](docs/architecture.md) | Modules, profiles, cache |

## What to trust

**Signal and transition metrics** were tested on synthetic audio with known faults (1120 runs). The
metric moved in the expected direction in 90-100 % of cases for clipping, dropouts, clicks, level
jumps, repeated buffers, timing and tempo, beat offset, key distance and gaps. Weaker: two bass
lines 78-89 %, shuffled segments 65 %. Results on real recordings can be worse.

**Preference models** are weak predictors of taste. On 240 real listener choices TuneJury matched the
listener in 58 % of pairs (95 % CI 51-64 %, chance is 50 %). Choosing the louder track matched in 66 %.

Method and full tables: [Benchmark](docs/benchmark.md).

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md)

## Licence

Apache-2.0. Model weights have their own licences.
