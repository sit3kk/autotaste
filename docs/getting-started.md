# Getting started

## Install

Python 3.11 or newer. Tested on Linux and on macOS with Apple Silicon.

```bash
git clone https://github.com/sit3kk/autotaste && cd autotaste
pip install -e '.[beats]'
```

| Extra | Adds |
|---|---|
| `beats` | beat_this, a neural beat tracker. Recommended for transitions |
| `tunejury`, `laion`, `audiobox`, `muq` | One [preference model](models.md) each (`muq` has two) |
| `models` | All of the above |
| `parquet` | Reading Music Arena data for the benchmark |

`tunejury` and `models` need PyTorch 2.6, which has no build for Intel Macs. Without any extra you get
all signal metrics and a simpler beat tracker.

## First report

No audio at hand? This writes a few short clips with known faults:

```bash
python examples/gallery.py --audio gallery
```

```bash
music-eval analyze gallery/level_jump.wav -e levels,defects --html report.html
```

```
gallery/level_jump.wav  16.0 s  profile default

levels
  integrated_lufs                 -17.4 LUFS            contextual
  loudness_range_lu               12.4 LU               contextual
  true_peak_dbtp                  -1.5 dBTP             technical
  psr_db                          13.2 dB               contextual
  max_level_jump_lu               11.9 LU               contextual

defects
  clipped_samples_pct             0 %                   technical
  dropout_count                   0 count               technical
  click_count                     0 count               technical
  stutter_count                   0 count               contextual

findings
     7.40-   8.40  warning level changes by +11.9 LU
```

`report.html` is one file that works offline:

<img src="img/report.png" alt="HTML report with the level jump marked on the waveform" width="100%">

## How to read it

- **Findings** are places to listen to: start, end, severity, reason. A finding can be intended. A drop
  is also a level jump.
- **Metrics** are measurements. The word after the value says how to treat it: `technical` is usually
  a fault in any genre, `contextual` depends on genre and intent, `preference` comes from a model
  trained on human ratings, `experimental` has no validated link to quality.
- **`-` with a reason** means that the value cannot be measured here. It is not zero and not a fault.
  In JSON it is `null`.
- **"outside profile range"** appears only with a profile. Built-in ranges are starting values, not
  rules. [Make your own](testing.md#bounds-from-files-you-accept).

Check the lossless file if you have one. After MP3 coding most clicks and light clipping
are no longer detected, even if you can hear them. Numbers:
[benchmark](benchmark.md#after-mp3-and-other-lossy-coding).

## Common options

```bash
music-eval analyze album/ -o report.json                  # every file in a folder
music-eval analyze track.wav -e levels,defects            # only these evaluators
music-eval analyze track.wav -e +tunejury                 # the defaults plus one
music-eval analyze track.wav --windows sliding:10:5       # also every 10 s, in steps of 5 s
music-eval analyze track.wav --profile streaming_master   # compare with acceptance ranges
music-eval compare a.wav b.wav                            # two versions side by side
music-eval evaluators                                     # list all metrics
```

Profiles: `default`, `streaming_master`, `club_mix`, `open_format`, `acoustic_live`.

`compare` names a better side only for metrics where one direction is better. There is no overall
winner.

Next: [Checking transitions](transitions.md) · [What it catches](examples.md)
