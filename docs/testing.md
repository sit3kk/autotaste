# Tests and listening

## Fail a build on bad audio

Paths are relative to the YAML file:

```yaml
name: master
version: "1"
audio: [audio/house.wav, audio/rock.wav]
assertions:
  - {metric: true_peak_dbtp, max: -1.0}
  - {metric: clipped_samples_pct, max: 0.001}
  - {metric: integrated_lufs, min: -18, max: -12}
```

```bash
music-eval test quality.yaml
```

```
PASS  master  audio/house.wav  clipped_samples_pct = 0  (max 0.001)
FAIL  master  audio/rock.wav  clipped_samples_pct = 0.364  (max 0.001)  above maximum
...
8 passed, 1 failed
```

The command exits with 1 if anything fails. A metric without a value also fails, unless the assertion
has `allow_missing: true`. `every_window: true` checks each window of `windows: sliding:10:5` as well.

A transition:

```yaml
name: transition
version: "1"
audio: mix.wav
transition:
  start: 15.48
  end: 23.23
  a: {path: a.wav}
  b: {path: b.wav, mix_time: 15.48}
assertions:
  - {metric: beat_alignment_error_ms, max: 30}
```

Full example: [examples/regression.yaml](../examples/regression.yaml).

## Bounds from files you accept

Start from at least five files that already sound right:

```bash
music-eval calibrate accepted/ --metrics integrated_lufs,psr_db -o quality.yaml
```

This writes a test whose limits are the lowest and highest value found, widened by 10 % of
the distance between them (`--margin`).

## Blind listening test

```yaml
name: transitions
pairs:
  - {id: one, a: old/one.wav, b: new/one.wav}
  - {id: two, a: old/two.wav, b: new/two.wav}
```

```bash
music-eval listen study.yaml -o ratings.jsonl
```

Open the printed address. The sides are shuffled and the loudness is matched, because listeners tend to
prefer the louder one. Then see if listeners agree with each other, and if any metric agrees with them:

```bash
music-eval agreement study.yaml ratings.jsonl -e levels,rhythm
```

## Your own ratings

If you already have ratings, put them in `dataset/manifest.jsonl`
([format](benchmark.md#your-own-data)):

```bash
music-eval benchmark --dataset dataset
```
