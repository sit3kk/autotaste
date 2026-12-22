# Benchmark

Three separate questions, with separate results:

1. Does a metric react to a known fault? `music-eval validate-evaluators`
2. Does it agree with listeners? `music-eval benchmark --dataset dir`
3. Do listeners agree with each other? `music-eval agreement study.yaml ratings.jsonl`

## 1. Known faults

Method: synthetic clips in eight styles and two seeds, and transitions in nine style pairs. Each fault
is applied at several levels. The changed clip is compared with its unchanged version.

- *Direction*: share of cases where the metric moves the expected way.
- *Coverage*: share of cases where the metric gives a value.
- *False positives*: share of harmless changes (gain, polarity, dither, trim, resampling, MP3) above the noise threshold.
  The threshold comes from half of the harmless changes and is tested on the other half.

976 runs, beat_this backend, 12 minutes on 4 cores. Raw data: [validation.json](results/validation.json).

| Fault | Metric | Direction | Coverage |
|---|---|---|---|
| Clipping | `clipped_samples_pct` | 0.95 | 1.00 |
| Dropouts | `dropout_count` | 1.00 | 1.00 |
| Clicks | `click_count` | 0.97 | 1.00 |
| Repeated buffer | `stutter_count` | 0.88 | 1.00 |
| Level jump | `max_level_jump_lu` | 1.00 | 1.00 |
| Compression | `psr_db` | 1.00 | 1.00 |
| White noise | `spectral_tilt_db_oct` | 0.96 | 1.00 |
| Low-pass | `bandwidth_hz` | 1.00 | 1.00 |
| Bass boost | `low_share` | 1.00 | 1.00 |
| Inverted channel | `phase_correlation`, `mono_loss_db` | 1.00 | 1.00 |
| Detuning | `tuning_cents` | 1.00 | 1.00 |
| Layer in another key | `roughness` | 1.00 | 1.00 |
| Layer in another key | `key_margin` (experimental) | 0.71 | 1.00 |
| Loose timing | `timing_jitter_ms` | 0.97 | 0.94 |
| Tempo drift | `tempo_variation_pct` | 1.00 | 0.92 |
| Shuffled segments | `beat_break_count` | 0.82 | 0.94 |

| Transition fault | Metric | Direction | Coverage |
|---|---|---|---|
| Beats 20-100 ms apart | `beat_alignment_error_ms` | 1.00 | 1.00 |
| Tempo 1-4 % apart | `tempo_mismatch_pct` | 1.00 | 1.00 |
| Phrase 4-8 beats off | `phrase_alignment_error_beats` (needs tracks) | 1.00 | 0.43 |
| Distant key | `harmonic_compatibility` | 1.00 | 1.00 |
| Two bass lines | `bass_overlap_pct` (needs tracks) | 0.89 | 1.00 |
| Two bass lines | `bass_buildup_db` | 0.89 | 1.00 |
| Level mismatch | `loudness_step_lu` | 1.00 | 1.00 |
| Hard cut | `changeover_s` (needs tracks) | 1.00 | 1.00 |
| Gap | `cutoff_db` | 1.00 | 1.00 |
| Gap | `energy_dip_lu` | 0.98 | 1.00 |

Median error against the known value: beat offset 0.6 ms from the mix alone (P90 1.2 ms), tempo
mismatch 0.003 percentage points, phrase offset 0.06 beats (9 cases).

False positives are 0 for most metrics; the highest is `timing_jitter_ms` with 0.08. Repeated runs give
identical values.

Weak spots:

- White noise is only separated from harmless changes at 10 dB SNR.
- One clipped decibel is detected in 62 % of clips, one repeated buffer in 25 %.
- `bass_overlap_pct` is right in half of the house and jazz cases; `bass_buildup_db` fails for ambient
  into ballad.
- `phrase_alignment_error_beats` gives no value when phrase boundaries are unclear.
- The fallback `onset` beat backend can lock to the off-beat or to double tempo. Use `beats` for
  transitions.

## 2. Agreement with listeners

240 battles from [Music Arena](https://huggingface.co/datasets/music-arena/music-arena-dataset)
(July 2026, CC-BY-4.0), sampled by [examples/music_arena.py](../examples/music_arena.py). Each battle is
one listener's choice between two generated tracks. Chance is 0.5. Intervals resample listeners.
The accuracy counts the higher value as preferred, unless stated otherwise.
Raw data: [music_arena.json](results/music_arena.json).

| Metric | Accuracy | 95 % CI | Instrumental (182) | Vocal (58) |
|---|---|---|---|---|
| `loudness_range_lu` | 0.70 | 0.60-0.78 | 0.77 | 0.47 |
| `integrated_lufs` | 0.66 | 0.60-0.71 | 0.65 | 0.67 |
| `max_level_jump_lu` | 0.60 | 0.49-0.68 | 0.69 | 0.31 |
| `tunejury_reward` (small) | 0.58 | 0.51-0.64 | 0.62 | 0.47 |
| `true_peak_dbtp` (lower preferred) | 0.38 | 0.33-0.44 | 0.40 | 0.34 |
| `psr_db` | 0.35 | 0.29-0.42 | 0.31 | 0.48 |

- TuneJury is slightly better than chance and not better than plain loudness. On vocal tracks it is
  not better than chance.
- Listeners chose the louder track more often. Compare clips at equal loudness; `music-eval listen`
  does this by default.
- The generator may explain part of the loudness effect: systems differ in both level and quality.
- The TuneJury heads were released after these battles. Overlap with their training data was not
  ruled out.
- `laion_aesthetics`, `audiobox`, `muq_eval` and `songeval` were not evaluated on this data.

In a separate check, white noise at 10 dB SNR raised the SongEval score from 2.66 to 3.90 and left
MuQ-Eval unchanged, while TuneJury fell from 0.87 to 0.35 (one clip). LAION preferred a clipped clip to
the clean one. Do not use these models to find technical faults.

## Your own data

`manifest.jsonl`, one line per pair or per rated file:

```json
{"audio_a": "a.wav", "audio_b": "b.wav", "preference": "a", "genre": "house", "artist": "x", "track": "y"}
{"audio": "c.wav", "rating": 4.2, "genre": "jazz", "artist": "z", "track": "w"}
```

`--split test` keeps items that share an artist or track in the same split.
