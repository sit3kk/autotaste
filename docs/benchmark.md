# Benchmark

Three separate questions, with separate results:

1. Does a metric react to a known fault? `music-eval validate-evaluators`
2. Does it agree with listeners? `music-eval benchmark --dataset dir`
3. Do listeners agree with each other? `music-eval agreement study.yaml ratings.jsonl`

## 1. Known faults

Method: synthetic clips in eight styles and two seeds, and transitions in nine style pairs and one seed.
Most faults are applied at several levels. The changed clip is compared with its unchanged version.

- *Direction*: share of cases where the metric moves the expected way. No change counts as a miss.
- *Coverage*: share of cases where the metric gives a value.
- *Cases*: number of cases with a value.
- *False positives*: share of harmless changes (gain, polarity, dither, trim, resampling, MP3) above the noise threshold.
  Measured for clip metrics only.
  The threshold comes from half of the harmless changes and is tested on the other half.

1120 runs, beat_this backend, about 12 minutes on 4 cores. Raw data: [validation.json](results/validation.json).

| Fault | Metric | Direction | Coverage | Cases |
|---|---|---|---|---|
| Clipping | `clipped_samples_pct` | 0.91 | 1.00 | 64 |
| Dropouts | `dropout_count` | 1.00 | 1.00 | 48 |
| Clicks | `click_count` | 0.94 | 1.00 | 48 |
| Repeated buffer | `stutter_count` | 0.90 | 1.00 | 48 |
| Clipping, then MP3 | `flat_peaks_pct` | 0.56 | 1.00 | 48 |
| Dropouts, then MP3 | `dropout_count` | 1.00 | 1.00 | 48 |
| Clicks, then MP3 | `click_count` | 0.88 | 1.00 | 48 |
| Level jump | `max_level_jump_lu` | 1.00 | 1.00 | 48 |
| Compression | `psr_db` | 1.00 | 1.00 | 48 |
| White noise | `spectral_tilt_db_oct` | 0.96 | 1.00 | 48 |
| Low-pass | `bandwidth_hz` | 1.00 | 1.00 | 48 |
| Bass boost | `low_share` | 1.00 | 1.00 | 48 |
| Inverted channel | `phase_correlation`, `mono_loss_db` | 1.00 | 1.00 | 48 |
| Detuning | `tuning_cents` | 1.00 | 1.00 | 48 |
| Layer in another key | `roughness` | 1.00 | 1.00 | 48 |
| Layer in another key | `key_margin` (experimental) | 0.71 | 1.00 | 48 |
| Loose timing | `timing_jitter_ms` | 0.97 | 0.94 | 34 |
| Tempo drift | `tempo_variation_pct` | 1.00 | 0.92 | 33 |
| Shuffled segments | `beat_break_count` | 0.65 | 0.94 | 34 |

| Transition fault | Metric | Direction | Coverage | Cases |
|---|---|---|---|---|
| Beats 20-100 ms apart | `beat_alignment_error_ms` | 1.00 | 1.00 | 21 |
| Tempo 1-4 % apart | `tempo_mismatch_pct` | 1.00 | 1.00 | 21 |
| Phrase 4-8 beats off | `phrase_alignment_error_beats` (needs tracks) | 1.00 | 0.43 | 6 |
| Distant key | `harmonic_compatibility` | 1.00 | 1.00 | 27 |
| Two bass lines | `bass_overlap_pct` (needs tracks) | 0.78 | 1.00 | 9 |
| Two bass lines | `bass_buildup_db` | 0.89 | 1.00 | 9 |
| Level mismatch | `loudness_step_lu` | 1.00 | 1.00 | 27 |
| Hard cut | `changeover_s` (needs tracks) | 1.00 | 1.00 | 9 |
| Gap | `cutoff_db` | 1.00 | 1.00 | 27 |
| Gap | `energy_dip_lu` | 0.96 | 1.00 | 27 |

Median error against the known value: beat offset 0.6 ms from the mix alone (P90 1.2 ms), tempo
mismatch 0.003 percentage points, phrase offset 0.06 beats (9 cases).

False positives are 0 for most metrics; the highest is `timing_jitter_ms` with 0.08. Repeated runs give
identical values.

Weak spots:

- White noise is only separated from harmless changes at 10 dB SNR.
- One clipped decibel is detected in 62 % of clips, one repeated buffer in 75 %.
- After MP3 coding `flat_peaks_pct` does not react to 3 dB of clipping. At 6 dB it reacts in 75 % of
  clips, but the median change of 1.1 is below the warning limit of 2.
- Shuffled segments are cut at fixed times. When a join happens to land on a beat there is nothing to
  detect, but it still counts as a miss. Reported positions can be more than a second off.
- Without given times, `music-eval transition` rarely finds the exact transition. In nine synthetic
  mixes it never matched the range and in three it missed it completely.
- `bass_overlap_pct` did not react in 2 of 9 pairs (house into house, jazz into jazz);
  `bass_buildup_db` did not in one (ambient into ballad).
- One click is detected in 75 % of clips. A click that coincides with a drum attack can be counted as
  the attack. So can a hard splice from a quiet part to a loud one.
- Displayed tempo can be half or double the perceived one. Phrases are compared at the faster count.
- `phrase_alignment_error_beats` gives no value when phrase boundaries are unclear.
- The fallback `onset` beat backend can lock to the off-beat or to double tempo. Use `beats` for
  transitions.

### After MP3 and other lossy coding

Faults put into 15-second excerpts of 40 Music Arena tracks, then coded and decoded. The thresholds
were set on 40 other tracks. The three faults of a track are at least 1 s apart. Raw data: [lossy.json](results/lossy.json).

| Coding | 50 ms dropouts | Clicks | Clipping 6 dB | Clipping 3 dB | False alarms on the unchanged tracks: dropout / click / clipping |
|---|---|---|---|---|---|
| WAV | 120 / 120 | 113 / 120 | 40 / 40 | 39 / 40 | 0 / 2 / 0 |
| MP3 192 kb/s | 119 / 120 | 87 / 120 | 24 / 40 | 8 / 40 | 0 / 2 / 0 |
| MP3 128 kb/s | 118 / 120 | 27 / 120 | 24 / 40 | 6 / 40 | 0 / 1 / 1 |
| MP3 64 kb/s | 118 / 120 | 3 / 120 | 20 / 40 | 6 / 40 | 0 / 0 / 1 |
| AAC 128 kb/s | 118 / 120 | 18 / 120 | 23 / 40 | 6 / 40 | 0 / 1 / 0 |
| Opus 96 kb/s | 103 / 120 | 91 / 120 | 19 / 40 | 6 / 40 | 0 / 2 / 0 |

- After lossy coding clipping is reported for the whole file, without a position. A 6 dB limiter was
  not reported as clipping in any of the 40 tracks.
- The tracks were MP3 files before the test, so some of the false alarms can be real faults.

```bash
python examples/lossy.py tracks/ --skip 40 --count 40
```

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
MuQ-Eval unchanged, while TuneJury fell from 0.87 to 0.35 (one clip, raw data not published). LAION preferred a clipped clip to
the clean one. Do not use these models to find technical faults.

## Your own data

`manifest.jsonl`, one line per pair or per rated file:

```json
{"audio_a": "a.wav", "audio_b": "b.wav", "preference": "a", "genre": "house", "artist": "x", "track": "y"}
{"audio": "c.wav", "rating": 4.2, "genre": "jazz", "artist": "z", "track": "w"}
```

`--split test` keeps items that share an artist, track or audio file in the same split.
