# Checking transitions

Give the mix and the time of the transition:

```bash
music-eval transition mix.wav --start 30 --end 60 --profile club_mix
```

Always give the times. Without them autotaste looks for the place itself and prints it, but the search
is weak: on nine synthetic mixes it never found the exact range and three times pointed to a different
place.

## With both source tracks

Some faults can be measured only when each track is available on its own:

```bash
music-eval transition mix.wav --start 30 --end 60 --profile club_mix \
  --track-a a.wav --a-at 0:0 \
  --track-b b.wav --b-at 30:0
```

`--b-at 30:0` means that second 0 of track B plays at second 30 of the mix. Add a third number if the
track was sped up: `30:0:1.02` plays it 2 % faster. A wrong position gives wrong results, so a track
that does not fit the mix is reported as `reference_mismatch`.

| | Mix alone | With both tracks |
|---|---|---|
| Beat offset, tempo, key, loudness, holes and cuts | yes | yes |
| Two basslines at once | only the level rise (`bass_buildup_db`) | yes |
| Phrase alignment | no | yes, if both tracks have clear phrases |
| How long both tracks play, how fast one replaces the other | no | yes |

## Reading the numbers

| Metric | Clean mix | Look closer when | You hear |
|---|---|---|---|
| `beat_alignment_error_ms` | 0-3 | above 30 | Double kicks |
| `tempo_mismatch_pct` | 0 | above 0.5 | Beats drifting apart |
| `phrase_alignment_error_beats` | 0 | above 1 | The new track starts in the middle of a phrase |
| `bass_overlap_pct` | 0-25 | above 30 | Muddy low end |
| `energy_dip_lu` | about 1 | above 4 | A sudden loss of energy |
| `cutoff_db` | 3-6 | above 15 | A hole or a sudden cut |
| `loudness_step_lu` | -1 to 1 | your choice | The new track is louder (+) or quieter (-) |
| `harmonic_compatibility` | 1 in the same key | your choice | Lower means more distant keys |

*Clean mix* comes from synthetic house and rock at 124 BPM. The limits are those of the `club_mix`
profile. They are starting values, not calibrated ones.

Pictures of these faults: [What it catches](examples.md#in-a-dj-transition).

## What it cannot tell

- **If the two tracks fit together.** Mood, vocals and surprise are not measured. A transition can pass
  every check and still be a bad idea.
- **If a cut was intended.** A hard cut on the beat is a valid technique.
- **Music without a steady beat.** Beat and phrase metrics give no value.

To compare two versions of a transition by ear, use a [blind test](testing.md#blind-listening-test).

## From Python

```python
from autotaste import Audio, Context, Engine, Placement

ctx = Context(
    transition=(30, 60),
    track_a=Placement(Audio.load("a.wav")),
    track_b=Placement(Audio.load("b.wav"), mix_time=30),
)
report = Engine(["transition"]).analyze("mix.wav", "transition", ctx)
for f in report.findings:
    print(f.start, f.end, f.message)
```

A version that makes its own test tracks: [examples/transition.py](../examples/transition.py).
