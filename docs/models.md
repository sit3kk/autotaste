# Models and licences

The package is Apache-2.0. It contains no weights. Models are downloaded on first use at a pinned
revision to `~/.cache/huggingface` (SongEval: `~/.cache/autotaste`). Check the licence before
commercial use.

| Evaluator | Extra | Input | Weights licence | CPU time for 32 s |
|---|---|---|---|---|
| `tunejury` ([paper](https://arxiv.org/abs/2606.17006), [weights](https://huggingface.co/TuneJury/tunejury)) | `tunejury` | mono at the file rate, up to 4 windows of 30 s | Apache-2.0 for the CLAP2 heads used here | 1 s |
| `laion_aesthetics` ([weights](https://huggingface.co/laion/music-aesthetics)) | `laion` | 16 kHz mono, 30 s | CC-BY-NC-SA-4.0 | 1.4 s |
| `audiobox` ([paper](https://arxiv.org/abs/2502.05139), [weights](https://huggingface.co/facebook/audiobox-aesthetics)) | `audiobox` | 16 kHz mono, 10 s windows | CC-BY-4.0 | not measured |
| `muq_eval` ([paper](https://arxiv.org/abs/2603.22677), [weights](https://huggingface.co/zhudi2825/MuQ-Eval-A1)) | `muq` | 24 kHz mono, 10 s windows | MIT head, CC-BY-NC-4.0 encoder | 7-15 s, 3 GB RAM |
| `songeval` ([paper](https://arxiv.org/abs/2505.10793), [code](https://github.com/ASLP-lab/SongEval)) | `muq` | 24 kHz mono | CC-BY-NC-SA-4.0, CC-BY-NC-4.0 encoder | 10 s, 4.5 GB RAM |
| `beat_this` backend ([code](https://github.com/CPJKU/beat_this)) | `beats` | 22.05 kHz mono | MIT | |
| `critique` | none | 16 kHz mono | depends on the served model | |

Times are single measurements on 4 shared CPU cores. They and the comparison below have no raw data
in this repository.

Checked against the authors' code on the same clip:

| Model | Authors' code | Adapter |
|---|---|---|
| TuneJury small | 0.865683 | 0.865683 |
| TuneJury large | 0.791149 | 0.791149 |
| MuQ-Eval | 4.01515 | 4.01518 |
| SongEval | | within 1e-4 |

`laion_aesthetics` has not been compared with a reference implementation. `audiobox` calls the
authors' package. CUDA and Apple MPS are selected when available but have not been tested.
There is no MLX backend.

The primary TuneJury checkpoint is CC-BY-NC-4.0 and is not used.
