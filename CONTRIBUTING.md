# Contributing

```bash
git config core.hooksPath .githooks
pip install -e '.[dev,parquet]'
ruff check src tests examples && ruff format --check src tests examples
pytest -n auto
```

`pytest -m models` runs the pretrained models. It needs the `models` extra and downloads several GB.

The hooks refuse commits, merge commits and pushes to `main` and run ruff before each commit. They
work only on branches that contain `.githooks`.

- Changes go through a pull request, one topic each. Open an issue first for a large one.
- A bug fix needs a test that fails without it.
- A new metric needs a unit test and a mutation that moves it. Include the
  `music-eval validate-evaluators` output in the pull request.
- A new model adapter needs a pinned revision, an entry in `docs/models.md` with its licence, and a
  comparison with the authors' code on the same file.
- `docs/examples.md`, `docs/metrics.md`, `docs/audio` and the figures in `docs/img` are generated.
  After changing a metric run `python examples/gallery.py`. It needs the `beats` extra: without it
  the beat examples give other numbers.
- Do not commit audio, weights or datasets. The only exception is the synthetic audio in `docs/audio`.
- A change a user notices adds a line to `CHANGELOG.md`.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org).

## AI-assisted contributions

Welcome, under the same rules. You are the author: read and understand the change, run the tests, and answer the review yourself. Notes for the agent are in [AGENTS.md](AGENTS.md).

## Licence

Contributions are licensed under Apache-2.0, like the rest of the project.
