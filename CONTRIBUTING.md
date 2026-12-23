# Contributing

```bash
pip install -e '.[dev,parquet]'
ruff check src tests examples && ruff format --check src tests examples
pytest -n auto
```

`pytest -m models` runs the pretrained models. It needs the `models` extra and downloads several GB.

- A new metric needs a unit test and a mutation that moves it. Include the
  `music-eval validate-evaluators` output in the pull request.
- A new model adapter needs a pinned revision, an entry in `docs/models.md` with its licence, and a
  comparison with the authors' code on the same file.
- `docs/examples.md`, `docs/metrics.md`, `docs/audio` and the figures in `docs/img` are generated.
  After changing a metric run `python examples/gallery.py`.
- Do not commit audio, weights or datasets. The only exception is the synthetic audio in `docs/audio`.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org).
