# Contributing

Bug reports, questions and pull requests are welcome.

- **Issues and questions:** [GitHub issues](https://github.com/victoria-lpt/umbra/issues).
  For a wrong or surprising result, attach the transit-time ECSV and the JSON report.
- **Pull requests:** branch from `main` and open a PR; CI must pass.

## Development setup

```bash
git clone https://github.com/victoria-lpt/umbra && cd umbra
uv sync --extra dev --extra ml --extra data --extra plots --extra fast --extra ui
uv run pre-commit install
```

## Checks

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest -m "not slow and not ml and not network and not ui"   # fast tests, as in CI
uv run pytest -m "ml or slow or ui"                                  # the rest
```

## Docs

The site is built with MkDocs Material from `docs/` and `mkdocs.yml`:

```bash
pip install -r docs/requirements.txt
mkdocs serve
```

It is published to GitHub Pages from `main` by `.github/workflows/docs.yml`.

## Demo on Hugging Face

The browser demo is a static Space built from `deploy/hf-space/`:
`uv run python deploy/hf-space/build.py --out <folder>`, then
`hf upload victoria-lpt/ttv-companion-finder <folder> . --repo-type space`.

## Code layout

See [Architecture](../architecture.md). The import package is `ttvcompanion` (`ttvcompanion/`).
