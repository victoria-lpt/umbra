# Getting started

## Install

Python 3.11–3.13. The package is `ttv-companion-finder`; the command and the import are
both `ttvcompanion`. It is not on PyPI under this name yet, so install it from GitHub:

```bash
pip install "ttv-companion-finder[all] @ git+https://github.com/victoria-lpt/umbra"
```

The last PyPI release, `umbra-ttv` 0.2.0, uses the old command name `umbra`, which still
works as an alias.

For a CPU-only PyTorch, add `--extra-index-url https://download.pytorch.org/whl/cpu`.

The extras can also be installed one by one:

| Extra | Adds |
|---|---|
| `ml` | PyTorch and `sbi`: training and running the neural posterior |
| `data` | `lightkurve` and `astroquery`: NASA Exoplanet Archive lookups and MAST light curves |
| `plots` | matplotlib figures |
| `ui` | the local web app (FastAPI + uvicorn) |
| `fast` | the TTVFast N-body backend |
| `all` | all of the above |

Check the install with `ttvcompanion --version`.

### From source

```bash
git clone https://github.com/victoria-lpt/umbra && cd umbra
uv sync --extra dev --extra ml --extra data --extra plots --extra fast --extra ui
```

Add `--extra nested` for nested sampling (`examples/nested_joint.py`).

## Quickstart: web app

```bash
ttvcompanion ui
```

This opens <http://localhost:8501>. Choose **Load the Kepler-88 example** to see a full
analysis. The [web app tour](tutorials/web-app.md) walks through the screens.

!!! note "No install needed to look around"
    A static demo with two precomputed analyses (Kepler-88 and Kepler-396) runs in the
    browser on [Hugging Face Spaces](https://huggingface.co/spaces/victoria-lpt/ttv-companion-finder).

## Quickstart: command line

A model is trained once for a range of systems (the default config covers transiting
periods of 3–60 d), then validated on held-out simulations. `ttvcompanion infer` refuses models
that failed calibration.

```bash
ttvcompanion simulate --n 2000
ttvcompanion train data/simulations/sims_2000_seed42.npz
ttvcompanion simulate --n 300 --seed 1001
ttvcompanion validate models/posterior.pt data/simulations/sims_300_seed1001.npz
ttvcompanion infer models/posterior.pt examples/data/kepler88b.ecsv --report report.json
```

A 2,000-system model is only a smoke test. For real results, follow the
[Kepler-88 tutorial](tutorials/kepler88.md) or
[train a model for your systems](how-to/train-a-model.md).

## Next steps

- [Analyse your own planet](how-to/analyse-your-planet.md)
- [Command-line reference](reference/cli.md) and [file formats](reference/file-formats.md)
- [Verdicts and warnings](reference/verdicts.md): how to read the result
- [Validation and limitations](validation.md)
