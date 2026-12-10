# TTV Companion Finder

[![PyPI](https://img.shields.io/pypi/v/umbra-ttv)](https://pypi.org/project/umbra-ttv/)
[![Python](https://img.shields.io/pypi/pyversions/umbra-ttv)](https://pypi.org/project/umbra-ttv/)
[![CI](https://github.com/victoria-lpt/umbra/actions/workflows/ci.yml/badge.svg)](https://github.com/victoria-lpt/umbra/actions/workflows/ci.yml)
[![Docs](https://github.com/victoria-lpt/umbra/actions/workflows/docs.yml/badge.svg)](https://victoria-lpt.github.io/umbra/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/victoria-lpt/umbra/blob/main/LICENSE)

**Find a hidden planet from the transit timing variations of one you can see.**

Given the mid-transit times of one planet, TTV Companion Finder works out which
non-transiting companion could cause the observed O − C, and says how far the data can
be trusted. A neural posterior trained on N-body simulations proposes companions in
seconds; an exact N-body refit then gives the verdict: **confirmed**, **ambiguous** or
**poor fit**. It runs as a local web app or from the command line (Python package
`ttv-companion-finder`, command `ttvcompanion`).

**Documentation: [victoria-lpt.github.io/umbra](https://victoria-lpt.github.io/umbra/)** ·
**Try it in the browser: [demo on Hugging Face](https://huggingface.co/spaces/victoria-lpt/ttv-companion-finder)** ·
[technical write-up on the Hugging Science blog](https://huggingface.co/blog/hugging-science/ttv-companion-finder)

![Kepler-88: inferred system, O − C with the best-fit model, and the verdict](https://raw.githubusercontent.com/victoria-lpt/umbra/main/docs/images/ui/result.webp)

It works best with dozens of timed transits and a companion near a mean-motion
resonance. It models two planets (coplanar, edge-on), flags systems that need a third,
and does not fit transit shapes (no photodynamical modelling). See
[when to use it](https://victoria-lpt.github.io/umbra/#when-to-use-it-and-when-not).

## Install

Python 3.11–3.13. Earlier versions were published on PyPI as `umbra-ttv`; the
old command name `umbra` still works as an alias.

```bash
pip install "ttv-companion-finder[all]"     # add --extra-index-url https://download.pytorch.org/whl/cpu for CPU-only torch
```

## Quickstart

```bash
ttvcompanion ui          # web app at http://localhost:8501; choose "Load the Kepler-88 example"
```

From the command line, train and validate a model once, then infer:

```bash
ttvcompanion simulate --n 2000 && ttvcompanion train data/simulations/sims_2000_seed42.npz
ttvcompanion simulate --n 300 --seed 1001 && ttvcompanion validate models/posterior.pt data/simulations/sims_300_seed1001.npz
ttvcompanion infer models/posterior.pt examples/data/kepler88b.ecsv --report report.json
```

Next: the [Kepler-88 tutorial](https://victoria-lpt.github.io/umbra/tutorials/kepler88/),
[analysing your own planet](https://victoria-lpt.github.io/umbra/how-to/analyse-your-planet/)
and the [file format](https://victoria-lpt.github.io/umbra/reference/file-formats/).

## How it works

1. **Neural posterior estimation** (`sbi`), trained on REBOUND/TTVFast N-body
   simulations, maps transit times to companion parameters in seconds. Every model must
   pass a calibration test on held-out simulations before use.
2. **Exact N-body refit** of each period-ratio family the network proposes; Δχ² decides
   between them.
3. **Extra-planet check**: structure left in the residuals triggers "another planet is
   likely".

Details: [how it works](https://victoria-lpt.github.io/umbra/explanation/how-it-works/) ·
[architecture](https://victoria-lpt.github.io/umbra/architecture/) ·
[research log](https://victoria-lpt.github.io/umbra/research-log/).

## Validation on real data

| System | What goes in | Outcome |
|---|---|---|
| Kepler-88 | 122 Kepler transit times of planet b | **Confirmed**: 211.9 ± 1.8 M⊕ at 22.2668 ± 0.0013 d (published Kepler-88 c: 214.1 M⊕, 22.2649 d) |
| Kepler-396 | Kepler + TESS times of planets b and c | **Poor fit** with two planets and the warning that another planet is likely; a third planet d fits |
| 84 Kepler TTV planets | Holczer et al. (2016) times, P = 10–30 d | 5 confirmed, 78 ambiguous, 1 poor fit; the known neighbour's family is never excluded |

**Open prediction:** Kepler-396's candidate third planets predict transits of planet c
hours apart, published before TESS observes them in July–September 2027:
[Kepler-396 predictions](https://victoria-lpt.github.io/umbra/predictions/kepler396/).
Tests and limitations: [validation](https://victoria-lpt.github.io/umbra/validation/).

## Links

- Documentation: [victoria-lpt.github.io/umbra](https://victoria-lpt.github.io/umbra/)
- Demo: [Hugging Face Space](https://huggingface.co/spaces/victoria-lpt/ttv-companion-finder)
- Article: [Hugging Science blog](https://huggingface.co/blog/hugging-science/ttv-companion-finder)
- Software DOI (v0.2.0): [10.5281/zenodo.25058541](https://doi.org/10.5281/zenodo.25058541)
- Kepler-396 predictions DOI: [10.5281/zenodo.25021272](https://doi.org/10.5281/zenodo.25021272)

## Citing

Use GitHub's **Cite this repository** button (from `CITATION.cff`), or see
[citing](https://victoria-lpt.github.io/umbra/about/citing/).

## Contributing

Issues and pull requests are welcome; see
[contributing](https://victoria-lpt.github.io/umbra/about/contributing/) for the
development setup and checks.

## License and acknowledgments

MIT, see [LICENSE](https://github.com/victoria-lpt/umbra/blob/main/LICENSE). Built on
[sbi](https://github.com/sbi-dev/sbi), [REBOUND](https://github.com/hannorein/rebound),
[TTVFast](https://github.com/kdeck/TTVFast), [lightkurve](https://github.com/lightkurve/lightkurve)
and [astropy](https://www.astropy.org/). Data: Holczer et al. (2016) via VizieR, MAST
(Kepler, TESS) and the NASA Exoplanet Archive.
