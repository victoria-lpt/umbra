---
title: TTV Companion Finder
emoji: 🪐
colorFrom: indigo
colorTo: purple
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Find hidden planets from transit-timing variations
thumbnail: https://huggingface.co/spaces/victoria-lpt/ttv-companion-finder/resolve/main/thumbnail.png
tags:
  - astronomy
  - astrophysics
  - exoplanets
  - physics
  - science
  - transit-timing-variations
  - kepler
  - tess
  - n-body
  - simulation-based-inference
  - bayesian-inference
  - sbi
  - pytorch
  - visualization
---

# TTV Companion Finder (demo)

A transiting planet should cross its star like clockwork. When an unseen planet tugs on
it, the transits come early or late. TTV Companion Finder reads that timing pattern with a neural
posterior (amortized simulation-based inference) and then checks the answer with an exact
N-body fit.

This demo shows two **precomputed analyses** in the real web UI. Open them from **Demo** in
the left rail or from "Recent analyses".

- **Kepler-88:** one hidden planet that explains every transit of Kepler-88 b.
- **Kepler-396:** both planets transit, so the finder fits the Kepler + TESS times of b and c
  together. Planet c's TESS transits come hours later than the two-planet model allows, so the
  page warns that **another planet is likely**. Fitting b's times alone would miss this.

## What this demo can't do

It is a static page; nothing is computed here.

- **Two-planet model.** The models look for one companion. A poor or ambiguous fit, or the
  "another planet" warning, can mean a third planet; three-planet fits are outside the demo.
- Looking up other stars, uploading transit times, new searches, forecasts and moving the
  planets in the orrery explorer need the installed app.

## How this contributes to AI for science

- **Fast ML, checked by physics.** A neural posterior proposes hidden planets in seconds; every answer is then
  refitted with an exact N-body simulation (TTVFast / REBOUND) and given a plain verdict. The network is a fast
  guide, the physics has the last word.
- **Honest about its limits.** When two planets can't explain the timing, it says so ("another planet is likely"),
  with thresholds calibrated on simulated systems rather than set by hand.
- **Falsifiable.** For Kepler-396 the candidate orbits (~144, ~158, ~196 days) predict different transit times;
  the predictions were archived before NASA's TESS observes the star again in September 2027
  ([doi.org/10.5281/zenodo.25021272](https://doi.org/10.5281/zenodo.25021272)).
- **Open.** MIT-licensed code, trained models reproducible from the repo, documented data formats.

## Run it yourself

`pip install "ttv-companion-finder[all] @ git+https://github.com/victoria-lpt/umbra"`, then `ttvcompanion ui` (analyse any Kepler/TESS planet, train your own models).

- Code: [github.com/victoria-lpt/umbra](https://github.com/victoria-lpt/umbra)
- Docs: [victoria-lpt.github.io/umbra](https://victoria-lpt.github.io/umbra/) ·
  short story: [Finding planets you can't see](https://victoria-lpt.github.io/umbra/story/)
- Technical write-up (ML method, calibration, validation): [Hugging Science article](https://huggingface.co/blog/hugging-science/ttv-companion-finder)
- Cite: v0.2.0, [doi.org/10.5281/zenodo.25058541](https://doi.org/10.5281/zenodo.25058541)

## Feedback welcome

This is an independent side project and a work in progress. Reviews of the method, the UI or the docs are very
welcome: open a [GitHub issue](https://github.com/victoria-lpt/umbra/issues) or use this Space's Community tab.
