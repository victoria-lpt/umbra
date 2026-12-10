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

Run it yourself: `pip install "umbra-ttv[all]"`, then `umbra ui`.

Code, method and results: [github.com/victoria-lpt/umbra](https://github.com/victoria-lpt/umbra)
