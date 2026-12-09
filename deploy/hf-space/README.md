---
title: umbra · TTV Companion Finder
emoji: 🪐
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Find hidden planets from transit-timing variations
tags:
  - astronomy
  - exoplanets
  - simulation-based-inference
---

# umbra: TTV Companion Finder (demo)

A transiting planet should cross its star like clockwork. When an unseen planet tugs on
it, the transits come early or late. umbra reads that timing pattern with a neural
posterior (amortized simulation-based inference) and then checks the answer with an exact
N-body fit.

Open one of the **precomputed examples** (Kepler-88, and Kepler-396 with Kepler + TESS
times) to see a finished analysis instantly, or upload your own transit-time table.

## Limits of this demo

This runs on a free, shared 2-vCPU machine, so it is deliberately limited:

- **Two-planet model.** The models look for one hidden companion. A "poor fit" can mean a
  third planet (as for Kepler-396); the demo does not fit three planets.
- **Three trained models only:** Kepler-88 b, planets with 42.5–45.7 d periods
  (e.g. Kepler-396 b), and a general 10–30 d model.
- **Time limits:** one search at a time for everyone, the physics check stops after
  10 minutes and uses 2 worker processes (a search usually takes 2–4 minutes).
- **Size limits:** up to 300 transits per upload, 5000 posterior samples, 100 forecast draws.
- **Not for heavy work:** no light-curve downloads, MCMC or nested sampling. Your analysis
  lives in your browser tab and is not saved.

For full runs, install it: `pip install "umbra-ttv[all]"` and `umbra ui`.

Code, method and results: [github.com/victoria-lpt/umbra](https://github.com/victoria-lpt/umbra) · this Space: [huggingface.co/spaces/victoria-lpt/umbra](https://huggingface.co/spaces/victoria-lpt/umbra)
