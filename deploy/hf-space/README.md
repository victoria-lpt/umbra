---
title: umbra · TTV Companion Finder
emoji: 🪐
colorFrom: indigo
colorTo: purple
sdk: static
app_file: index.html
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

This demo shows two **precomputed analyses** in the real web UI: Kepler-88 (a confirmed
hidden planet) and Kepler-396 with Kepler + TESS transit times. Open them from **Demo** in
the left rail or from "Recent analyses".

## What this demo can't do

It is a static page; nothing is computed here.

- **Two-planet model.** The models look for one hidden companion. A poor or ambiguous fit
  can mean another planet; three-planet fits are outside the demo.
- Looking up other stars, uploading transit times, new searches, forecasts and moving the
  planets in the orrery explorer need the installed app.

Run it yourself: `pip install "umbra-ttv[all]"`, then `umbra ui`.

Code, method and results: [github.com/victoria-lpt/umbra](https://github.com/victoria-lpt/umbra)
