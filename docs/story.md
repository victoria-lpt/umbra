# Finding planets you can't see, from the timing of the ones you can

*December 2026 · TTV Companion Finder v0.2.0 · technical version: [Hugging Science blog](https://huggingface.co/blog/hugging-science/ttv-companion-finder)*

A transiting planet should cross its star like clockwork. When an unseen planet tugs on it, the transits come a few
minutes (sometimes hours) early or late. These *transit-timing variations* (TTVs) carry the mass and orbit of the
hidden planet, but turning them back into a planet is a messy inverse problem with several possible answers.

**TTV Companion Finder** is an open-source attempt at it, and you can now try it in the browser, with nothing to
install: **[huggingface.co/spaces/victoria-lpt/ttv-companion-finder](https://huggingface.co/spaces/victoria-lpt/ttv-companion-finder)**

![Start screen with the Kepler-88 and Kepler-396 examples](images/ui/start.webp)

## How it works

1. **A neural network proposes companions in seconds.** It is trained on simulated two-planet systems
   (simulation-based inference with the `sbi` library). Given a planet's measured transit times, it returns a
   distribution of possible hidden planets: mass, period, eccentricity.
2. **Physics checks the answer.** Every family of solutions the network proposes (2:1 resonance, 3:2, …) is refitted
   with an exact N-body simulation (TTVFast / REBOUND), and the result gets a plain verdict: *fits*, *ambiguous* or
   *poor fit*.
3. **It says when it is out of its depth.** The model has two planets. If the best two-planet fit leaves structure in
   the timing that bigger error bars can't explain, it warns that *another planet* is likely and that the masses shown
   may be wrong. The warning thresholds are calibrated on simulated systems, not set by hand.

More detail: [How it works](explanation/how-it-works.md) · [Verdicts and warnings](reference/verdicts.md).

## Kepler-88: the textbook case

Kepler-88 b's transits swing by about ±10 hours. The finder recovers the hidden planet as 212 Earth masses on a
22.27-day orbit; the published value is 214 Earth masses at 22.26 days.

![Kepler-88 result: orbit sketch, O − C timing strip and the verdict](images/ui/result.webp)

## Kepler-396: the hard one

Here both known planets transit, so they are fitted together, and two planets are not enough: the fit is poor and the
warning fires. The orbit view draws the possible third planet as faint dashed rings, because its orbit isn't settled.
The data allow about 144, 158 or 196 days.

![Kepler-396: joint fit of both planets, the extra-planet warning, and dashed candidate orbits for planet d](images/ui/kepler396.webp)

The candidates predict transit times that differ by hours, and NASA's TESS observes Kepler-396 again in September 2027,
so the question has a date. The predictions were published before the data exist, with a DOI:
[doi.org/10.5281/zenodo.25021272](https://doi.org/10.5281/zenodo.25021272). Details:
[Kepler-396 predictions](predictions/kepler396.md).

![Predicted transit times of Kepler-396 c and b for each candidate orbit of planet d, Dec 2026 to Sep 2027](images/predictions/kepler396_predictions.png)

## Try it, run it, break it

- **Demo** (precomputed examples): [huggingface.co/spaces/victoria-lpt/ttv-companion-finder](https://huggingface.co/spaces/victoria-lpt/ttv-companion-finder)
- **Full version** (analyse any Kepler/TESS planet, train your own models): `pip install "ttv-companion-finder[all] @ git+https://github.com/victoria-lpt/umbra"`, then
  `ttvcompanion ui`. See [Getting started](getting-started.md).
- **Code** (MIT): [github.com/victoria-lpt/umbra](https://github.com/victoria-lpt/umbra) · release v0.2.0:
  [doi.org/10.5281/zenodo.25058541](https://doi.org/10.5281/zenodo.25058541)

This is a side project and still a work in progress: the network models two planets, mass estimates in resonant
systems are broad, and the demo only shows precomputed examples
([Validation and limitations](validation.md)). Feedback, especially from people who work on TTVs or
simulation-based inference, is very welcome: [open an issue](https://github.com/victoria-lpt/umbra/issues).
