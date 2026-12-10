# TTV Companion Finder

**Find a hidden planet from the transit timing variations of one you can see.**

A transiting planet should cross its star like clockwork. When an unseen planet tugs on
it, the transits come early or late. Given the mid-transit times of one planet,
TTV Companion Finder works out which non-transiting companion could cause the observed
O − C (observed minus calculated transit time), and says how far the data can be trusted.

It is a Python package (`ttv-companion-finder` on PyPI, command `ttvcompanion`) with a local web app and a
command line.

[Get started](getting-started.md){ .md-button .md-button--primary }
[Web app tour](tutorials/web-app.md){ .md-button }
[Code on GitHub](https://github.com/victoria-lpt/umbra){ .md-button }

![Kepler-88: inferred system, O − C with the best-fit model, and the verdict](images/ui/result.webp)

*Kepler-88 from 122 Kepler transit times alone (Holczer et al. 2016). The yellow curve
is the exact N-body best fit; the right-hand panel cross-checks it against the published
companion.*

## Who it is for

- **Astronomers and observers** with transit times of a planet showing TTVs (Kepler,
  TESS or ground-based) who want to know what companion could cause them, which
  solutions the data rule out, and when to observe next.
- **Students and newcomers to TTVs** who want to see how a hidden planet shapes transit
  timing: the web app's orrery explorer moves a companion and recomputes the exact
  N-body TTVs live.
- **Methods researchers** interested in simulation-based inference checked against an
  exact likelihood, with calibration tests and a full [research log](research-log.md).

## When to use it, and when not

**Good fit:**

- One planet transits, with **dozens or more** timed transits and TTVs well above the
  timing errors.
- The companion is likely **near a mean-motion resonance** (period ratio 1.1–5), where
  TTVs are strongest.
- Both planets transit: they can be fitted **jointly**.

**Not the right tool:**

- Few transits or TTVs buried in noise: the answer will be *ambiguous* (TESS-only timing
  is usually too noisy so far).
- Strongly mutually inclined systems, or systems that need transit shapes and durations
  fitted together with timing (photodynamical modelling).
- Three or more interacting planets: the network models two. Multi-planet systems are
  flagged (*poor fit*, "another planet is likely"), and exact fits can add a third.

## How it works

1. **A neural posterior** (neural posterior estimation, trained on N-body simulations)
   proposes companions in seconds.
2. **An exact N-body refit** of each period-ratio family gives the verdict:
   **confirmed**, **ambiguous** or **poor fit**.
3. **An extra-planet check** warns when the residuals still hold structure that a
   two-planet model cannot explain.

More in [How it works](explanation/how-it-works.md).

## Results on real data

| System | What goes in | Outcome |
|---|---|---|
| Kepler-88 | 122 Kepler transit times of planet b | **Confirmed**: 211.9 ± 1.8 M⊕ at 22.2668 ± 0.0013 d (published: 214.1 M⊕, 22.2649 d) |
| Kepler-396 | Kepler + TESS times of planets b and c | **Poor fit** with two planets, and the warning that another planet is likely; a third planet d fits |
| 84 Kepler TTV planets | Holczer times, P = 10–30 d | 5 confirmed, 78 ambiguous, 1 poor fit; the known neighbour's family is never excluded |

See [Validation and limitations](validation.md) for the tests behind these numbers.

!!! tip "Open prediction: Kepler-396"
    The three candidate periods for a third planet d predict transits of Kepler-396 c
    hours apart. The times were published on 9 December 2026, before TESS observes them
    in July–September 2027: [Kepler-396 predictions](predictions/kepler396.md).
