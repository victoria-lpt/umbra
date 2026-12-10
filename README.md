# TTV Companion Finder

**Infer an unseen planet from the transit timing variations of one you can see.**

Given mid-transit times of a single planet, the finder asks which non-transiting
companion could produce the observed O − C. Neural posterior estimation (NPE),
trained on N-body simulations, proposes companions in seconds. An exact N-body
χ² refit of each period-ratio family then gives the verdict: **confirmed**,
**ambiguous** or **poor fit**.

![Kepler-88: inferred system, O − C with the best-fit model, and the verdict](https://raw.githubusercontent.com/victoria-lpt/umbra/main/docs/images/ui/result.webp)

*Kepler-88 from 122 Kepler transit times alone (Holczer et al. 2016). The yellow
curve is the exact N-body best fit; the right-hand panel cross-checks it against the
published companion.*

## Result on real data: Kepler-88 c

The companion prior spans 0.3–1000 M⊕ and period ratios 1.2–3.5. Only the transit
times of Kepler-88 b go in.

|  | This work (MCMC from the best fit) | Published (Kepler-88 c) |
|---|---|---|
| Mass | 211.9 ± 1.8 M⊕ | 214.1 M⊕ |
| Period (osculating, at the start of the Kepler data) | 22.2668 ± 0.0013 d | 22.2649 d |
| Eccentricity | 0.0581 ± 0.0004 | 0.0572 |
| Fit | χ² = 99.8 for 122 transits (≈114 expected), p = 0.83 | |
| Other families | 3:1 worse by Δχ² = 1,363; 5:2 and others by > 3 × 10⁴ | |

After the best fit, the residuals show no significant periodicity (Lomb–Scargle
false-alarm probability 0.65). The only rise is towards P ≳ 1000 d, as expected from
Kepler-88 d (P ≈ 1403 d, found later by radial velocities). Details,
including why published period *ratios* differ by definition, are in the
[research log](https://github.com/victoria-lpt/umbra/blob/main/docs/research-log.md).

## How reliable is it?

| Test | Outcome |
|---|---|
| Two N-body backends (REBOUND, TTVFast) | Agree to 10⁻⁴ s; match the analytic near-resonant TTV formula to ~10% |
| 168 injected companions | When the verdict is **confirmed** it is right 9 times in 11; many strong signals stay **ambiguous** |
| 84 Kepler TTV planets (Holczer, P = 10–30 d) | 5 confirmed, 78 ambiguous, 1 poor fit; the true neighbour's family is never excluded |
| Kepler-396, Kepler-51 | **Poor fit**, correctly: two-planet models cannot explain them (a third planet fits Kepler-396, research log §20) |
| TESS-only timing | Too noisy so far |

**Open prediction:** for Kepler-396, the three candidate periods for planet d predict
transits of c hours apart. The times were published on 9 December 2026, before TESS
observes them in July–September 2027: [Kepler-396 predictions](https://github.com/victoria-lpt/umbra/blob/main/docs/predictions/kepler396.md).

Most real systems come out **ambiguous**. That is the honest answer when the timing
data allow several companions (e.g. the mass–eccentricity degeneracy near resonance).

## Install

Python 3.11–3.13. Published on PyPI as `umbra-ttv`; the command and import are `umbra`.

```bash
pip install "umbra-ttv[all]"     # add --extra-index-url https://download.pytorch.org/whl/cpu for CPU-only torch
```

From source:

```bash
git clone https://github.com/victoria-lpt/umbra && cd umbra
uv sync --extra dev --extra ml --extra data --extra plots --extra fast --extra ui
# optional: add --extra nested for nested sampling (examples/nested_joint.py)
```

## Use it

**Web app.** Run `uv run umbra ui` (opens http://localhost:8501) and choose
*Load the Kepler-88 example*. The steps on the left are:

1. **Star:** NASA Exoplanet Archive lookup.
2. **Transits:** load an ECSV, or measure mid-times from Kepler/TESS light curves via MAST.
3. **Search:** run the network and the physics check.
4. **Export:** ECSV, the JSON report and a LaTeX table.

Drag the timing strip to see where the companion was at each transit. Switch to
residuals (data − model, in σ), or hover a point for its values. Opening a step's
panel moves the view aside instead of covering it.

| Report | Orrery explorer |
|---|---|
| ![Network posterior, residual periodogram and forecast](https://raw.githubusercontent.com/victoria-lpt/umbra/main/docs/images/ui/report.webp) | ![Move a companion and watch the exact N-body TTVs change](https://raw.githubusercontent.com/victoria-lpt/umbra/main/docs/images/ui/explore.webp) |
| Network posterior with the N-body best fit (×), Lomb–Scargle periodogram of the residuals with false-alarm levels, posterior-predictive O − C | Sliders for the companion's mass, period ratio, e, ω and phase. Transit times are exact N-body (TTVFast); TTV amplitude, nearest resonance and super-period update live |

**Command line.** A model must first be trained for your period range (the default
config covers 3–60 d), then validated on held-out simulations:

```bash
umbra simulate --n 2000 && umbra train data/simulations/sims_2000_seed42.npz
umbra simulate --n 300 --seed 1001 && umbra validate models/posterior.pt data/simulations/sims_300_seed1001.npz
umbra infer models/posterior.pt examples/data/kepler88b.ecsv --report report.json
```

`umbra infer` refuses models that failed calibration. Add `--jitter` if the quoted
timing errors may be underestimated, and `--companion-times` if the companion also transits.

**Your data.** Supply one ECSV per planet with columns `epoch`, `time_bjd_tdb` [d],
`sigma` [min] and `mission`, plus `stellar_mass_msun` in the metadata
([example](https://github.com/victoria-lpt/umbra/blob/main/examples/data/kepler88b.ecsv)). `umbra measure` produces this from light curves.

## Verdicts

| Verdict | Criterion | Reading |
|---|---|---|
| **confirmed** | One period-ratio family fits; all others worse by Δχ² > 25 | Quote the companion; get error bars with `examples/mcmc_from_check.py` |
| **ambiguous** | Several families fit comparably | The timing data alone cannot decide |
| **poor fit** | Even the best two-planet fit misses the data | Likely a third body, or underestimated errors (try `--jitter`) |

**Another planet?** Every verdict also comes with a warning level: *likely*, *possible*
or none. After the best two-planet fit, the finder inflates the error bars until a typical
transit fits, then asks whether what is left is still ordered in time (a periodic
pattern, or a block of transits that drift away). Optimistic error bars leave white
noise; a planet the model lacks leaves structure. On 136 simulated two-planet systems
with S/N < 30 it never fired; it warns on Kepler-396 with both planets' Kepler + TESS
times and stays quiet on Kepler-88. It is conservative: it flags only planets whose pull
is clearly visible in the residuals, and for very strong signals it can also mean the
search missed the right two-planet orbit
([research log §24](https://github.com/victoria-lpt/umbra/blob/main/docs/research-log.md#24-warning-another-planet-is-likely)).

## Assumptions

- Two planets, coplanar and edge-on. The transiting planet's mass (and, in some
  configs, eccentricity) are fitted nuisance parameters; its phase and mean period are
  matched to the data.
- The network does not model additional bodies: multi-planet systems tend to give
  *poor fit*, and the extra-planet warning flags those whose residuals show it. Exact-likelihood fits can add a non-transiting third planet with the
  optional `prior.third_planet` block (see `configs/kepler396_three_planet.yaml` and
  [research log §20](https://github.com/victoria-lpt/umbra/blob/main/docs/research-log.md)).
- Each model is valid only inside its training prior (transiting period, stellar mass,
  number of transits); the app shows which models cover a given star.
- Transit mid-times use a trapezoid model; fine for timing, not for depths.
- For very strong TTVs (hours), the optimiser can miss a solution that fits.

Design notes: [architecture](https://github.com/victoria-lpt/umbra/blob/main/docs/architecture.md) · full analysis: [research log](https://github.com/victoria-lpt/umbra/blob/main/docs/research-log.md).

## License

MIT, see [LICENSE](https://github.com/victoria-lpt/umbra/blob/main/LICENSE).
