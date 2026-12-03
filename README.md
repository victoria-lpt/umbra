# Umbra

**Find hidden planets from the timing of the ones you can see.**

A planet that never crosses its star can still pull on one that does, so those
transits arrive minutes or hours early or late (transit timing variations, TTVs).
Umbra takes a list of measured transit times and asks: *what hidden companion could
cause this?* A neural network trained on simulated planetary systems proposes answers
in seconds; an exact N-body fit then checks them and gives a plain verdict.

- **Input:** transit times of one planet (Kepler, TESS or your own), or light curves to
  measure them from.
- **Output:** the companion's likely period ratio, mass and orbit, with uncertainties, and
  a verdict: **confirmed**, **ambiguous** or **poor fit**.
- **Ways to use it:** a command line (`umbra`), a Python library, and a web UI.

![Kepler-88 b transit timing variations](docs/images/kepler88_oc.png)

## Does it work?

Honest summary. Details and the commands to reproduce each line are in the
[research log](docs/research-log.md).

| Test | Result |
|---|---|
| **Kepler-88** (the classic hidden planet) | ✅ Recovers Kepler-88 c from Kepler timing alone: 2:1 confirmed, period within 1.5σ of the published value ([§3](docs/research-log.md#3-result-the-hidden-planet), [§10](docs/research-log.md#10-mcmc-error-bars-for-kepler-88-c), [§15](docs/research-log.md#15-which-period-kepler-88-c)) |
| **Simulators** | ✅ The two N-body engines agree to 0.0001 s and match the analytic TTV formula to ~10% near resonance ([§17](docs/research-log.md#17-trusting-the-simulator-the-analytic-ttv-formula)) |
| **Simulated test catalog** (168 planted companions) | ⚠️ "Confirmed" is right 9 times in 11, but only 10 of 52 strong signals get confirmed; the search misses some very strong ones ([§18](docs/research-log.md#18-simulated-test-catalog-scoring-umbra-where-the-answer-is-known)) |
| **84 real Kepler TTV planets** (Holczer catalog, 10–30 d) | ⚠️ 5 confirmed, 78 ambiguous, 1 poor fit. Safe (never rules out a real neighbour's family) but not yet better than guessing 2:1 ([§16](docs/research-log.md#16-catalog-run-84-holczer-ttv-planets-with-periods-of-1030-d)) |
| **Kepler-396, Kepler-51** (multi-planet systems) | ❌ Poor fit, correctly: a two-planet model cannot explain them ([§12–14](docs/research-log.md#12-benchmarks-kepler-396-and-kepler-51)) |
| **TESS-only data** | ❌ Too noisy for this so far ([§8](docs/research-log.md#8-tess-honest-negative-result)) |

**In short:** when umbra says *confirmed*, it is usually right. Most real systems come
out *ambiguous*, which is the honest answer when the data allow several companions.

## Install

umbra is a normal Python package (Python 3.11–3.13), published on PyPI as
**`umbra-ttv`** (the name `umbra` was taken). The command and the import are
still `umbra`:

```bash
pip install "umbra-ttv[all]"
umbra --version
```

`[all]` brings the neural network (torch, sbi), archive access, plots, the web
UI and the fast TTVFast simulator. Plain `pip install umbra-ttv` is just the
physics core: simulator, transit-time fitting and the exact-likelihood check,
which installs in seconds. pip installs the CUDA build of torch by default
(several GB); on a machine without a GPU, add
`--extra-index-url https://download.pytorch.org/whl/cpu` to get the 750 MB CPU
build instead. Commands write `data/` and `models/` in the current folder and fall
back to a built-in default config when there is no `configs/default.yaml`.

The latest unreleased version installs straight from GitHub:
`pip install "umbra-ttv[all] @ git+https://github.com/victoria-lpt/umbra"`.


## Quick start

Umbra needs a trained model for your planet's period range. Pretrained models are not
published yet, so the first step is to train one. From a source checkout:

```bash
git clone https://github.com/victoria-lpt/umbra && cd umbra
uv sync --extra dev --extra ml --extra data --extra plots --extra fast   # CPU-only torch
```

**1. Make training data and train** (the default config covers transiting periods of
3–60 days; a small demo run takes a few minutes, a serious one an hour or more):

```bash
uv run umbra simulate --n 2000                     # simulated systems
uv run umbra train data/simulations/sims_2000_seed42.npz
```

**2. Check the model is trustworthy** on systems it has never seen. This uses a
different seed on purpose; `umbra infer` refuses models that fail this check:

```bash
uv run umbra simulate --n 300 --seed 1001
uv run umbra validate models/posterior.pt data/simulations/sims_300_seed1001.npz
```

**3. Ask about a planet:**

```bash
uv run umbra infer models/posterior.pt examples/data/kepler88b.ecsv --report report.json
```

Training saves a checkpoint every 5 epochs; `umbra train ... --resume` continues a
stopped run exactly. To reproduce the Kepler-88 result with its targeted model, follow
[research log §2](docs/research-log.md#2-training-a-targeted-calibrated-model).

### Your own transit times

One ECSV file per planet (astropy's self-describing table format): epoch number,
mid-transit time in BJD_TDB, its 1σ error in minutes, and the mission. Put the star's
mass in the metadata (or pass `--stellar-mass`):

```text
# %ECSV 1.0
# ---
# datatype:
# - {name: epoch, datatype: int64}
# - {name: time_bjd_tdb, unit: d, datatype: float64}
# - {name: sigma, unit: min, datatype: float64}
# - {name: mission, datatype: string}
# meta: !!omap
# - {stellar_mass_msun: '0.99'}
# schema: astropy-2.0
epoch time_bjd_tdb sigma mission
0 2454955.0782380514 3.33 kepler
1 2454966.0065476545 2.92 kepler
```

Don't have transit times yet? `umbra measure` (or the **Transits** page of the UI)
fits them from Kepler/TESS light curves downloaded from MAST.

## Reading the result

```text
  family  network       chi2  status
  2:1       28.2%       99.8  best
  5:2        0.7%   105334.4  excluded
  3:1       68.9%     1463.1  excluded
  other      2.1%    30605.4  excluded
best fit (2:1): companion 211.5 M_earth, period ratio 2.0403, e 0.058; chi2 99.8 for 122 transits (p = 0.83)
VERDICT: 2:1 confirmed; every other family is excluded by more than delta chi2 = 25.
```

Umbra groups the possible companions into **families** by period ratio (near 2:1, 5:2,
3:1, or other), fits the best of each exactly, and compares them:

| Verdict | Meaning | How much to trust it |
|---|---|---|
| **confirmed** | One family fits and every other is worse by Δχ² > 25 | Right 9 times in 11 in simulation; the period ratio is then good to ~0.1% |
| **ambiguous** | Two or more families fit about equally well | The data cannot decide; don't quote a single companion |
| **poor fit** | Even the best two-planet fit misses the data | Usually another planet; for extremely strong signals, sometimes umbra's search missing the answer |

Add `--jitter` when the published error bars may be too small: umbra then fits an extra
noise term and tests the leftovers for a periodic signal. If the companion transits too,
pass its times with `--companion-times` for a joint fit.

## Web UI (no coding needed)

```bash
uv sync --extra dev --extra ml --extra data --extra plots --extra fast --extra ui
uv run umbra ui            # http://localhost:8501, this machine only (--address 0.0.0.0 to share)
```

| Page | What it does |
|---|---|
| **Target** | Look up any planet in the NASA Exoplanet Archive; warns when the archive period is osculating rather than the mean transit spacing |
| **Transits** | Measure transit times from MAST light curves (cached, one file at a time) or load an ECSV; interactive O−C plot with the published catalogue overlaid; inspect each transit fit |
| **Hidden planet** | Run a trained model on the measured times (only if it passed the calibration gate), then the physics check: verdict (confirmed / ambiguous / poor fit), χ² per period-ratio family, best-fit companion and a downloadable report. Also compare with known planets and run a posterior-predictive forecast |
| **Simulator playground** | Sliders for a hidden planet's mass, period ratio and orbit; the TTV curve, nearest resonance and super-period update live |
| **Models** | Run records: training data, time, peak RAM, git commit, calibration coverage curve |

The UI holds no science code: every page calls the same library functions as
the CLI. Pages are tested headlessly with Streamlit's `AppTest` (`pytest -m ui`).


## Limitations

- **Two planets only.** Systems with three or more interacting planets come out "poor
  fit" or with misleading "confirmed" families (Kepler-11, Kepler-26 in the catalog).
- **Strong signals are hard to search.** For companions that cause TTVs of hours, the
  right answer can be missed even though it fits; fixing this is on the roadmap.
- **One model per period range.** A model only works for transiting periods and star
  masses inside its training prior; `umbra infer` refuses others.

### Simplifications in the model (on purpose, for now)

- Coplanar, edge-on, two-planet systems.
- Angles (`omega_c`, `mean_anomaly_c`) use a box prior; a periodic
  parametrization can improve the flow near 0/2π.
- Trapezoid transit shape for timing; fine for mid-times, not for depths.
- Observation windows in `configs/default.yaml` are approximate sector dates.
- The transiting planet is on a circular orbit (Kepler-88 b's real e ≈ 0.06).
- Third bodies are ignored (Kepler-88 d, a 1403-day giant found later by
  radial velocities, adds only a slow drift over the Kepler span).
- Simulated timing errors are constant per mission; real ones vary per transit.

## Roadmap

**Science**

1. **Transit duration variations as an extra input.** Durations are already fitted
   per transit; feeding them to the network helps break the mass–eccentricity
   degeneracy that timing alone leaves.
2. **Local calibration checks** for amortized models near the target.
3. **Periodic angles.** Parametrise ω and mean anomaly as (cos, sin) pairs so the
   flow handles the 0/2π wrap-around cleanly.
4. **Richer systems.** Slow-trend nuisance for distant third bodies (e.g. Kepler-88 d),
   mutual inclinations, then three-planet systems.
5. **Benchmark against MCMC / nested sampling** on Kepler-88, Kepler-396 and
   Kepler-51: same posterior, minutes instead of days. *Partly done:* MCMC on
   Kepler-88 (research log §10) and the physics check on Kepler-396 and Kepler-51
   (research log §12, both "poor fit"), jitter (research log §13) and the joint fit (research log §14).
   Nested sampling, and MCMC on the joint fit to map Kepler-396's mass–eccentricity
   trade-off, are still to do.
6. **Brighter TESS targets.** Use the guided search where TESS per-transit SNR is
   higher, to extend baselines to 15 years.
7. **Catalog run.** Apply to the ~260 KOIs with significant TTVs in Holczer et al.
   2016 and to the new signals in the 2025 MNRAS and Nabbie et al. 2026 catalogs.
   *Partly done:* the 10–30 d band (research log §16): safe but not yet better than a 2:1
   prior. To make it informative: transit durations (item 1) and a three-planet model
   for multi-planet systems; then the other period bands and a Kepler-247 d follow-up.
   The simulated catalog (research log §18) shows strong signals are missed by the search;
   better starts and a global optimiser did not help, so the fix is on the network side
   (more training on strong signals, or a sequential round around each target).
8. **Release** the model and posterior catalog on Hugging Face (model card + dataset).

**Engineering**

9. **UI:** start simulate/train jobs from the Models page with live progress; host
    a read-only demo on Hugging Face Spaces.
10. **Data versioning:** checksums (DVC or a manifest) for `data/` and released models.
11. **Docs site:** mkdocs-material on GitHub Pages, built from this README and docstrings.
12. **Tests:** property-based tests (Hypothesis) for features and ephemeris fitting;
    minimum coverage threshold in CI.


## Learn more

- [Research log](docs/research-log.md): every experiment, result and dead end, with
  commands to reproduce.
- [Architecture](docs/architecture.md): code layout, parameters, performance and memory.
- Related work: [DeepTTV](https://arxiv.org/abs/2409.04557) (point estimates for
  Kepler-88), [Nabbie et al. 2026](https://arxiv.org/abs/2606.17218) and
  [Holczer et al. 2016](https://ui.adsabs.harvard.edu/abs/2016ApJS..225....9H) (TTV catalogs).
  TTV inference is famously degenerate ([Boué et al. 2012](https://arxiv.org/abs/1201.2080)),
  which is why umbra reports families and verdicts rather than one answer.

## License

MIT, see [LICENSE](LICENSE).
