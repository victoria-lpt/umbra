# Umbra

**Amortized simulation-based inference of hidden exoplanets from Kepler + TESS transit timing variations.**

A planet you cannot see still pulls on the planets you can. That pull makes their
transits arrive minutes early or late (transit timing variations, TTVs). Umbra
trains a neural network on millions of simulated planetary systems so that, given
any measured list of transit times, it returns the **full posterior distribution**
of the hidden companion's mass and orbit in seconds, instead of hours of MCMC.

## Why this project

| Existing work | What it does | Gap Umbra targets |
|---|---|---|
| [Jontof-Hutter et al. 2022](https://arxiv.org/abs/2207.08917), [Kepler/K2 → TESS ephemerides (MNRAS 2025)](https://ui.adsabs.harvard.edu/abs/2025MNRAS.538.2283K/abstract), [Nabbie et al. 2026](https://arxiv.org/abs/2606.17218) | Measure and catalogue TTVs across missions | Dynamical interpretation is slow and done system by system |
| [DeepTTV](https://arxiv.org/abs/2409.04557) | Transformer point estimate, trained for Kepler-88 | No uncertainties; one system |
| [EPJ ST 2025 ResNet50 on river plots](https://epjst.epj.org/articles/epjst/abs/2026/05/11734_2025_Article_2033/11734_2025_Article_2033.html) | Classifies companion mass/period bins | Coarse classes, no posterior |

TTV inference is famously **degenerate** ([Boué et al. 2012](https://arxiv.org/abs/1201.2080)):
different companions can produce near-identical signals. A point estimate hides
that; a calibrated posterior shows it. Umbra is built around that point.

> Before publishing any result, re-check ADS for "neural posterior estimation TTV"
> and "amortized inference transit timing". This field moves quickly.

## Architecture

```mermaid
flowchart LR
    subgraph EXT["External sources (free)"]
        MAST[("MAST<br/>Kepler + TESS<br/>light curves")]
        VIZ[("VizieR (+ CfA mirror)<br/>Holczer 2016<br/>transit times")]
        NEA[("NASA Exoplanet<br/>Archive")]
    end

    CFG[/"configs/*.yaml<br/>(validated by pydantic)"/]

    subgraph DOM["domain.py — shared types"]
        TT["TransitTimes"]
        TR["TimingResiduals"]
        PS["PlanetarySystem"]
    end

    subgraph DATA["data/ — I/O + cache"]
        AR["archive.py<br/>planet + star params"]
        CAT["catalogs.py<br/>published times"]
        LC["lightcurves.py<br/>one file at a time"]
        ST["store.py<br/>ECSV"]
    end

    subgraph TIM["timing/ — astropy physics"]
        TS["timesys.py<br/>BKJD/BTJD ↔ BJD_TDB"]
        ME["measure.py<br/>matched filter + fit"]
        EP["ephemeris.py<br/>linear fit → O−C"]
    end

    subgraph SIM["simulation/ — forward model"]
        PR["prior.py<br/>θ, context"]
        NB["nbody.py<br/>REBOUND transit times"]
        OB["observe.py<br/>windows, gaps, noise"]
        FE["features.py<br/>ragged rows, per-batch padding"]
        DS["dataset.py<br/>parallel build, ragged float32"]
    end

    subgraph INF["inference/ — ML (torch, sbi)"]
        EM["embedding.py<br/>masked DeepSets"]
        NPE["npe.py<br/>training loop + posterior"]
        AP["apply.py<br/>real data → x_obs"]
    end

    subgraph VAL["validation/"]
        CAL["calibration.py<br/>SBC ranks, coverage"]
    end

    PL["plots.py<br/>O−C, posterior,<br/>predictive, coverage"]
    OUT[("Posterior samples<br/>per system")]
    CLI{{"cli.py<br/>simulate · train · validate<br/>measure · infer"}}

    NEA --> AR
    MAST --> LC
    VIZ --> CAT
    AR --> LC
    LC --> TS --> ME --> TT
    CAT --> TT
    TT --> ST
    TT --> EP --> TR

    CFG --> PR
    PR --> PS --> NB --> OB --> TT
    TR --> FE --> DS
    DS --> NPE
    EM --> NPE
    TR --> AP --> NPE
    NPE --> CAL
    DS -. held-out sims .-> CAL
    NPE --> OUT
    OUT --> PL
    TR --> PL

    CLI -.-> LC
    CLI -.-> DS
    CLI -.-> NPE
    CLI -.-> CAL
```

**The key design idea:** real data and simulated data go through *the same*
`TransitTimes → TimingResiduals → features` path. The network can only be fooled
by differences you forgot to simulate, so there is one place to look when real
results disagree with simulations.

### Layering rules

- `domain.py` imports nothing from the project. Everything else depends on it.
- `timing/` and `simulation/` never import torch or sbi; they install and test in seconds.
- `inference/` is the only package that touches torch/sbi, and callers use the
  `TrainedPosterior` wrapper, not sbi types, so the ML library can be swapped.
- `data/` is the only package that does network I/O; it caches everything locally.
- `nbody.TransitTimeSimulator` is a `Protocol`: add a faster TTVFast backend
  without changing anything downstream.

## Parameters

| θ (inferred) | Meaning |
|---|---|
| `log10_mass_c_earth` | hidden companion mass (Earth masses, log10) |
| `period_ratio` | P_companion / P_transiting (> 1) |
| `ecc_c`, `omega_c`, `mean_anomaly_c` | companion orbit shape and phase |
| `log10_mass_b_earth` | transiting planet mass (nuisance parameter) |

Context (observed, fed to the network as part of x): transiting period, stellar mass.
Sampling the context in training is what makes one network work for every system.

## Quick start

```bash
uv sync --extra dev                  # physics core + tooling
uv run pytest -m "not slow and not ml and not network"
```

```bash
uv sync --extra dev --extra ml --extra data --extra plots   # full stack, CPU-only torch (1.5 GB)
uv run umbra simulate --n 2000                # ~30 s on 16 cores
uv run umbra train data/simulations/sims_2000_seed42.npz
uv run umbra simulate --n 300 --seed 1001     # test set: MUST use a different seed
uv run umbra validate models/posterior.pt data/simulations/sims_300_seed1001.npz
```

> Simulation chunks are seeded by `(seed, chunk index)`, so a test set made with
> the training seed would repeat the first training systems and make the
> calibration check meaningless. Always pass a new `--seed` for test data.

## Web UI

```bash
uv sync --extra dev --extra ml --extra data --extra plots --extra fast --extra ui
uv run umbra ui            # opens http://localhost:8501
```

| Page | What it does |
|---|---|
| **Target** | Look up any planet in the NASA Exoplanet Archive; warns when the archive period is osculating rather than the mean transit spacing |
| **Transits** | Measure transit times from MAST light curves (cached, one file at a time) or load an ECSV; interactive O−C plot with the published catalogue overlaid; inspect each transit fit |
| **Hidden planet** | Run a trained model on the measured times (only if it passed the calibration gate), compare with known planets, posterior-predictive forecast |
| **Simulator playground** | Sliders for a hidden planet's mass, period ratio and orbit; the TTV curve, nearest resonance and super-period update live |
| **Models** | Run records: training data, time, peak RAM, git commit, calibration coverage curve |

The UI holds no science code: every page calls the same library functions as
the CLI. Pages are tested headlessly with Streamlit's `AppTest` (`pytest -m ui`).

## Performance and memory

Measured on a 16-core laptop CPU, no GPU:

| Stage | Cost |
|---|---|
| Simulation | ~0.2 s CPU per system, spread over all cores (`--workers`, default all). 2k systems: 30 s; 100k: ~25 min; 1M: ~4 h |
| Dataset in RAM | ~1 KB per system (ragged float32, only real transits). 1M systems ≈ 1 GB |
| Dataset on disk | ~0.7 KB per system (compressed `.npz`) |
| Training RAM | ~2 GB, set by PyTorch plus one batch, so it does **not** grow with dataset size. Lower `training.batch_size` to reduce it |
| Training time | ~4 s per epoch per 2k systems on CPU; early stopping (`training.patience`) ends runs once validation loss stops improving |

How it works: simulations are stored ragged (`rows` + `offsets`) and padded to
`observation.max_transits` only one training batch at a time
(`SimulatedDataset.dense`). Parallel runs are bit-identical for any worker count.

## Project layout

```
umbra/
├── configs/
│   ├── default.yaml             # general prior, Kepler + TESS windows
│   └── kepler88.yaml            # targeted, low-footprint config for the real-data example
├── src/umbra/
│   ├── domain.py                # pure dataclasses
│   ├── config.py                # typed YAML config
│   ├── timing/                  # astropy time systems, matched-filter timing, O−C
│   ├── simulation/              # prior, REBOUND, observation model, features
│   ├── inference/               # embedding net, NPE training loop, real-data encoding
│   ├── validation/              # SBC + coverage
│   ├── data/                    # NASA archive, VizieR (with mirror), MAST, ECSV store
│   ├── plots.py                 # all figures (matplotlib, headless)
│   └── cli.py                   # simulate · train · validate · measure · infer
├── examples/kepler88.py         # end-to-end real-data example
├── docs/images/                 # figures used in this README (generated)
├── tests/unit/                  # fast, deterministic, no network
└── .github/workflows/ci.yml     # lint, mypy --strict, tests
```

## Roadmap

### Done

- ✅ **Reproduce published timings.** Kepler-88 b: 122 transits measured, matching
  Holczer et al. 2016 to a median 2.6 min (within errors). See [Real data](#real-data-kepler-88).
- ✅ **Calibrated NPE end to end** on a targeted config, gated by coverage checks
  (`umbra validate` → `run.json` → `umbra infer` refuses uncalibrated models).
- ✅ **Fast simulator:** TTVFast backend (~25× faster), angle convention verified
  against REBOUND; 60k systems in ~20 s on 16 cores.
- ✅ **Realism:** measured per-transit timing errors, eccentric transiting planet,
  mean-vs-osculating period handled explicitly.
- ✅ **Posterior-guided TESS search** (forecast → stack at predicted times →
  empirical false-alarm probability).
- ✅ **Web UI** (`umbra ui`) and run records with progress/ETA.

### Planned

**Science**

1. **Transit duration variations as an extra input.** Durations are already fitted
   per transit; feeding them to the network helps break the mass–eccentricity
   degeneracy that timing alone leaves.
2. **Sequential NPE for single targets.** A few simulation rounds focused on one
   system: sharper posteriors from ~10× fewer simulations.
3. **Periodic angles.** Parametrise ω and mean anomaly as (cos, sin) pairs so the
   flow handles the 0/2π wrap-around cleanly.
4. **Trusting the simulator.** Compare against the analytic near-resonant TTV
   formula (Lithwick, Xie & Wu 2012); reconcile the ~6 min REBOUND/TTVFast
   difference for Jupiter-mass companions (period → semi-major-axis mass convention).
5. **Richer systems.** Slow-trend nuisance for distant third bodies (e.g. Kepler-88 d),
   mutual inclinations, then three-planet systems.
6. **Benchmark against MCMC / nested sampling** on Kepler-88, Kepler-396 and
   Kepler-51: same posterior, minutes instead of days.
7. **Brighter TESS targets.** Use the guided search where TESS per-transit SNR is
   higher, to extend baselines to 15 years.
8. **Catalog run.** Apply to the ~260 KOIs with significant TTVs in Holczer et al.
   2016 and to the new signals in the 2025 MNRAS and Nabbie et al. 2026 catalogs.
9. **Release** the model and posterior catalog on Hugging Face (model card + dataset).

**Engineering**

10. **UI:** start simulate/train jobs from the Models page with live progress; host
    a read-only demo on Hugging Face Spaces.
11. **Data versioning:** checksums (DVC or a manifest) for `data/` and released models.
12. **Docs site:** mkdocs-material on GitHub Pages, built from this README and docstrings.
13. **Tests:** property-based tests (Hypothesis) for features and ephemeris fitting;
    minimum coverage threshold in CI.

## Known simplifications (on purpose, for now)

- Coplanar, edge-on, two-planet systems.
- Angles (`omega_c`, `mean_anomaly_c`) use a box prior; a periodic
  parametrization can improve the flow near 0/2π.
- Trapezoid transit shape for timing; fine for mid-times, not for depths.
- Observation windows in `configs/default.yaml` are approximate sector dates.
- The transiting planet is on a circular orbit (Kepler-88 b's real e ≈ 0.06).
- Third bodies are ignored (Kepler-88 d, a 1403-day giant found later by
  radial velocities, adds only a slow drift over the Kepler span).
- Simulated timing errors are constant per mission; real ones vary per transit.
