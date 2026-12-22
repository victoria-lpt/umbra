# TTV Companion Finder architecture

How the code is organised, what the network infers, and what it costs to run. For using the finder, see the [README](https://github.com/victoria-lpt/umbra#readme).

## Architecture

```mermaid
flowchart TB
    REAL[("Kepler + TESS<br/>light curves,<br/>published times")]
    SIM["Simulated systems<br/>prior → N-body →<br/>gaps and noise"]
    TT["TransitTimes"]
    TR["TimingResiduals<br/>O − C"]
    NPE["Neural posterior<br/>first guess"]
    CAL["Calibration<br/>on held-out simulations"]
    CHK["Physics check<br/>exact N-body refit"]
    OUT(["Verdict +<br/>extra-planet warning"])

    REAL -->|measure| TT
    SIM -->|same format| TT
    TT -->|remove linear fit| TR
    TR -->|features| NPE
    NPE --> CAL
    NPE -->|samples| CHK
    TT -->|measured times| CHK
    CHK --> OUT
```

| Package | Files | Job |
|---|---|---|
| `domain.py` | | Shared types: `TransitTimes`, `TimingResiduals`, `PlanetarySystem` |
| `data/` | `archive.py`, `catalogs.py`, `lightcurves.py`, `store.py` | Star and planet parameters (NASA Exoplanet Archive), published times (VizieR), light curves (MAST), ECSV files |
| `timing/` | `timesys.py`, `measure.py`, `ephemeris.py` | Time scales, transit-time measurement, linear fit → O − C |
| `simulation/` | `prior.py`, `nbody.py`, `observe.py`, `features.py`, `dataset.py` | Draw systems, integrate them, add observing windows, gaps and noise, build training sets |
| `inference/` | `embedding.py`, `npe.py`, `apply.py` | Network, training loop and posterior for real data |
| `inference/` | `likelihood.py`, `check.py`, `mcmc.py` | Exact N-body likelihood, verdict and extra-planet warning, error bars |
| `validation/` | `calibration.py` | Coverage and rank tests on held-out simulations |
| `ui/`, `cli.py`, `plots.py` | | Web app, command line, figures |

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
| `ecc_b`, `omega_b` | transiting planet orbit (optional nuisance: `prior.transiting_eccentricity`) |
| `period_b_offset` | osculating / mean period − 1 of the transiting planet (derived, inferred) |

Exact-likelihood fits (not the network) can add a second, non-transiting
companion d exterior to c with an optional `prior.third_planet` block
(`log10_mass_earth`, `period_ratio` = P_d / P_b, `eccentricity`; see
`configs/kepler396_three_planet.yaml`). It appends five parameters before
`period_b_offset`:

| θ (exact fits only) | Meaning |
|---|---|
| `log10_mass_d_earth` | third planet mass (Earth masses, log10) |
| `period_ratio_d` | P_d / P_transiting (must be > P_c / P_b) |
| `ecc_d`, `omega_d`, `mean_anomaly_d` | third planet orbit shape and phase |

d is coplanar and need not transit; the Hill check covers every neighbouring pair.

Context (observed, fed to the network as part of x): the transiting planet's
**mean** period fitted to the transit times, and stellar mass. Simulations use
the same observable (not the N-body input period), so real and simulated inputs
match; `period_b_offset` lets posterior draws be re-simulated exactly.
Sampling the context in training is what makes one network work for every system.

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
ttv-companion-finder/
├── configs/
│   ├── default.yaml             # general prior, Kepler + TESS windows
│   └── kepler88.yaml            # targeted, low-footprint config for the real-data example
├── umbra/                       # old import name: an alias for ttvcompanion
├── ttvcompanion/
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
├── examples/kepler88_likelihood.py  # exact-likelihood check of the network posterior
├── docs/images/                 # figures used in this README (generated)
├── tests/unit/                  # fast, deterministic, no network
└── .github/workflows/ci.yml     # lint, mypy --strict, tests
```
