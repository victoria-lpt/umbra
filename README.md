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
        EM["embedding.py<br/>DeepSets · conv · transformer"]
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
| `ecc_b`, `omega_b` | transiting planet orbit (optional nuisance: `prior.transiting_eccentricity`) |
| `period_b_offset` | osculating / mean period − 1 of the transiting planet (derived, inferred) |

Context (observed, fed to the network as part of x): the transiting planet's
**mean** period fitted to the transit times, and stellar mass. Simulations use
the same observable (not the N-body input period), so real and simulated inputs
match; `period_b_offset` lets posterior draws be re-simulated exactly.
Sampling the context in training is what makes one network work for every system.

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

## Quick start (from a source checkout)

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

Training saves a checkpoint (`<model>.ckpt`) every 5 epochs. If a run is
stopped, `umbra train ... --resume` continues it exactly where it left off
(tested to reproduce an uninterrupted run); finished runs delete the checkpoint.

> Simulation chunks are seeded by `(seed, chunk index)`, so a test set made with
> the training seed would repeat the first training systems and make the
> calibration check meaningless. Always pass a new `--seed` for test data.

## Real data: Kepler-88

Kepler-88 b (KOI-142.01) is the "king of TTVs": its transits arrive up to
**12 hours** early or late. The cause, Kepler-88 c, never transits; it was
found from these timings alone (Nesvorný et al. 2013). That makes it the
honest test: **can umbra recover a known hidden planet from real Kepler data,
without being told the answer?** The companion prior is broad (0.3–1000 M⊕,
period ratio 1.2–3.5); published values are used only for comparison.

### 1. Measuring transit times from real light curves

```bash
uv run umbra measure "KOI-142 b" --koi 142.01 --mission kepler --out examples/data/kepler88b.ecsv
```

![Measured O−C of Kepler-88 b](docs/images/kepler88_oc.png)

**122 transits** measured from 18 quarters of Kepler long-cadence data
(7 MB download, 260 MB peak RAM, ~1 min). Against the published catalogue of
Holczer et al. 2016 the median difference is **2.6 min**, within the
**3.7 min** median timing error. A matched-filter search finds each transit
even when it is hours off schedule:

![Three measured transits with fits](docs/images/kepler88_transits.png)

### 2. Training a targeted, calibrated model

```bash
uv run umbra simulate --config configs/kepler88.yaml                 # 60k systems, 20 s
uv run umbra simulate --config configs/kepler88.yaml --n 300 --seed 1088
uv run umbra train data/simulations/sims_60000_seed88.npz --config configs/kepler88.yaml
uv run umbra validate models/kepler88/posterior.pt data/simulations/sims_300_seed1088.npz \
    --config configs/kepler88.yaml --plot docs/images/kepler88_calibration.png
```

| Step | Time | Peak RAM |
|---|---|---|
| Simulate 60,000 systems (TTVFast, 16 cores) | 20 s | 0.3 GB |
| Train (137 epochs, early stopping) | 37 min | 0.9 GB |
| Validate on 300 held-out systems | 9 s | 0.5 GB |

The calibration gate passed: on systems the network never saw, the 50% / 68% /
95% credible intervals contain the truth 45–55% / 65–73% / 94–98% of the time,
for all 9 parameters.

![Calibration: empirical vs nominal coverage](docs/images/kepler88_calibration.png)

### 3. Result: the hidden planet

```bash
uv run umbra infer models/kepler88/posterior.pt examples/data/kepler88b.ecsv --config configs/kepler88.yaml --no-check
uv run python examples/kepler88.py      # all figures + examples/data/kepler88_results.json
```

![Posterior for the hidden planet vs published Kepler-88 c](docs/images/kepler88_posterior.png)

| | umbra (median, 68%) | Published Kepler-88 c |
|---|---|---|
| Mass | **204 M⊕** (62–580) | 214 M⊕ |
| Period ratio P_c/P_b | three modes: ≈2.04, ≈2.5, ≈3.05 | 2.033 |
| Eccentricity | 0.17 (0.07–0.26) | 0.057 |

**What this shows:**

- **The mass is recovered** from timings alone: 204 vs 214 M⊕.
- **The period ratio is multi-modal in the network posterior.** The three
  modes sit near the 2:1, 5:2 and 3:1 resonances, and all three produce
  the same ~670-day TTV super-period that the data show (681 d for the
  published 2:1 configuration). *Correction:* the exact-likelihood check in
  [section 6](#6-exact-likelihood-check-the-modes-are-not-physics) shows that
  only 2:1 actually fits the data; the other modes come from the network's
  approximation, not from a physical degeneracy: at the level of minutes, the
  measured timings tell them apart easily.
- **Calibrated is not the same as sharp.** The posterior is honest but broad:
  forecasts from posterior draws miss individual transits by ~5–10 h rms, while
  the data constrain them to minutes. An amortized network trained on a broad
  prior with 60k simulations does not extract all the information in 122 precise
  timings. That is exactly what sequential inference (roadmap) is for.

![Posterior predictive check on the Kepler data](docs/images/kepler88_predictive.png)

### 4. Sequential inference: sharper, but not sharp enough

```bash
uv run umbra sequential models/kepler88/posterior.pt data/simulations/sims_60000_seed88.npz \
    examples/data/kepler88b.ecsv --config configs/kepler88.yaml --rounds 3 --n-per-round 20000
```

Truncated sequential NPE (TSNPE, Deistler et al. 2022): each round simulates
from the prior, keeps only systems inside the current posterior's 99.9%
region for Kepler-88, and continues training the same network on everything
so far. Each round is saved (`round<k>.pt`), and calibration is re-checked
locally on fresh simulations from the final region (gate passed).

| Round | Kept / simulated | Training systems | Period ratio 16 / 50 / 84% |
|---|---|---|---|
| 0 (amortized) | – | 60,000 | 1.79 / 2.43 / 3.05 |
| 1 | 20,000 / 120,000 (16.7%) | 80,000 | 1.74 / 2.47 / 3.04 |
| 2 | 20,000 / 120,000 (16.7%) | 100,000 | 1.66 / 2.22 / 2.95 |
| 3 | 20,000 / 160,000 (12.5%) | 120,000 | 1.67 / 2.29 / 2.88 |

| | Amortized | Sequential | Published |
|---|---|---|---|
| Mass [M⊕] | 204 (62–580) | 179 (59–480) | 214 |
| Eccentricity | 0.17 (0.07–0.26) | 0.14 (0.05–0.24) | 0.057 |

40 minutes, 4.2 GB peak RAM (the 160k-system pool plus posterior evaluations).

![Sequential posterior for the hidden planet](docs/images/tsnpe/kepler88_posterior.png)

**Diagnosis.** Focusing the simulations narrowed the posterior by only
10–20%, so the bottleneck is not the number of simulations but what the
network can see: the embedding treats transits as an unordered set (each
transit summarised alone, then averaged), which captures the TTV amplitude
and period but not the detailed *shape* of the curve, and the shape is what
separates the 2:1, 5:2 and 3:1 solutions. Next step: a sequence-aware
embedding (1D convolution or attention over time-ordered transits).
*Update:* tested in sections 5 and 6. The embedding was not the bottleneck,
and the exact likelihood settles the modes directly.

### 5. Sequence-aware embedding: better network, same posterior width

```bash
uv run umbra train data/simulations/sims_60000_seed88.npz --config configs/kepler88.yaml \
    --embedding conv --out models/kepler88_conv/posterior.pt
```

`training.embedding` (or `umbra train --embedding`) selects how the network
summarises the transits before the flow: `deepsets` (unordered set, the default),
`conv` (dilated 1D convolutions along the time-ordered transits, receptive field
~125 transits) or `transformer` (self-attention between transits, times entering
as sin/cos features, attention pooling). Same data and settings otherwise:

| Embedding | Best validation loss | Epochs | Train time | Calibration | Kepler-88 period ratio 16 / 50 / 84% | Mass [M⊕] |
|---|---|---|---|---|---|---|
| DeepSets | −4.80 | 137 | 37 min | passed | 1.79 / 2.43 / 3.05 | 204 (62–580) |
| **conv** | **−5.16** | 72 | 79 min | passed | 1.69 / 2.35 / 3.05 | 148 (46–490) |
| transformer | −5.08 | 144 | 163 min | **failed** (`period_b_offset` overconfident) | – | – |
| **conv, online** (fresh sims) | **−6.79**\* | 197 of 200 | 255 min | passed | 2.04 / 3.06 / 3.06 | 259 (100–485) |

(Loss is −log q(θ_true | x) on 6,000 held-out simulations; lower is better.
Times are on 8 CPU threads with two runs sharing the machine.
\*The online run used the corrected TTVFast simulator (section 7), so its
validation set was regenerated and the comparison with the rows above is approximate.)

**What this shows:** the conv embedding fits simulations clearly better
(0.36 nats ≈ a 1.4× smaller posterior volume on average) and learns twice as fast,
but on Kepler-88 the posterior is no sharper and the three modes remain. So the
embedding was *not* the main bottleneck. The training loss kept falling well
below the validation loss (−5.8 vs −5.1), i.e. the network is short of
training data; with simulations this cheap (60k in 20 s) the next step is
fresh simulations every epoch rather than a fancier architecture.

Online training does exactly that: `training.fresh_simulations_per_epoch` (or
`umbra train --fresh-per-epoch 54000`) simulates new systems for every epoch in
background processes while the previous epoch trains; the stored dataset then
only supplies the validation split. Fresh systems are seeded by epoch, so
`--resume` reproduces the run.

```bash
uv run umbra train data/simulations/sims_60000_seed88.npz --config configs/kepler88.yaml \
    --embedding conv --fresh-per-epoch 54000 --out models/kepler88_conv_online/posterior.pt
```

**Result of online training** (200 epochs × 54,000 new systems ≈ 10.8 million
simulations, 4.3 h on CPU):

- **Overfitting is gone.** Train and validation loss now track each other
  (−6.62 vs −6.79 at the best epoch; the fixed-dataset conv run had a gap of
  ~0.7 nats). The best epoch was 197 of 200, so the model was still improving.
- **Much better fit to simulations:** −6.79 vs −5.16, i.e. ~1.6 nats or a ~5×
  smaller posterior volume on average. Calibration on 300 held-out systems passes.
- **Kepler-88 posterior is more decisive, but leans the wrong way.** The network
  now puts 97% of its mass on the 2:1 and 3:1 solutions (fixed-data conv: 38%) and
  almost none on 5:2 or elsewhere; mass within the published ratio doubled
  (26% vs 13%). But it prefers 3:1 (69%) over 2:1 (28%), while the exact
  likelihood (section 6) excludes 3:1 by Δχ² ≈ 1,360.
- **Draws are still far from the data at the minute level:** median network draw
  χ² ≈ 3.1 million (fixed-data conv: 2.3 million), importance-sampling ESS still 1.

So more data fixed the data shortage and taught the network to rule out the
wrong families of solutions, but not to separate 2:1 from 3:1 on real data;
the exact-likelihood check remains necessary.

![Conv-embedding posterior for Kepler-88](docs/images/conv/kepler88_posterior.png)
![Online-trained conv posterior for Kepler-88](docs/images/conv_online/kepler88_posterior.png)

### 6. Exact-likelihood check: the modes are not physics

```bash
uv run python examples/kepler88_likelihood.py --model models/kepler88/posterior.pt \
    --results examples/data/kepler88_likelihood_deepsets.json --plot docs/images/kepler88_modes.png
```

For timing data the exact likelihood is cheap: the simulator is deterministic
and the noise is Gaussian, so −2 log p(x | θ) is a χ² between measured and
simulated transit times (`umbra.inference.likelihood`). The transiting planet's
exact phase and mean period are nuisances the network never sees; they are
matched to the data before the χ², and a linear ephemeris is removed. A unit
test checks the bookkeeping: data simulated from θ give χ² ≈ N at θ.

The script scores 20,000 network draws against the 122 real transit times, then
runs a local least-squares fit of the transit times from the 12 best draws of
each mode (with the corrected simulator of section 7; same result starting
from the DeepSets or the conv model's draws):

| Mode | Share of network draws | Best χ² (122 transits) | Best-fit mass | Best-fit period ratio | Best-fit e_c |
|---|---|---|---|---|---|
| **2:1** | 17% | **99.8** | **212 M⊕** | **2.040** | **0.058** |
| 3:1 | 17–21% | 1,463 | 850 M⊕ (prior edge) | 3.058 | 0.17 |
| 5:2 | 23–27% | ≥ 52,000 | – | – | – |
| other | 39% | ≥ 37,000 | – | – | – |
| *Published Kepler-88 c* | | | *214 M⊕* | *2.033* | *0.057* |

![Best fit in each period-ratio mode](docs/images/kepler88_modes.png)

**What this shows:**

- **Only 2:1 fits the data.** χ² = 100 for 122 transits is a statistically good
  fit, and its mass, period ratio and eccentricity match the published
  Kepler-88 c almost exactly, found from transit times alone.
- **3:1 is excluded** by Δχ² ≈ 1,360 (residuals of 20–40 min where the errors
  are ~4 min, lower panel), and 5:2 and the rest by far more. All modes look
  alike by eye in hours (upper panel); the data decide at the minute level.
- **The network posterior is calibrated but very conservative.** A typical
  network draw has χ² ~ 2 million, and importance reweighting collapses onto
  a single draw (effective sample size 1). The information to pick the right
  solution is in the data; the amortized network does not extract it.
- **Caveat:** the fit is local, so a better 3:1 solution could in principle
  exist; every 3:1 start converged to the same χ² ≈ 1,460 minimum.

So: use the network for what it is good at (a fast, honest first guess that
never rules out the truth), then confirm with the exact likelihood. The next
step is a proper sampler (MCMC) started from the best fit, for real error bars.

### 7. Simulator check: TTVFast now agrees with REBOUND

TTVFast (used for training data and the χ²) differed from REBOUND by ~9 min
for a Kepler-88-like system (and up to ~1 h for eccentric companions), more
than the 3.7 min timing errors. Varying the step size changed nothing, and the
gap grew with the companion's mass: the cause was not integration error but
how each code turns orbital elements (period, e, angles) into starting
positions and velocities. Near resonance TTVs are so sensitive to the period
ratio that a convention difference of order m_c/M⋆ ≈ 0.06% moves them by minutes.

Fix: REBOUND now builds the initial state for both backends, and TTVFast
receives positions and velocities instead of elements. Remaining differences
are integration error (∝ step²); the step is now P/120:

| Kepler-88-like system | Before | After |
|---|---|---|
| Best-fit 2:1 configuration | 8.6 min | 0.03 min |
| Eccentric companion (e = 0.2) | 57 min | 0.3 min |

Simulating 60k systems now takes 42 s instead of 20 s. Models in sections
2–5 were trained on simulations made before this fix (kept in
`data/simulations/legacy_ttvfast_elements/`), so their period ratios are in
TTVFast's element convention; the conclusions are unchanged (section 6 uses
the corrected simulator).

### 8. TESS: honest negative result

TESS observed Kepler-88 in 8 sectors (2021–2024), but each 2-minute point has
~5,800 ppm noise against a 1,480 ppm transit: **per-transit SNR ≈ 3**. A blind
search finds 0 of 21 transits, and blind stacking per season peaks at Δχ² ≈ 12
(threshold 25). The posterior-guided stack (`umbra.timing.stacked`) needs the
forecast to narrow the search; with today's ±120–150 h forecast it cannot yet,
so the example reports the seasons as not guided. A sharper posterior would
change that.

### 9. Injection test: the network cannot tell 2:1 from 3:1

```bash
uv run python examples/kepler88_injection.py --model models/kepler88_conv_online/posterior.pt \
    --fits examples/data/kepler88_likelihood_conv_online.json \
    --results examples/data/kepler88_injection.json
```

Why does the online-trained network prefer 3:1 on Kepler-88 when the exact
likelihood picks 2:1? Two possible causes: the network cannot resolve the
difference, or the real data differ from the simulations. To separate them,
the best exact 2:1 and 3:1 fits (section 6) are simulated at exactly the
122 real epochs, with Gaussian noise from the real per-transit error bars,
100 times each. Same cadence, gaps, error bars and encoding as the real data;
only now the truth is known.

| Model | Input | 2:1 | 3:1 | 5:2 | other |
|---|---|---|---|---|---|
| conv, online | real Kepler-88 | 28% | 69% | 1% | 2% |
| | simulated, truth 2:1 | 30% | 68% | 0.5% | 2% |
| | simulated, truth 3:1 | 26% | 71% | 0.6% | 2% |
| conv, fixed data | real Kepler-88 | 18% | 20% | 21% | 41% |
| | simulated, truth 2:1 | 17% | 18% | 23% | 42% |
| | simulated, truth 3:1 | 20% | 27% | 22% | 31% |

(Median share of 4,000 posterior draws per mode over 100 noise realisations;
DeepSets behaves like fixed-data conv. Noise-free inputs give the same numbers.)

**What this shows:**

- **The network, not the simulator, is the limit.** Its answer barely depends
  on which planet is really there: it puts ~70% on 3:1 in all 100 realisations
  of *either* truth. The 2:1 and 3:1 timing curves differ by 20–40 minutes at
  a few transits, below what the network resolves.
- **The simulator matches the real data.** The real Kepler-88 data produce the
  same network output as simulated 2:1 data, and the exact 2:1 fit has
  χ² = 100 for 122 transits (pure noise gives ~120). Nothing in the real data
  looks unlike a simulation, so a third planet or a simulator fix is not needed
  to explain the 3:1 preference.
- **So more simulator realism will not sharpen the network here.** The
  practical route is the one already in place: the network proposes families
  of solutions and the exact likelihood decides between them, then MCMC gives
  the error bars.

### 10. MCMC: error bars for Kepler-88 c

```bash
uv run python examples/kepler88_mcmc.py --fits examples/data/kepler88_likelihood_conv_online.json \
    --results examples/data/kepler88_mcmc.json --plot docs/images/kepler88_mcmc.png
```

Starting from the best exact 2:1 fit, an ensemble MCMC (`umbra.inference.mcmc`,
built on `emcee`) samples the exact posterior p(θ | x) ∝ exp(−χ²/2) × prior.
It samples (√e cos ω, √e sin ω) and the mean longitude instead of (e, ω, mean
anomaly); both changes keep the uniform prior uniform but remove the strong
correlations that make random-walk samplers crawl. 32 walkers × 20,000 steps,
37 min on 16 cores; the chain is 85 autocorrelation times long (converged by
emcee's rule of thumb of 50).

| Kepler-88 c | umbra (median, 68%) | Published |
|---|---|---|
| Mass | **211.9 ± 1.8 M⊕** | 214.1 M⊕ |
| Period ratio P<sub>c</sub>/P<sub>b</sub> | 2.04025 ± 0.00012 | 2.033 |
| Period (osculating, at the start of the Kepler data) | 22.2668 ± 0.0013 d * | 22.2649 d |
| Eccentricity | 0.0581 ± 0.0004 | 0.0572 |
| Kepler-88 b mass | 11.3 ± 1.9 M⊕ | – |

Best χ² = 100.3, median χ² = 105.6 for 122 transits.

![MCMC posterior for Kepler-88 c](docs/images/kepler88_mcmc.png)

**What this shows:**

- **The mass agrees with the published value** to about one standard deviation,
  from transit times alone, with a 1% error bar.
- **The period agrees** to 0.002 d (about 1.5 standard deviations).
  \* This row was first reported as 22.2755 d, 8σ from the published value.
  That number came from a bookkeeping bug, not from the physics (section 15).
- **These are statistical errors for the two-planet model** with the stellar
  mass fixed at 0.99 M☉. Uncertainty in the star's mass, or a third planet
  (Kepler-88 d), would widen them.

### 11. One command: network first guess, then the physics check

```bash
uv run umbra infer models/kepler88_conv_online/posterior.pt examples/data/kepler88b.ecsv \
    --config configs/kepler88.yaml --report examples/data/kepler88_infer_check.json
```

`umbra infer` now runs the physics check by default (`--no-check` skips it):
the network's draws are grouped by period-ratio family, the best draws of each
family are refitted with the exact N-body likelihood (`umbra.inference.check`),
and the verdict comes from that fit, not from the network's weights.

```text
physics check (exact N-body fit of each period-ratio family)...
  family  network       chi2  status
  2:1       28.2%       99.8  best
  5:2        0.7%   105334.4  excluded
  3:1       68.9%     1463.1  excluded
  other      2.1%    30605.4  excluded
best fit (2:1): companion 211.5 M_earth, period ratio 2.0403, e 0.058; chi2 99.8 for 122 transits (p = 0.83)
VERDICT: 2:1 confirmed; every other family is excluded by more than delta chi2 = 25.
```

64 s on 16 cores. The verdict is one of:

- **confirmed**: the best family fits within the error bars (χ² p-value > 0.001)
  and every other family is worse by Δχ² > 25;
- **ambiguous**: another family is within Δχ² = 25 of the best;
- **poor fit**: even the best family misses the data, so something the simulator
  does not model (for example a third planet) is likely.

### 12. Benchmarks: Kepler-396 and Kepler-51

Kepler-88 is one star. To see how umbra behaves elsewhere, it was run on two
more systems whose companions are published:

- **Kepler-396** (43.0 d planet b, companion c at 88.5 d, period ratio 2.06):
  a clean two-planet system, the "should work" case.
- **Kepler-51** (45.2 d planet b, plus planets c, d and e): four planets, so
  umbra's two-planet model is too simple on purpose. This is the "should
  fail, and say so" case.

```bash
uv run python examples/benchmarks_data.py              # Holczer 2016 times + error bars
uv run umbra simulate --config configs/benchmarks.yaml              # 20k (validation only)
uv run umbra simulate --config configs/benchmarks.yaml --n 300 --seed 1396
uv run umbra train data/simulations/sims_20000_seed396.npz --config configs/benchmarks.yaml \
    --fresh-per-epoch 54000
uv run umbra validate models/benchmarks/posterior.pt data/simulations/sims_300_seed1396.npz \
    --config configs/benchmarks.yaml --plot docs/images/benchmarks/calibration.png
uv run umbra infer models/benchmarks/posterior.pt examples/data/kepler396b.ecsv \
    --config configs/benchmarks.yaml --report examples/data/kepler396_infer_check.json
uv run umbra infer models/benchmarks/posterior.pt examples/data/kepler51b.ecsv \
    --config configs/benchmarks.yaml --report examples/data/kepler51_infer_check.json
uv run python examples/benchmarks_published_start.py \
    --results examples/data/benchmarks_published_start.json
```

**Setup.** Both planets b have similar periods (43 and 45 d) and similar stars,
so one amortized model covers both (`configs/benchmarks.yaml`): train once, then
apply to each star in seconds. It uses the conv embedding with fresh simulations
every epoch (section 5), 200 epochs in 1 h 46 min. The simulated noise is drawn
from these two planets' real per-transit error bars
(`examples/data/benchmark_sigmas.ecsv`, written by `examples/benchmarks_data.py`
from the Holczer et al. 2016 times). The companion prior is the same broad one
as for Kepler-88, so the published answer is not built in.

![Calibration of the benchmark model](docs/images/benchmarks/calibration.png)

The calibration gate **passed**: on 300 simulated test systems, the 50% / 68% /
95% intervals contain the truth 43–54% / 62–73% / 94–96% of the time for all
9 parameters. So the network is honest about its uncertainty
*on simulations*; the question is what happens on real stars.

**Results.** χ² measures how far the model's transit times are from the
measured ones, in units of the error bars. A good fit has χ² close to the
number of transits minus the number of fitted parameters (the "expected"
column); much larger means the model misses the data.

| Kepler-396 b (31 transits, expected χ² ≈ 23) | χ² |
|---|---|
| Constant period (no companion) | 4974 |
| Family 2:1 | 78.1 |
| Family 5:2 | 74.3 |
| Family 3:1 | 74.5 |
| Family other (best: ratio 1.40, 1 M⊕) | 68.5 |
| Started from the published solution (ratio 2.06, 17.9 M⊕) | 75.9 |
| **Verdict** | **poor fit** |

| Kepler-51 b (30 transits, expected χ² ≈ 22) | χ² |
|---|---|
| Constant period (no companion) | 856 |
| Family 2:1 | 146.4 (excluded) |
| Family 5:2 (best: ratio 2.58, 5.3 M⊕) | 69.3 |
| Family 3:1 | 97.0 (excluded) |
| Family other | 86.4 |
| Started from the published solution (ratio 1.89) | 89.8 |
| **Verdict** | **poor fit** |

**What this shows:**

- **A companion is clearly there.** For Kepler-396 a constant period gives
  χ² ≈ 5000; any companion brings it down to ~70. The timing variations are
  real and large.
- **But planet b's times alone cannot say which companion.** On Kepler-396
  every family, including the published one, lands within a few χ² of the
  others, and all are about three times the expected value. The published
  solution was not found by timing b alone: that fit also used the transit
  times of planet c itself, which pin down c's period directly. umbra sees
  one planet only, so many companions explain b's wiggles about equally well
  (or equally badly).
- **"Poor fit, can't tell" is the right answer here.** The check does not
  pretend: it reports that no family fits within the error bars instead of
  picking the network's favourite (3:1, 56%). For a tool meant to be trusted,
  an honest "I can't tell" beats a confident wrong answer.
- **Kepler-51 shows the failure state working.** With four planets the
  two-planet model cannot fit (best χ² 69 for an expected 22), and the
  verdict says so and points to an unmodelled planet. This is the case the
  "poor fit" verdict exists for.

**Why no MCMC.** MCMC (section 10) gives error bars around a fit. When the
fit itself misses the data, those error bars would be precise-looking numbers
for the wrong model, so MCMC was skipped for both stars.
`examples/mcmc_from_check.py` is the general version of the Kepler-88 script:
it starts from any `umbra infer --report` file and was smoke-tested on
Kepler-88. It is ready for the next star that gets a "confirmed" verdict.

The two follow-ups this suggested (error inflation, and fitting both planets'
transit times) are sections 13 and 14.

### 13. Jitter: are the error bars too small, or is something missing?

```bash
uv run umbra infer models/benchmarks/posterior.pt examples/data/kepler396b.ecsv \
    --config configs/benchmarks.yaml --jitter --report examples/data/kepler396_infer_jitter.json
```

A "poor fit" has two possible causes: the model is missing something (another
planet), or the quoted error bars are too small. Published timing errors are
often optimistic. `--jitter` (also a checkbox in the UI) tests the second:

1. For each family's best fit, umbra fits one extra error *s* (the "jitter"),
   added to every error bar: σ² → σ² + s². It picks the *s* that makes the
   data most probable.
2. Families are then compared by −2 log L instead of χ². Inflating the errors
   always lowers χ², but −2 log L also charges for it (the Σ log σ² term), so a
   family can't win just by asking for bigger error bars.
3. Whether the best family fits is judged by the *shape* of what is left: a
   Lomb–Scargle periodogram of the residuals. White noise means the error bars
   were just too small. A periodic pattern (false-alarm probability < 0.001)
   means a real signal the model misses.

| Star | Jitter needed | Families within Δ = 25 | Pattern left? (false-alarm probability) | Verdict |
|---|---|---|---|---|
| Kepler-88 | 0 min | 2:1 only | no (0.65) | **2:1 confirmed** |
| Kepler-396 | 1.8 min | all four | **yes (0.0002)** | **poor fit** |
| Kepler-51 | 1.8 min | all four | no (0.5) | **ambiguous** |

**What this shows:**

- **Kepler-88 needs no jitter.** Its error bars are honest, and the answer is unchanged.
- **Kepler-396: small error bars are not the whole story.** Even with 1.8 min
  of extra error, b's residuals keep a periodic pattern. The best b-only fit
  misses something real (section 14 shows what).
- **Kepler-51 becomes "ambiguous", not "confirmed".** With modest jitter its
  residuals look like noise, but every family fits about equally well. So umbra
  still won't name a companion for a four-planet system. That is the honest answer.

### 14. Both planets transit: the joint fit (Kepler-396)

```bash
uv run umbra infer models/benchmarks/posterior.pt examples/data/kepler396b.ecsv \
    --config configs/benchmarks.yaml --companion-times examples/data/kepler396c.ecsv \
    --report examples/data/kepler396_joint.json
```

In Kepler-396, the companion c transits too, so its own 13 transit times are
measured (`examples/benchmarks_data.py` now also writes `kepler396c.ecsv`).
`--companion-times` fits both planets together:

- **The period ratio is no longer a guess.** It comes straight from the two
  measured periods (88.515 / 42.993 = 2.0588). The network's period-ratio families
  are not needed.
- **c's phase is pinned by its transits,** so each start scans c's position on
  its orbit before the local fit.
- **c's times are fitted as they are,** with no linear trend removed. Its period
  and phase are what we want to learn, not nuisances.
- **Starts:** 8 network draws plus a grid of masses on near-circular orbits;
  the best fit wins.

On simulated data from a known two-planet system, this recovers the true
period ratio from a wrong start (3:1) and fits to the noise level (a slow test
in `tests/unit/test_likelihood.py`).

| Kepler-396, both planets (31 + 13 transits, expected χ² ≈ 36) | χ² | Masses b / c [M⊕] | Verdict |
|---|---|---|---|
| Joint fit | 628 | 2.6 / 2.0 (e_c = 0.17) | poor fit |
| Joint fit with jitter (4.9 min) | 43 | 2.4 / 1.9 | fits (pattern left: 0.009) |
| Published (Xie 2014) | – | 75.5 / 17.9 | – |

**What this shows:**

- **A bad catalog point was hiding here.** The first joint fits gave χ² ≈
  20,000. The cause was c's first transit: Holczer flags it (`f_O-C = *`), and its
  O−C is exactly −230.0000 min with a 0.8 min error, a fit that hit a limit.
  umbra now drops flagged rows when reading Holczer times. This affects none of
  the three b planets used so far, but does affect some catalog KOIs.
- **Two planets' TTVs pin the period ratio, but not the masses.** The fit
  prefers low masses with eccentric orbits. The published solution (75.5 and
  17.9 M⊕) fits these 44 times worse in umbra's model: starting there, the fit
  moves away to ≈ 8 M⊕ each with χ² ≈ 1,900. Near resonance, TTVs trade mass
  against eccentricity; published fits often break that trade-off with extra
  assumptions or data. With only transit times, umbra can't, and says so.
- **c's times need about 5 min of extra error** with this model, against quoted
  errors of 0.8 min. Either the quoted errors are optimistic, or something more
  is going on (mutual inclination, a third body), which umbra's coplanar
  two-planet model leaves out.

### 15. Which period? Kepler-88 c

```bash
uv run python examples/kepler88_period_definitions.py \
    --results examples/data/kepler88_period_definitions.json
```

The MCMC (section 10) reported Kepler-88 c's period as 22.2755 d, 0.011 d (8σ)
from the published 22.2649 d. The guess was that the two use different
definitions of "period". Near a resonance, a planet's instantaneous (osculating)
period wobbles through the TTV cycle, and it also depends on the coordinates
used. This script takes the best MCMC solution and computes c's period every way:

| Definition (best MCMC solution) | Kepler-88 c [d] |
|---|---|
| Osculating at the start of the Kepler data, Jacobi coordinates (umbra's θ) | 22.2668 |
| Same, star-centred coordinates | 22.2686 |
| Osculating, range over the Kepler baseline | 22.245 – 22.271 |
| Osculating, averaged over the baseline | 22.2616 |
| Mean motion (what a long run of transits would show) | 22.2598 |
| **Published** | **22.2649** |
| Section 10 as first reported | 22.2755 |

**What this shows:**

- **The 0.011 d gap was a bug, not physics.** Every proper definition lands
  within 0.006 d of the published value. The reported 22.2755 d was computed as
  period ratio × b's *mean* transit spacing (10.953 d). But the fit rescales both
  periods to match the data, and b's *osculating* period is 10.914 d. Using the
  period actually simulated gives 22.2668 d, 1.5σ from the published value.
- **Fixed in code.** The MCMC scripts now take the companion period from the
  simulated system (`companion_periods` in `umbra.inference.likelihood`), and a
  test checks it recovers the true osculating period of simulated data.
- **The definition still matters at this precision.** The definitions spread
  over 0.009 d, about 7 error bars. So a quoted period near resonance means little
  without saying which one it is. umbra reports the osculating Jacobi period at
  the start of the Kepler data.

### 16. Catalog run: 84 Holczer TTV planets with periods of 10–30 d

```bash
uv run python examples/catalog_data.py --band 10 30      # transit times + stellar masses
C=configs/catalog_10_30.yaml
uv run umbra simulate --config $C
uv run umbra simulate --config $C --n 300 --seed 2030
uv run umbra train data/simulations/sims_20000_seed1030.npz --config $C
uv run umbra validate models/catalog_10_30/posterior.pt data/simulations/sims_300_seed2030.npz \
    --config $C --plot docs/images/catalog/calibration_10_30.png
uv run python examples/catalog_run.py --model models/catalog_10_30/posterior.pt \
    --config $C --results examples/data/catalog/results_10_30.json
```

Holczer et al. (2016) list 260 KOIs with significant TTVs. Their periods span 0.9–284 d,
too wide for one amortized model, so the run works in period bands. This first band
(10–30 d) has 84 KOIs, all with a stellar mass in the NASA Exoplanet Archive and at
least 20 transits. One model was trained for the whole band (prior: period ratio 1.2–4,
stellar mass 0.45–1.4 M☉, timing errors drawn from the band's own catalog errors). It
stopped at epoch 142 and passed the calibration gate
([plot](docs/images/catalog/calibration_10_30.png)). Then every KOI got 2,000 network
draws and the physics check with jitter: about 36 s per KOI, 50 min in all.

| Verdict | KOIs |
|---|---|
| confirmed | 5 |
| ambiguous | 78 |
| poor fit | 1 |

**Validation against known planets.** For each KOI the run also records the period
ratios of the other KOIs around the same star (archive cumulative table, false
positives excluded). 35 KOIs have a known neighbour with a ratio inside the prior
(1.2–4). In 5 of them umbra's best fit lands within 3% of that ratio:

| KOI | Planet | Verdict | Best fit ratio | Known neighbour's ratio |
|---|---|---|---|---|
| 806.03 | Kepler-30 b | confirmed (2:1) | 2.054 | 2.058 |
| 377.01 | Kepler-9 b | ambiguous (2:1) | 2.031 | 2.021 |
| 520.01 | Kepler-176 c | ambiguous (2:1) | 2.020 | 2.018 |
| 1215.01 | Kepler-277 b | ambiguous (2:1) | 1.908 | 1.906 |
| 152.02 | Kepler-79 c | ambiguous (2:1) | 1.958 | 1.901 |

**Is that better than guessing?** Not by the simplest test. Many Kepler pairs sit near
2:1, so a dumb rule ("the companion is always at ratio 2.0") is a hard baseline. Over
the same 35 KOIs, matching within 3% of any known neighbour
(`examples/catalog_baseline.py`):

| Guess | Matches (of 35) |
|---|---|
| Always 2.0 | **10** |
| Always 1.5 | 4 |
| Always 2.5 or 3.0 | 1 each |
| Uniform random ratio in 1.2–4 (expected) | 1.9 |
| umbra's ratios, shuffled between KOIs (mean of 5,000) | 2.2 (umbra ≥ 5 in 6% of shuffles) |
| **umbra's best fit** | **5** |

So umbra's best fit beats a random guess, only marginally beats its own ratios
shuffled, and loses to "always 2:1". The fairer reading uses the families, not the
single best fit: in 18 cases a known neighbour sits inside one of umbra's resonant
families (2:1, 5:2 or 3:1, ±0.15). umbra **never excluded** that family (0 of 18) and
ranked it best in 8. But umbra excludes few families anywhere (13 of 140), so "never
wrong" is weak evidence too.

**Candidates and misses.**

- **Kepler-88 b** (KOI-142.01) is confirmed at 2:1, ratio 2.04, as in section 11;
  its companion does not transit, so it has no "known neighbour" in this table.
- **Kepler-247 d** (KOI-884.02) is confirmed at 3:1 (ratio 2.93, 11.8 min jitter). Its
  only known neighbours are inner planets (ratios 0.46 and 0.16), so the fitted outer
  companion at about 59 d would be non-transiting. But the fit puts that companion at
  1,000 M⊕, the top edge of the prior, so this is a lead for a targeted model and
  MCMC, not a detection.
- **Kepler-11 c** (KOI-157.01) is "confirmed" at 5:2, ratio 2.61, but needs 18.6 min of
  jitter in a six-planet system; the nearest known ratio is 2.46. This is a two-planet
  model absorbing several planets' pull, not a detection.
- **Kepler-26 b** (KOI-250.01) is confirmed in the "other" family at ratio 3.47; the
  known neighbour is at 3.81. Again a four-planet system.
- **Kepler-307 c** (KOI-1576.02) is the one poor fit: residual false-alarm probability
  0.00015, so a two-planet model misses a signal.

**What this shows:**

- **Most catalog KOIs are "ambiguous", and that is the honest answer.** With ~10 min
  timing errors and a few dozen transits, two or more period-ratio families fit
  equally well (as section 9 found for Kepler-88 in simulation). The check refuses to
  pick one rather than inventing a companion.
- **It rarely commits, and when it does it is hit and miss.** Of the five "confirmed"
  KOIs, three can be checked against a known neighbour: Kepler-30 b is right (2.054 vs
  2.058); Kepler-11 c and Kepler-26 b are not. Three of the close matches in the table
  above are *ambiguous* KOIs whose best fit happened to land right.
- **It does not beat the 2:1 prior yet.** The best-fit ratio alone does worse than
  "always guess 2:1". What umbra adds is safety, not discovery: it never ruled out a
  family where a real neighbour sits, and when it does land on the right family the
  ratio is precise (0.1–0.5% for Kepler-9 b, 176 c, 277 b, 30 b).
- **Multi-planet systems break the two-planet model**, as expected: the large jitters
  and off-ratio "confirmed" fits are in systems with three or more planets.
- **The Holczer flag fix (`f_O-C = *`, section 14) matters here**: flagged transits are
  dropped for every catalog KOI, so the inputs differ from the raw table.

Results: `examples/data/catalog/results_10_30.json` (one row per KOI: verdict, best
family and companion, jitter, residual false-alarm probability, known neighbours).

### 17. Trusting the simulator: the analytic TTV formula

```bash
uv run python examples/lxw_check.py --results examples/data/lxw_check.json
```

Near a first-order resonance (2:1, 3:2, ...), Lithwick, Xie & Wu (2012) give the TTVs
in closed form: sinusoids at the "super-period" 1 / |j/P′ − (j−1)/P|, with amplitudes
proportional to the other planet's mass and to 1/Δ, where Δ is the fractional distance
from resonance. The script simulates Earth-mass pairs near 2:1 and 3:2 with both of
umbra's simulators, fits each planet's transit times with a line plus a sinusoid at the
super-period, and divides the fitted amplitude by the formula's.

| Δ | 2:1 inner | 2:1 outer | 3:2 inner | 3:2 outer |
|---|---|---|---|---|
| −0.04 | 1.15 | 1.35 | 1.30 | 1.39 |
| −0.02 | 1.09 | 1.20 | 1.18 | 1.20 |
| +0.01 | 0.92–0.97 | 0.83–0.93 | 0.74–0.87 | 0.76–0.87 |
| +0.02 | 0.92–0.94 | 0.82–0.88 | 0.86–0.87 | 0.84–0.85 |
| +0.04 | 0.88 | 0.71–0.74 | 0.79–0.80 | 0.74–0.76 |
| +0.08 | 0.79 | 0.53 | 0.60–0.67 | 0.56–0.59 |

(simulated ÷ analytic amplitude; circular starts, 1 and 3 M⊕)

**What this shows:**

- **The simulators agree with each other to 0.0001 s** on identical systems (REBOUND and
  TTVFast give the same amplitudes in every case).
- **They agree with the formula where the formula is exact.** As Δ → 0 the ratio goes
  to 1: within about 10% at |Δ| ≤ 0.02 (median 0.99 inner, 0.98 outer).
- **The drift with Δ is the formula's, not the simulators'.** It is smooth, the same for
  both masses and both simulators, and in the direction expected from the formula's
  coefficients f and g, which are their Δ → 0 limits. Real Kepler pairs typically sit at
  Δ ≈ 0.01–0.05, so the formula is good to 10–30% there, which is why umbra simulates
  instead.
- **First attempt, kept as a lesson:** with 10–30 M⊕ planets started on circular orbits
  the ratios scattered from 0.25 to 1.9. A circular start is not zero *free*
  eccentricity; the forced eccentricity (∝ μ/Δ) enters through a 1/Δ² term. Keeping the
  masses small removes it.
- A unit test now checks one case (Earth masses, Δ = 0.02 from 2:1, within 15%).

### 18. Simulated test catalog: scoring umbra where the answer is known

```bash
uv run python examples/sim_catalog.py --model models/catalog_10_30/posterior.pt \
    --config configs/catalog_10_30.yaml --results examples/data/catalog/sim_10_30.json
uv run python examples/sim_catalog.py --summary examples/data/catalog/sim_10_30.json
```

Section 16 could only score umbra against known neighbours, which may not be the planets
causing the TTVs. Here every answer is known. Each of the 84 catalog KOIs serves as a
template (its real epochs, error bars, period and stellar mass); the script plants a
companion drawn from the band's prior (uniform period ratio 1.2–4), simulates the transit
times, adds noise with the real error bars, and runs exactly the catalog pipeline. Two
injections per KOI, 168 in all, about 30 s each. "S/N" is the strength of the planted
TTV signal (square root of its χ² against a straight-line ephemeris).

| S/N | Injections | Confirmed (right) | Best family right | True family excluded | Poor fit |
|---|---|---|---|---|---|
| < 3 (no detectable signal) | 88 | 0 | 36 | 0 | 1 |
| 3–10 | 28 | 1 (1) | 14 | 0 | 0 |
| 10–30 | 20 | 4 (4) | 11 | 0 | 0 |
| > 30 | 32 | 6 (5) | 16 | 3 | 6 |

**What this shows:**

- **"Confirmed" is mostly trustworthy.** 11 confirmations, 9 with the right period ratio,
  and those to 0.1%. The two wrong ones are both strong signals: a 3:1 truth confirmed as
  2:1 (S/N 850), and a 1.57 truth confirmed as 2.75 (same "other" label, wrong ratio).
- **Recall is low.** Only 10 of the 52 signals with S/N ≥ 10 are confirmed; most stay
  "ambiguous" even when the signal is strong. Weak signals (S/N < 3) are never confirmed,
  as they should not be.
- **Strong signals expose a search failure.** At S/N > 30, 6 of 32 come back "poor fit"
  and 3 have the true family excluded. The data come from a two-planet system in the
  model's own prior, so the true solution has χ² ≈ N; a poor fit means neither the
  network draws nor the refinement found it. This is the clearest thing to fix: more
  draws, or refinement started in every family, for strong signals.
- **Baselines.** The best family is right in 77 of 168 (46%). On this simulated prior
  "always 2:1" is right only 19 times, but "always other" is right 111 times, because a
  uniform ratio prior puts two thirds of companions outside the resonant windows. On
  real Kepler pairs, which crowd near resonances, the 2:1 guess is the stronger baseline
  (section 16). Neither baseline can ever "confirm" anything, though, while umbra's
  confirmations are mostly right.

## Web UI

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
├── examples/kepler88_likelihood.py  # exact-likelihood check of the network posterior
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
- ✅ **Fast simulator:** TTVFast backend (~10× faster than REBOUND), started from
  REBOUND's initial state so both agree to < 0.3 min (was up to ~1 h); 60k systems in ~42 s on 16 cores.
- ✅ **Realism:** measured per-transit timing errors, eccentric transiting planet,
  mean-vs-osculating period handled explicitly.
- ✅ **Posterior-guided TESS search** (forecast → stack at predicted times →
  empirical false-alarm probability).
- ✅ **Web UI** (`umbra ui`) and run records with progress/ETA.
- ✅ **Sequential inference (TSNPE)** for single targets, with per-round checkpoints
  and local calibration; on Kepler-88 it narrows the posterior by 10–20%.
- ✅ **Sequence-aware embeddings** (`training.embedding: conv | transformer`): conv fits
  simulations better (val. loss −5.16 vs −4.80) but does not sharpen Kepler-88.
- ✅ **Exact-likelihood check** of network posteriors (χ², importance weights, per-mode
  refits): on Kepler-88 only the published 2:1 solution fits (χ² 110 vs ≥ 1,500).
- ✅ **Fresh simulations every epoch** (`training.fresh_simulations_per_epoch`): removes
  overfitting and improves val. loss to −6.79, but Kepler-88 still leans to 3:1 over 2:1.
- ✅ **Injection test** on Kepler-88's real cadence: the network's 2:1/3:1 split does not
  depend on the truth, so the limit is the network's resolution, not the simulator.
- ✅ **MCMC error bars** (`umbra.inference.mcmc`): Kepler-88 c = 211.9 ± 1.8 M⊕
  (published 214.1), e = 0.0581 ± 0.0004.
- ✅ **Physics check in `umbra infer`**: every answer is refitted with the exact likelihood
  and reported as confirmed / ambiguous / poor fit (Kepler-88: 2:1 confirmed).
- ✅ **Benchmarks on Kepler-396 and Kepler-51**: one calibrated model for both; the
  check reports "poor fit" for each instead of guessing (one planet's times are not
  enough for Kepler-396; Kepler-51 has four planets).
- ✅ **Physics check in the web UI**: the Hidden planet page shows the verdict before the
  network's first guess, and says plainly when a fit should not be quoted.
- ✅ **Jitter option** (`--jitter`): tells optimistic error bars apart from a missing
  signal, using a periodogram of the residuals.
- ✅ **Joint fit when the companion transits** (`--companion-times`): Kepler-396's period
  ratio comes out at 2.0588, but its masses stay degenerate with eccentricity.
- ✅ **Kepler-88 c period explained**: the 0.011 d gap was a bookkeeping bug; the
  corrected 22.2668 d is 1.5σ from the published value.
- ✅ **Holczer outlier flags** (`f_O-C = *`) are now respected.
- ✅ **Simulated test catalog** (section 18): umbra's "confirmed" is right 9 times in
  11, but it confirms few strong signals and its search misses some of them.
- ✅ **Simulator vs analytic TTVs** (section 17): REBOUND and TTVFast match each other
  exactly and the Lithwick–Xie–Wu formula to ~10% near resonance.
- ✅ **Catalog run, first band** (section 16): 84 Holczer TTV KOIs with periods of
  10–30 d; 5 confirmed, 78 ambiguous, 1 poor fit; best fits match known neighbours'
  ratios in 5 systems, fewer than "always guess 2:1" (10); never excluded a
  true family; one lead for a non-transiting companion (Kepler-247).
- ✅ **Installable package** (`umbra-ttv` on PyPI, released from GitHub by tag): works outside a source
  checkout (built-in default config, `umbra --version`); CI builds the wheel and runs it.
- ✅ **Checkpoint/resume** for training (`umbra train --resume`), tested to
  reproduce uninterrupted runs exactly.

### Planned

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
   Kepler-88 (section 10) and the physics check on Kepler-396 and Kepler-51
   (section 12, both "poor fit"), jitter (section 13) and the joint fit (section 14).
   Nested sampling, and MCMC on the joint fit to map Kepler-396's mass–eccentricity
   trade-off, are still to do.
6. **Brighter TESS targets.** Use the guided search where TESS per-transit SNR is
   higher, to extend baselines to 15 years.
7. **Catalog run.** Apply to the ~260 KOIs with significant TTVs in Holczer et al.
   2016 and to the new signals in the 2025 MNRAS and Nabbie et al. 2026 catalogs.
   *Partly done:* the 10–30 d band (section 16): safe but not yet better than a 2:1
   prior. To make it informative: transit durations (item 1) and a three-planet model
   for multi-planet systems; then the other period bands and a Kepler-247 d follow-up.
   The simulated catalog (section 18) adds a fix that comes first: for strong signals,
   start the refinement in every family so the search does not miss the true solution.
8. **Release** the model and posterior catalog on Hugging Face (model card + dataset).

**Engineering**

9. **UI:** start simulate/train jobs from the Models page with live progress; host
    a read-only demo on Hugging Face Spaces.
10. **Data versioning:** checksums (DVC or a manifest) for `data/` and released models.
11. **Docs site:** mkdocs-material on GitHub Pages, built from this README and docstrings.
12. **Tests:** property-based tests (Hypothesis) for features and ephemeris fitting;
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
