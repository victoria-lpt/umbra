# TTV Companion Finder research log

The full record of what was tried, what worked and what did not, in order. Each section has the commands to reproduce it. The [README](https://github.com/victoria-lpt/umbra#readme) has the short version.
Commands below use the old command name `umbra`, which still works as an alias of `ttvcompanion`; one-off scripts are in `examples/research/`.

## Contents

- [1. Measuring transit times from real light curves](#1-measuring-transit-times-from-real-light-curves)
- [2. Training a targeted, calibrated model](#2-training-a-targeted-calibrated-model)
- [3. Result: the hidden planet](#3-result-the-hidden-planet)
- [4. Sequential inference: sharper, but not sharp enough](#4-sequential-inference-sharper-but-not-sharp-enough)
- [5. Sequence-aware embedding: better network, same posterior width](#5-sequence-aware-embedding-better-network-same-posterior-width)
- [6. Exact-likelihood check: the modes are not physics](#6-exact-likelihood-check-the-modes-are-not-physics)
- [7. Simulator check: TTVFast now agrees with REBOUND](#7-simulator-check-ttvfast-now-agrees-with-rebound)
- [8. TESS: honest negative result](#8-tess-honest-negative-result)
- [9. Injection test: the network cannot tell 2:1 from 3:1](#9-injection-test-the-network-cannot-tell-21-from-31)
- [10. MCMC: error bars for Kepler-88 c](#10-mcmc-error-bars-for-kepler-88-c)
- [11. One command: network first guess, then the physics check](#11-one-command-network-first-guess-then-the-physics-check)
- [12. Benchmarks: Kepler-396 and Kepler-51](#12-benchmarks-kepler-396-and-kepler-51)
- [13. Jitter: are the error bars too small, or is something missing?](#13-jitter-are-the-error-bars-too-small-or-is-something-missing)
- [14. Both planets transit: the joint fit (Kepler-396)](#14-both-planets-transit-the-joint-fit-kepler-396)
- [15. Which period? Kepler-88 c](#15-which-period-kepler-88-c)
- [16. Catalog run: 84 Holczer TTV planets with periods of 10–30 d](#16-catalog-run-84-holczer-ttv-planets-with-periods-of-1030-d)
- [17. Trusting the simulator: the analytic TTV formula](#17-trusting-the-simulator-the-analytic-ttv-formula)
- [18. Simulated test catalog: scoring the finder where the answer is known](#18-simulated-test-catalog-scoring-the-finder-where-the-answer-is-known)
- [19. Kepler-396: degeneracy or worse fit? Mass profile and nested sampling](#19-kepler-396-degeneracy-or-worse-fit-mass-profile-and-nested-sampling)
- [20. Kepler-396: a third planet](#20-kepler-396-a-third-planet)
- [21. Transit durations: is there enough signal?](#21-transit-durations-is-there-enough-signal)
- [22. Transit durations in the exact fit: Kepler-88 and Kepler-396](#22-transit-durations-in-the-exact-fit-kepler-88-and-kepler-396)
- [23. Kepler-396: is the Hill pre-filter too strict?](#23-kepler-396-is-the-hill-pre-filter-too-strict)
- [24. Warning: "another planet is likely"](#24-warning-another-planet-is-likely)

## Real data: Kepler-88

Kepler-88 b (KOI-142.01) is the "king of TTVs": its transits arrive up to
**12 hours** early or late. The cause, Kepler-88 c, never transits; it was
found from these timings alone (Nesvorný et al. 2013). That makes it the
honest test: **can the finder recover a known hidden planet from real Kepler data,
without being told the answer?** The companion prior is broad (0.3–1000 M⊕,
period ratio 1.2–3.5); published values are used only for comparison.

### 1. Measuring transit times from real light curves

```bash
uv run umbra measure "KOI-142 b" --koi 142.01 --mission kepler --out examples/data/kepler88b.ecsv
```

![Measured O−C of Kepler-88 b](images/kepler88_oc.png)

**122 transits** measured from 18 quarters of Kepler long-cadence data
(7 MB download, 260 MB peak RAM, ~1 min). Against the published catalogue of
Holczer et al. 2016 the median difference is **2.6 min**, within the
**3.7 min** median timing error. A matched-filter search finds each transit
even when it is hours off schedule:

![Three measured transits with fits](images/kepler88_transits.png)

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

![Calibration: empirical vs nominal coverage](images/kepler88_calibration.png)

### 3. Result: the hidden planet

```bash
uv run umbra infer models/kepler88/posterior.pt examples/data/kepler88b.ecsv --config configs/kepler88.yaml --no-check
uv run python examples/kepler88.py      # all figures + examples/data/kepler88_results.json
```

![Posterior for the hidden planet vs published Kepler-88 c](images/kepler88_posterior.png)

| | TTV Companion Finder (median, 68%) | Published Kepler-88 c |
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

![Posterior predictive check on the Kepler data](images/kepler88_predictive.png)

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

![Sequential posterior for the hidden planet](images/tsnpe/kepler88_posterior.png)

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

![Conv-embedding posterior for Kepler-88](images/conv/kepler88_posterior.png)
![Online-trained conv posterior for Kepler-88](images/conv_online/kepler88_posterior.png)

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

![Best fit in each period-ratio mode](images/kepler88_modes.png)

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
uv run python examples/research/kepler88_injection.py --model models/kepler88_conv_online/posterior.pt \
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
uv run python examples/research/kepler88_mcmc.py --fits examples/data/kepler88_likelihood_conv_online.json \
    --results examples/data/kepler88_mcmc.json --plot docs/images/kepler88_mcmc.png
```

Starting from the best exact 2:1 fit, an ensemble MCMC (`umbra.inference.mcmc`,
built on `emcee`) samples the exact posterior p(θ | x) ∝ exp(−χ²/2) × prior.
It samples (√e cos ω, √e sin ω) and the mean longitude instead of (e, ω, mean
anomaly); both changes keep the uniform prior uniform but remove the strong
correlations that make random-walk samplers crawl. 32 walkers × 20,000 steps,
37 min on 16 cores; the chain is 85 autocorrelation times long (converged by
emcee's rule of thumb of 50).

| Kepler-88 c | TTV Companion Finder (median, 68%) | Published |
|---|---|---|
| Mass | **211.9 ± 1.8 M⊕** | 214.1 M⊕ |
| Period ratio P<sub>c</sub>/P<sub>b</sub> | 2.04025 ± 0.00012 | 2.033 |
| Period (osculating, at the start of the Kepler data) | 22.2668 ± 0.0013 d * | 22.2649 d |
| Eccentricity | 0.0581 ± 0.0004 | 0.0572 |
| Kepler-88 b mass | 11.3 ± 1.9 M⊕ | – |

Best χ² = 100.3, median χ² = 105.6 for 122 transits.

![MCMC posterior for Kepler-88 c](images/kepler88_mcmc.png)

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

Kepler-88 is one star. To see how the finder behaves elsewhere, it was run on two
more systems whose companions are published:

- **Kepler-396** (43.0 d planet b, companion c at 88.5 d, period ratio 2.06):
  a clean two-planet system, the "should work" case.
- **Kepler-51** (45.2 d planet b, plus planets c, d and e): four planets, so
  the finder's two-planet model is too simple on purpose. This is the "should
  fail, and say so" case.

```bash
uv run python examples/research/benchmarks_data.py              # Holczer 2016 times + error bars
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
uv run python examples/research/benchmarks_published_start.py \
    --results examples/data/benchmarks_published_start.json
```

**Setup.** Both planets b have similar periods (43 and 45 d) and similar stars,
so one amortized model covers both (`configs/benchmarks.yaml`): train once, then
apply to each star in seconds. It uses the conv embedding with fresh simulations
every epoch (section 5), 200 epochs in 1 h 46 min. The simulated noise is drawn
from these two planets' real per-transit error bars
(`examples/data/benchmark_sigmas.ecsv`, written by `examples/research/benchmarks_data.py`
from the Holczer et al. 2016 times). The companion prior is the same broad one
as for Kepler-88, so the published answer is not built in.

![Calibration of the benchmark model](images/benchmarks/calibration.png)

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
  times of planet c itself, which pin down c's period directly. The finder sees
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

1. For each family's best fit, the finder fits one extra error *s* (the "jitter"),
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
  residuals look like noise, but every family fits about equally well. So the finder
  still won't name a companion for a four-planet system. That is the honest answer.

### 14. Both planets transit: the joint fit (Kepler-396)

```bash
uv run umbra infer models/benchmarks/posterior.pt examples/data/kepler396b.ecsv \
    --config configs/benchmarks.yaml --companion-times examples/data/kepler396c.ecsv \
    --report examples/data/kepler396_joint.json
```

In Kepler-396, the companion c transits too, so its own 13 transit times are
measured (`examples/research/benchmarks_data.py` now also writes `kepler396c.ecsv`).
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
  The finder now drops flagged rows when reading Holczer times. This affects none of
  the three b planets used so far, but does affect some catalog KOIs.
- **Two planets' TTVs pin the period ratio, but not the masses.** The fit
  prefers low masses with eccentric orbits. The published solution (75.5 and
  17.9 M⊕) fits these 44 times worse in the finder's model: starting there, the fit
  moves away to ≈ 8 M⊕ each with χ² ≈ 1,900. Near resonance, TTVs trade mass
  against eccentricity; published fits often break that trade-off with extra
  assumptions or data. With only transit times, the finder can't, and says so.
- **c's times need about 5 min of extra error** with this model, against quoted
  errors of 0.8 min. Either the quoted errors are optimistic, or something more
  is going on (mutual inclination, a third body), which the finder's coplanar
  two-planet model leaves out.

### 15. Which period? Kepler-88 c

```bash
uv run python examples/research/kepler88_period_definitions.py \
    --results examples/data/kepler88_period_definitions.json
```

The MCMC (section 10) reported Kepler-88 c's period as 22.2755 d, 0.011 d (8σ)
from the published 22.2649 d. The guess was that the two use different
definitions of "period". Near a resonance, a planet's instantaneous (osculating)
period wobbles through the TTV cycle, and it also depends on the coordinates
used. This script takes the best MCMC solution and computes c's period every way:

| Definition (best MCMC solution) | Kepler-88 c [d] |
|---|---|
| Osculating at the start of the Kepler data, Jacobi coordinates (the finder's θ) | 22.2668 |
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
  without saying which one it is. The finder reports the osculating Jacobi period at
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
uv run python examples/research/catalog_run.py --model models/catalog_10_30/posterior.pt \
    --config $C --results examples/data/catalog/results_10_30.json
```

Holczer et al. (2016) list 260 KOIs with significant TTVs. Their periods span 0.9–284 d,
too wide for one amortized model, so the run works in period bands. This first band
(10–30 d) has 84 KOIs, all with a stellar mass in the NASA Exoplanet Archive and at
least 20 transits. One model was trained for the whole band (prior: period ratio 1.2–4,
stellar mass 0.45–1.4 M☉, timing errors drawn from the band's own catalog errors). It
stopped at epoch 142 and passed the calibration gate
([plot](images/catalog/calibration_10_30.png)). Then every KOI got 2,000 network
draws and the physics check with jitter: about 36 s per KOI, 50 min in all.

| Verdict | KOIs |
|---|---|
| confirmed | 5 |
| ambiguous | 78 |
| poor fit | 1 |

**Validation against known planets.** For each KOI the run also records the period
ratios of the other KOIs around the same star (archive cumulative table, false
positives excluded). 35 KOIs have a known neighbour with a ratio inside the prior
(1.2–4). In 5 of them the finder's best fit lands within 3% of that ratio:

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
(`examples/research/catalog_baseline.py`):

| Guess | Matches (of 35) |
|---|---|
| Always 2.0 | **10** |
| Always 1.5 | 4 |
| Always 2.5 or 3.0 | 1 each |
| Uniform random ratio in 1.2–4 (expected) | 1.9 |
| TTV Companion Finder's ratios, shuffled between KOIs (mean of 5,000) | 2.2 (the finder ≥ 5 in 6% of shuffles) |
| **TTV Companion Finder's best fit** | **5** |

So the finder's best fit beats a random guess, only marginally beats its own ratios
shuffled, and loses to "always 2:1". The fairer reading uses the families, not the
single best fit: in 18 cases a known neighbour sits inside one of the finder's resonant
families (2:1, 5:2 or 3:1, ±0.15). The finder **never excluded** that family (0 of 18) and
ranked it best in 8. But the finder excludes few families anywhere (13 of 140), so "never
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
  "always guess 2:1". What the finder adds is safety, not discovery: it never ruled out a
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
uv run python examples/research/lxw_check.py --results examples/data/lxw_check.json
```

Near a first-order resonance (2:1, 3:2, ...), Lithwick, Xie & Wu (2012) give the TTVs
in closed form: sinusoids at the "super-period" 1 / |j/P′ − (j−1)/P|, with amplitudes
proportional to the other planet's mass and to 1/Δ, where Δ is the fractional distance
from resonance. The script simulates Earth-mass pairs near 2:1 and 3:2 with both of
the finder's simulators, fits each planet's transit times with a line plus a sinusoid at the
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
  Δ ≈ 0.01–0.05, so the formula is good to 10–30% there, which is why the finder simulates
  instead.
- **First attempt, kept as a lesson:** with 10–30 M⊕ planets started on circular orbits
  the ratios scattered from 0.25 to 1.9. A circular start is not zero *free*
  eccentricity; the forced eccentricity (∝ μ/Δ) enters through a 1/Δ² term. Keeping the
  masses small removes it.
- A unit test now checks one case (Earth masses, Δ = 0.02 from 2:1, within 15%).

### 18. Simulated test catalog: scoring the finder where the answer is known

```bash
uv run python examples/research/sim_catalog.py --model models/catalog_10_30/posterior.pt \
    --config configs/catalog_10_30.yaml --results examples/data/catalog/sim_10_30.json
uv run python examples/research/sim_catalog.py --summary examples/data/catalog/sim_10_30.json
```

Section 16 could only score the finder against known neighbours, which may not be the planets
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
  (section 16). Neither baseline can ever "confirm" anything, though, while the finder's
  confirmations are mostly right.

**Follow-up: can a better search fix the strong-signal failures?** No, not from the
check's side. For every strong-signal injection that failed or stayed ambiguous, the χ²
of the *true* parameters is ≈ N (e.g. 51.8 for 67 transits), so the model is right and
only the search fails. Three fixes were tried on the failed cases and none helped:
500 extra random starts per family, starts at the period ratios implied by the TTV
super-period (Lithwick, Xie & Wu 2012), and a global optimiser (differential evolution,
18,000 evaluations: χ² 900,000 against 52 for the truth, on a 580 M⊕ companion near 2:1).
Even a fit started from the truth with the phase moved by 0.5 rad does not find its way
back. A dense grid (50,688 starts: companion phase × eccentricity × orientation × mass
at every super-period ratio, then refinement) also failed (best χ² 1.4 million): the
nearest super-period ratio, 2.063, is 0.4% from the true 2.055, and at S/N 2000 that is
already far outside the dip. The network's draws do cover the truth (ratio 1.6–3.2,
mass up to 900 M⊕) but not finely enough in phase and eccentricity. For large TTVs the likelihood is a needle in a haystack; finding it is the
network's job, so the next step is on the network side (more training on strong
signals, or a sequential round around each target). The attempted changes were not merged.


### 19. Kepler-396: degeneracy or worse fit? Mass profile and nested sampling

```bash
uv run python examples/research/kepler396_profile.py \
    --plot docs/images/benchmarks/kepler396_profile.png
uv run python examples/research/kepler396_oc_diagnostic.py
uv run python examples/nested_joint.py \
    --plot docs/images/benchmarks/kepler396_nested.png
```

Nested sampling needs the `nested` extra (dynesty): add `--extra nested` to the
`uv sync` line in the README.

Section 14 left a question open. The joint fit of both planets' transit times
pins the period ratio (2.0585) but prefers ~2–3 M⊕ planets on eccentric orbits,
while Xie (2014) gives 75.5 M⊕ (b) and 17.9 M⊕ (c). Is χ² flat along a
mass–eccentricity valley, so that the data cannot choose, or do the published
masses really fit worse? A first MCMC (60k steps) could not answer this: planet
b's eccentricity piled up at the prior limit of 0.2 and the chains did not
converge (autocorrelation up to 1,360 steps). The checks below allow
eccentricities up to 0.4 (`configs/benchmarks_wide_ecc.yaml`) and use the
4.9 min jitter from section 14.

**Mass profile** (`examples/research/kepler396_profile.py`): a 7 × 5 grid of fixed masses
(b: 2–120 M⊕, c: 2–30 M⊕). In each cell every other parameter is refit from 8
starts (eccentricities 0.02 and 0.15, random pericentres, c's mean longitude
kept because its transits pin it). Best χ² per cell (31 + 13 transits):

| m_c \ m_b [M⊕] | 2 | 5 | 10 | 20 | 40 | 75 | 120 |
|---|---|---|---|---|---|---|---|
| 30 | 789 | 631 | 410 | 203 | 253 | 452 | 691 |
| 18 | 721 | 483 | 217 | **125** | 246 | **420** (published) | 528 |
| 10 | 595 | 256 | **76** | 142 | 312 | 435 | 497 |
| 5 | 357 | **61** | 111 | 271 | 394 | 463 | 499 |
| 2 | **56** | 148 | 298 | 400 | 456 | 484 | 500 |

![Profile χ² over the two masses](images/benchmarks/kepler396_profile.png)

**What this shows:**

- **There is a degeneracy, but along m_b ≈ m_c.** χ² stays low along the
  diagonal (56, 61, 76 up to 10 M⊕ each) while the eccentricity drops as the
  masses grow (e_b 0.23 → 0.04): the mass–eccentricity trade-off.
- **The valley does not reach the published masses.** Xie's b is 4.2 times
  heavier than c, off the diagonal; that cell has χ² 420, about 360 worse than
  the best cell.
- **The eccentricity no longer runs to the limit** (highest best-fit e_b 0.23).
- Each cell is a local fit, so its χ² is an upper bound: the best cell gives 56
  where the full joint fit reaches 43. Differences of hundreds are safe; small
  ones are not.

A second MCMC with e ≤ 0.4 (64 walkers × 120k steps) was started and stopped:
the profile shows a long, curved valley, along which an ensemble MCMC started
at one point mixes very slowly. Nested sampling (`examples/nested_joint.py`,
dynesty, 500 live points, 8 free parameters) explores the whole prior at once
instead. The prior is uniform over the config bounds, except that the period
ratio is limited to 2.055–2.062 and c's mean longitude to ±0.15 rad of the
joint fit, since c's own transits pin both.

| Nested sampling (976k likelihood calls, 2.1 h) | median | 68% | 95% |
|---|---|---|---|
| m_b [M⊕] | 3.0 | 2.6–3.4 | 2.2–3.7 |
| m_c [M⊕] | 2.4 | 2.1–2.7 | 1.7–3.0 |
| e_b | 0.15 | 0.14–0.17 | 0.12–0.20 |
| e_c | 0.08 | 0.06–0.09 | 0.05–0.10 |
| P_c [d] | 88.5038 | 88.5027–88.5049 | – |

log Z = −54.4 ± 0.2; best χ² 45.3.

![Nested-sampling posterior of the masses and eccentricities](images/benchmarks/kepler396_nested.png)

- **One compact region.** Nested sampling finds no second mode. The posterior
  covers only the low end of the valley: higher along it, χ² rises by 18 or
  more (5 / 5 M⊕: 61; 10 / 10 M⊕: 76), which costs a factor e⁻⁹ or more in
  likelihood.
- **The degeneracy shows inside it.** The two masses move together, and both
  against b's eccentricity.
- **The published masses are far outside it:** 75.5 M⊕ is 20 times b's 97.5%
  limit, and 17.9 M⊕ is 6 times c's.
- These are the two-planet model's numbers with 4.9 min of jitter. A third
  planet (next section) changes the picture.

**MCMC cross-check** (`examples/mcmc_from_check.py`, 64 walkers × 120k steps,
8 h, `configs/benchmarks.yaml`, same 4.9 min jitter). Run long enough, an
ensemble MCMC started at the joint fit converges: with the first 60k steps
discarded, the chain is more than 50 autocorrelation times long for every
parameter (τ up to 1,570 steps).

| Two planets, Kepler times | MCMC: median (68%) | Nested sampling: median (68%) |
|---|---|---|
| m_b [M⊕] | 2.7 (2.4–3.1) | 3.0 (2.6–3.4) |
| m_c [M⊕] | 2.2 (2.0–2.5) | 2.4 (2.1–2.7) |
| e_b | 0.18 (0.15–0.19) | 0.15 (0.14–0.17) |
| e_c | 0.11 (0.10–0.13) | 0.08 (0.06–0.09) |

The two methods agree within about 1σ and find the same single, compact
region. The MCMC sits slightly lower in mass and higher in eccentricity, along
the trade-off. Its prior caps e_b at 0.2 (nested sampling: 0.4), which trims
the upper tail of e_b a little; nested sampling's 97.5% limit is 0.20, so the
cap matters little.

![MCMC posterior of the masses, c's period and eccentricity](images/benchmarks/kepler396_joint_mcmc_long.png)

**Where the published masses come from** (`examples/research/kepler396_oc_diagnostic.py`):

- **Xie (2014) did not fit the masses freely.** The 75.5 / 17.9 M⊕ are "nominal"
  masses from the analytic Lithwick–Xie–Wu (2012) TTV formula, assuming **zero
  free eccentricity**. Under that assumption, each planet's TTV amplitude gives
  the other planet's mass. Their amplitudes (b 32 min, c 79 min) then force
  m_b / m_c = 4.20, which matches 75.5 / 17.9 = 4.22.
- **The data don't support zero free eccentricity.** Xie's own TTV phases
  (−85° and 111°) are far from what zero free eccentricity predicts. In the
  same paper, the MCMC with free eccentricity puts a 99.7% upper limit of
  22.2 M⊕ on b's mass, well below the nominal 75.5.
- **The finder's N-body fit shows the same thing.** Held at the published masses, it
  fits c's times (χ² 39) but makes b's TTVs half as large as observed (17 vs
  39 min; χ² 381, residuals a smooth wave). Along the valley, eccentricity
  supplies the missing amplitude and the masses come out about equal.
- **A newer fit agrees.** Yeh et al. (2026, arXiv:2611.17667) add TESS transits
  and fit with TTVFast. Their two-planet fit gives b 13.5, c 11.9 M⊕, on
  the finder's m_b ≈ m_c valley, but fits poorly (reduced χ² 13). A third planet,
  d at 144 d (near 3:2 with c, about 4–5 M⊕), brings it to 2.2, with masses of
  about 9 / 4 M⊕ for b / c. That may also be why c's times needed about 5 min
  of jitter in section 14.

![O−C of both planets: best fit, valley, published masses](images/benchmarks/kepler396_oc_diagnostic.png)

![Profile χ² over the two masses](images/benchmarks/kepler396_profile.png)

### 20. Kepler-396: a third planet

```bash
uv run python examples/kepler396_three_planet.py
uv run python examples/research/kepler396_period_d_profile.py
uv run python examples/research/kepler396_tess_times.py
uv run python examples/kepler396_three_planet.py \
    --transits examples/data/kepler396b_kepler_tess.ecsv \
    --companion examples/data/kepler396c_kepler_tess.ecsv \
    --results examples/data/kepler396_three_planet_tess.json \
    --plot docs/images/benchmarks/kepler396_three_planet_tess.png
uv run python examples/research/kepler396_period_d_profile.py \
    --config configs/kepler396_three_planet_wide.yaml \
    --transits examples/data/kepler396b_kepler_tess.ecsv \
    --companion examples/data/kepler396c_kepler_tess.ecsv \
    --search examples/data/kepler396_three_planet_tess.json \
    --periods $(seq 135 2.5 280) $(seq 140 0.5 150) $(seq 188 0.5 205) \
    --label "Kepler + TESS times" \
    --results examples/data/kepler396_period_d_profile_tess.json \
    --plot docs/images/benchmarks/kepler396_period_d_profile_tess.png
```

Sections 14 and 19 left two loose ends. c's times needed ~5 min of extra error,
and b's and c's masses sit on an m_b ≈ m_c valley far below the published
values. Yeh et al. (2026, arXiv 2611.17667) propose a third, non-transiting
planet d at 144 d (4–5 M⊕). The finder can now fit one: an optional `third_planet`
block in the prior adds d's mass, period ratio P_d / P_b, eccentricity,
pericentre and phase (5 parameters). d is coplanar and exterior to c, and does
not need to transit. This is for exact-likelihood fits only; the network is
still two-planet.

**Kepler times only (quoted errors, no jitter):**

| Model | χ² (b + c), 44 times | BIC | Masses b / c / d [M⊕] | P_d |
|---|---|---|---|---|
| Two planets | 615 (287 + 328) | 645 | 2.2 / 1.8 / – | – |
| Three planets | 193 (121 + 72) | 242 | 1.9 / 2.6 / 3.2 | 151 d |

- **d is strongly favoured:** ΔBIC = −403 (Yeh et al.: −483 with TESS).
- **d's period is loose with Kepler alone.** The ten best fits of the first
  search put it at 140–195 d. A profile over d's period
  (`examples/research/kepler396_period_d_profile.py`: 108 fixed periods from 135 to
  200 d, 12 parameters refit at each) is very jagged. Neighbouring periods
  0.25 d apart can differ by hundreds in χ², so the surface has many narrow
  local minima, and each point is only an upper bound. Its best point is
  **157 d, χ² 131**, with heavier inner planets (b 17, c 6.9, d 4.6 M⊕).
  Other dips: 142.25 d (177) and 151 d (193). At Yeh's 144 d it reaches only
  285. With Kepler alone, d's period and the masses are not pinned down.
- **Still not at the noise level.** The best three-planet fit needs 2.75 min of
  jitter (two planets: 4.9 min).
- **The masses are not settled either.** Near 151 d, b and c stay at 2–3 M⊕.
  Near 157 d they rise to 17 / 7 M⊕. Yeh et al. find 9 / 4 with TESS.

**The TESS times decide it.** Nine TESS transit times (b: sectors 14, 15, 41,
74, 76; c: 15, 41, 54, 74; Jontof-Hutter et al. 2022 and Yeh et al. 2026)
extend the baseline by ~10 years. Both Kepler-only fits predict b's TESS times
to within about 1σ, but put c's **5–9 hours too early**. Jontof-Hutter et al.'s
own Kepler-based prediction for c in sector 15 misses by the same 5.4 h. So the
Kepler times alone don't pin down the system, and TESS rules out both
Kepler-only solutions.

**Kepler + TESS times (53 times, quoted errors, no jitter):**

| Model | χ², 53 times | BIC | Masses b / c / d [M⊕] | P_d, e_d |
|---|---|---|---|---|
| Two planets | 2470 | 2502 | 1.7 / 1.4 / – | – |
| Three planets | 149 | 201 | 6.1 / 4.1 / 6.2 | 196 d, 0.28 |
| Yeh et al. (3pA2) | – | – | 9.2 / 4.2 / 4.5 | 144 d, 0.05 |

- **Two planets cannot fit TESS** (χ² 2470); a third planet brings it to 149
  (ΔBIC −2301). With 4.9 min jitter: 1053 against 20.
- **In this best fit the masses move towards Yeh's.** c (4.1) matches; b (6.1)
  is lower than 9.2. Both are far above the Kepler-only valley (2–3 M⊕).
- **d's period is not Yeh's.** The best fit puts d at 196 d with e_d 0.28,
  close to the prior's upper edge (P_d / P_b ≤ 4.6, i.e. ≤ 198 d).
- **Profile over d's period with TESS times** (`configs/kepler396_three_planet_wide.yaml`,
  P_d up to ~280 d; 103 periods from 135 to 280 d, finer near 144 and 196 d).
  It is jagged again, and each point is an upper bound. Best points:
  **157.5 d, χ² 156** (b 25, c 9.6, d 4.4 M⊕) and 197 d, χ² 169 (b 14, c 6.9,
  d 7.5). At Yeh's 144 d: χ² 409 (Δχ² ≈ 250). Nothing beyond ~200 d does better.
- **What this means:** TESS rules out two planets and the low Kepler-only
  masses, but d's period and the masses of b and c are still not pinned
  down. Several d periods fit similarly well, with b from ~6 to ~25 M⊕. Yeh's
  144 d is not reproduced here (see "Why not Yeh's 144 d?" below).

**Data fix: b's epoch 19 dropped.** Holczer et al. flag this transit as
overlapping a transit of c (`Over = 1`, `Out = 56`), and its 0.7 min error is
much smaller than the ~2 min of its neighbours. It was in every Kepler-396 fit
above (sections 14, 19 and 20). It is now removed from `kepler396b.ecsv` and
`kepler396b_kepler_tess.ecsv`, and is worth about 10 in χ² at the best
Kepler + TESS fit (149 → 139). The numbers above are not rerun; the
13-parameter nested sampling uses the cleaned data.

**Posterior, Kepler + TESS (52 times, 2.75 min jitter, wide prior).** The
jitter gives χ² ≈ dof at the best fit after dropping epoch 19.

*Nested sampling misses the best fit.*

```bash
uv run python examples/nested_joint.py --config configs/kepler396_three_planet_wide.yaml \
    --transits examples/data/kepler396b_kepler_tess.ecsv \
    --companion examples/data/kepler396c_kepler_tess.ecsv \
    --start examples/data/kepler396_three_planet_tess.json --jitter-minutes 2.75 \
    --nlive 500 --dlogz 0.5 --workers 16 \
    --results examples/data/kepler396_nested_three_planet_tess.json \
    --plot docs/images/benchmarks/kepler396_nested_three_planet_tess.png
```

dynesty (500 live points, rslice) took 5.1 h on 16 cores: 28k iterations,
2.6 M likelihood calls, logZ −107.2 ± 0.3, information 51 nats. It converged
to a single, tight solution:

| | Nested posterior (median, 68%) | Best three-planet fit |
|---|---|---|
| m_b / m_c / m_d [M⊕] | 3.25 (2.95–3.58) / 2.05 (1.86–2.24) / 0.38 (0.34–0.44) | 6.1 / 4.1 / 6.2 |
| P_d, e_d | 194.2 d (194.1–194.3), 0.33 | 196 d, 0.28 |
| e_b / e_c | 0.18 / 0.06 | 0.13 / 0.12 |
| Best χ² | 101.9 | 39.3 (28.2 after refining) |

- **This is not the posterior.** The best fit from the search has χ² 39.3 at
  the same jitter, and refining it reaches 28.2. That is Δχ² ≈ 74 better than
  anything the sampler found, a likelihood ratio of about e³⁷; had the sampler
  found that region, it would dominate.
- **d sits on the mass floor** (0.32 M⊕, the prior's lower edge). The solution
  the sampler found barely uses d: it is close to a two-planet fit.
- **Why:** the good region is very narrow in 13 dimensions, and 500 live points
  never landed in it. This matches the jagged d-period profile: many narrow
  minima separated by poor fits.

*MCMC around the best fit.*

```bash
uv run python examples/mcmc_from_check.py --config configs/kepler396_three_planet_wide.yaml \
    --transits examples/data/kepler396b_kepler_tess.ecsv \
    --companion examples/data/kepler396c_kepler_tess.ecsv \
    --check examples/data/kepler396_three_planet_tess.json --jitter-minutes 2.75 \
    --walkers 32 --steps 50000 --workers 16 \
    --results examples/data/kepler396_three_planet_tess_mcmc.json \
    --plot docs/images/benchmarks/kepler396_three_planet_tess_mcmc.png
```

`mcmc_from_check.py` now takes a three-planet search file as its start. emcee
(32 walkers, 50k steps, DE + snooker moves) maps the region around the refined
best fit (χ² 28.2). It took 6.7 h on 16 cores. Acceptance is 0.10 and the
longest autocorrelation time is 1272 steps, so the chain is 39τ long: a little
short of the 50τ rule, but the second half (1248 thinned samples) is stationary
and unimodal. Median χ² is 36.1 (52 times, 13 parameters, 39 dof).

| Parameter | Median | 68% |
|---|---|---|
| m_b [M⊕] | 5.7 | 5.0–6.5 |
| m_c [M⊕] | 4.4 | 3.9–4.9 |
| m_d [M⊕] | 7.6 | 6.8–8.4 |
| P_d [d] | 195.86 | 195.84–195.87 |
| e_b / e_c / e_d | 0.13 / 0.13 / 0.24 | ±0.01 each |
| P_c [d] | 88.488 | 88.486–88.490 |

- **In this mode everything is tight:** masses to ~13%, P_d to 0.02 d. b and c
  are about twice the Kepler-only valley (2–3 M⊕) and far below Xie (2014),
  75 / 18 M⊕.
- **Against Yeh et al. (3pA2: 9.2 / 4.2 / 4.3 M⊕, P_d 144 d):** c agrees; b is
  lower and d heavier; d's period is different.
- **Caveat:** this maps one mode. The narrow error bars hold only if it is the
  right one. The nested run missed it, and the profile has other dips (157.5 d).
  The MCMC cannot compare modes, and its evidence is not comparable with the
  nested logZ.

*MCMC around the ~158 d mode.* The same run, started from the 157.5 d point of
the Kepler + TESS profile (χ² 155.6 without jitter, written to
`examples/data/kepler396_three_planet_tess_start_158.json`):

```bash
uv run python examples/mcmc_from_check.py --config configs/kepler396_three_planet_wide.yaml \
    --transits examples/data/kepler396b_kepler_tess.ecsv \
    --companion examples/data/kepler396c_kepler_tess.ecsv \
    --check examples/data/kepler396_three_planet_tess_start_158.json --jitter-minutes 2.75 \
    --walkers 32 --steps 50000 --workers 16 \
    --results examples/data/kepler396_three_planet_tess_mcmc_158.json \
    --plot docs/images/benchmarks/kepler396_three_planet_tess_mcmc_158.png
```

With the 2.75 min jitter the start has χ² 51.6 and refines to 45.1. It took
4.3 h. Acceptance is 0.13; the longest autocorrelation time is 1788 steps
(P_d / P_b and e_d), so the chain is 28τ long, further from the 50τ rule than
the 196 d run. The chain stays in its mode (P_d ≈ 157.37–157.49 d across all kept
samples) and the posterior is unimodal.

| | ~158 d mode | ~196 d mode |
|---|---|---|
| Best χ² (chain) / refined start | 46.3 / 45.1 | 29.8 / 28.2 |
| Median χ² | 52.9 | 36.1 |
| m_b [M⊕] | 22.0 (19.4–24.8) | 5.7 (5.0–6.5) |
| m_c [M⊕] | 8.4 (7.5–9.2) | 4.4 (3.9–4.9) |
| m_d [M⊕] | 5.2 (4.5–5.9) | 7.6 (6.8–8.4) |
| P_d [d] | 157.43 (157.41–157.45) | 195.86 (195.84–195.87) |
| e_b / e_c / e_d | 0.06 / 0.07 / 0.14 | 0.13 / 0.13 / 0.24 |
| P_c [d] | 88.475 | 88.488 |
| Longest τ; chain length | 1788 steps; 28τ | 1272 steps; 39τ |

- **196 d fits better by Δχ² ≈ 17** (16.5 between the chains' best points,
  16.9 between the refined starts), with the same 13 parameters. That is a
  likelihood ratio of about e⁸ ≈ 4000 at the best points. It is not an evidence
  ratio: the MCMC gives none, and the two modes have different widths.
- **The 158 d mode needs a heavy b:** 22 M⊕ (and c 8.4), against 5.7 / 4.4 at
  196 d. On Yeh et al.'s times the ~158 d dip also had heavy b (12–18 M⊕). The
  196 d masses are closer to the Kepler-only valley (2–3 M⊕); the 158 d ones are
  closer to Xie (2014)'s b, but still far below it.
- **Both modes are tight**, with errors of 10–13% on the masses. The error bars
  describe each mode, not which one is right.

*Why not Yeh's 144 d?* From Yeh et al. (2026, arXiv 2611.17667), Tables 1, 3,
4, B.1 and B.2:

| | Yeh et al. | TTV Companion Finder (this section) |
|---|---|---|
| Kepler times | Thompson et al. 2018 (DR25); b 32, c 15 | Holczer et al. 2016; b 30, c 13 |
| TESS times | 9 (Jontof-Hutter et al. 2022 + their sectors 54, 74, 76) | the same 9 values |
| Errors | as quoted, no jitter (3pA2: χ² 96 for 56 times) | quoted + 2.75 min jitter |
| P_d prior (exterior) | U(90, 180) d | P_d / P_b 2.1–6.5 (~90–280 d) |
| d's inclination | free (3pA1) or fixed to c's (3pA2) | coplanar |
| Stellar mass | 0.946 M⊙ | 0.85 M⊙ |
| Search | Nelder–Mead ×100 from narrow boxes (e.g. m_d 5.58–5.77 M⊕), then emcee with d's mean anomaly ~ N(MA_NM, 1°) | grid over P_d / P_b, phase and mass, refined; profile over P_d |

- **The TESS times are not the difference:** they are the same nine numbers.
- **Their search stops at 180 d and is local.** Our 196 d solution is outside
  their window, and their starts sit in narrow boxes around Jontof-Hutter et
  al.'s values. Inside 90–180 d our profile prefers 157.5 d (χ² 156) to 144 d
  (χ² 409).
- **Different Kepler times:** DR25 against Holczer, and four more Kepler times
  on their side (b epochs 3 and 19, c epochs 7 and 12). On a surface this
  jagged, that can move the best d period.
- **Stellar mass:** theirs is 11% higher, which scales all masses up by about
  as much. It does not move P_d.

**On Yeh et al.'s own data.** `examples/kepler396_yeh_times.py` writes their 56
times (Tables B.1/B.2) with their stellar mass (0.946 M⊙);
`configs/kepler396_three_planet_yeh.yaml` limits P_d to their 90–180 d. Quoted
errors, no jitter, d coplanar (as their 3pA2).

```bash
uv run python examples/kepler396_yeh_times.py
uv run python examples/kepler396_three_planet.py --workers 16 \
    --config3 configs/kepler396_three_planet_yeh.yaml \
    --transits examples/data/kepler396b_yeh2026.ecsv \
    --companion examples/data/kepler396c_yeh2026.ecsv \
    --ratios $(seq 2.10 0.05 4.15) $(seq 3.00 0.01 3.60) \
    --seeds examples/data/kepler396_three_planet_tess.json examples/data/kepler396_period_d_profile_tess.json \
    --results examples/data/kepler396_three_planet_yeh.json \
    --plot docs/images/benchmarks/kepler396_three_planet_yeh.png
uv run python examples/research/kepler396_period_d_profile.py --workers 16 \
    --config configs/kepler396_three_planet_yeh.yaml \
    --transits examples/data/kepler396b_yeh2026.ecsv \
    --companion examples/data/kepler396c_yeh2026.ecsv \
    --search examples/data/kepler396_three_planet_yeh.json \
    --periods $(seq 90 2.5 180) $(seq 140 0.5 160) --label "Yeh et al. 2026 times" \
    --results examples/data/kepler396_period_d_profile_yeh.json \
    --plot docs/images/benchmarks/kepler396_period_d_profile_yeh.png
```

| On Yeh's 56 times | P_d | χ² | m_b / m_c / m_d [M⊕] | e_d |
|---|---|---|---|---|
| TTV Companion Finder, profile best | 158.5 d | **66.8** | 12.1 / 5.0 / 1.5 | 0.18 |
| TTV Companion Finder, search best | 157.2 d | 72.4 | 18.3 / 8.1 / 1.1 | 0.21 |
| TTV Companion Finder, profile at 144 d | 144.0 d | 173 | 4.3 / 3.3 / 1.3 | 0.19 |
| Yeh 3pA2 (coplanar, 15 par.) | 144.0 d | 96.0 | 9.2 / 4.2 / 4.3 | ~0.15 |
| Yeh 3pA1 (d inclined, 16 par.) | 144.0 d | 89.6 | 8.9 / 4.3 / 4.7 | ~0.15 |

- **On their own data, ~158 d fits better than their 144 d:** χ² 66.8 against
  their published 96.0 for the same coplanar model (Δχ² ≈ 29), and below their
  inclined 3pA1 (89.6) with one parameter fewer. 157–159 d also leads with our
  Holczer times (§20 profile: 157.5 d), so it doesn't depend on the Kepler
  catalogue.
- **Our 144 d point (173) does not reach their 96.** Each profile point is
  only an upper bound on a jagged surface, so this says our grid missed their
  narrow minimum, not that it is absent. The comparison above uses their
  published χ² for 144 d.
- **90–122.5 d is not explored.** Every start there fails the Hill check: the
  starts carry e_d ≈ 0.2 from the seeds, which makes d's orbit cross c's. With
  e_d = 0 they pass, so near-circular solutions in this range are untested.
- **The masses are still loose.** Across the dips near 153–159 d, b ranges
  ~10–20 M⊕ and d ~1–4 M⊕; only c (~5–8) is roughly stable.
- **With Kepler + TESS (Holczer) times, wide prior**, the best is still 195.9 d
  (MCMC above). So the data favour either ~158 d or ~196 d over 144 d; which of the
  two depends on the Kepler times and the period window.

**What this means:** with Kepler + TESS times and a coplanar d, the best
solution found is a ~7.6 M⊕ planet at 195.9 d (e ≈ 0.24), with b ≈ 5.7 and
c ≈ 4.4 M⊕. On Yeh et al.'s own times and period window, ~158 d beats their
144 d by Δχ² ≈ 29. So the timing data favour ~158 d or ~196 d over 144 d, and
the samplers show how hard this surface is to search. With the same Kepler + TESS
times, MCMC around each mode puts 196 d ahead of 158 d by Δχ² ≈ 17.

**Short d periods (90–125 d).** The Yeh-data profile above had no χ² below
122.5 d because every start carried e_d ≈ 0.2. `kepler396_period_d_profile.py`
now takes `--max-ecc-d` (cap d's eccentricity in the starts) and `--max-ecc-c`
(also try each start with c's capped: with e_c ≈ 0.13, even a circular d crosses
c's orbit below ~125 d).

```bash
uv run python examples/research/kepler396_period_d_profile.py --workers 4 \
    --config configs/kepler396_three_planet_yeh.yaml \
    --transits examples/data/kepler396b_yeh2026.ecsv \
    --companion examples/data/kepler396c_yeh2026.ecsv \
    --search examples/data/kepler396_three_planet_yeh.json \
    --periods $(seq 90 1 125) --max-ecc-d 0.02 --max-ecc-c 0.03 --n-refine-starts 2 --max-evals 200 \
    --label "Yeh et al. 2026 times, near-circular starts" \
    --results examples/data/kepler396_period_d_profile_yeh_short.json \
    --plot docs/images/benchmarks/kepler396_period_d_profile_yeh_short.png
# and the same with configs/kepler396_three_planet_wide.yaml, the *_kepler_tess.ecsv
# files and --search examples/data/kepler396_three_planet_tess.json (*_tess_short.*)
```

Below ~103 d every start still fails the Hill check: d is too close to c even
on circular orbits. Above that, the best points are **117 d, χ² 108** on Yeh's
times (against 66.8 at 158.5 d) and **122 d, χ² 388** on Holczer + TESS times
(against 156 at 157.5 d; both without jitter). Nothing in 90–125 d comes close
to ~158 d.

**Predictions: which future transits decide?**

```bash
uv run python examples/kepler396_tess_predictions.py
```

Each candidate is integrated forward with the same TTVFast setup
`TimingLikelihood` uses (span to 2031), giving b's and c's transit times
(`examples/data/kepler396_tess_predictions.json`):

| Solution | Data (errors) | χ² | m_b / m_c / m_d [M⊕] | P_d |
|---|---|---|---|---|
| ~196 d, MCMC best point | Holczer + TESS (2.75 min jitter), 52 | 28.1 | 6.1 / 4.6 / 8.1 | 195.9 d |
| ~158 d, profile point (refined) | Holczer + TESS (2.75 min jitter), 52 | 45.1 | 24.5 / 9.0 / 5.9 | 157.5 d |
| ~158 d, profile point | Yeh's times (quoted), 56 | 66.7 | 12.6 / 5.2 / 1.5 | 158.5 d |
| 144 d, Yeh 3pA2 (Table 5) | Yeh's times (quoted), 56 | 103.9 | 9.2 / 4.2 / 4.3 | 144.0 d |

- **Yeh's 3pA2 reproduced, nearly.** Their Table 5 elements are astrocentric
  (Jacobi gives c's times a 12 min per orbit drift), their ω is ours + 90°, and
  their mean anomalies refer to BJD 2454994.5075 (not stated in the paper;
  found by scanning t₀). As published this gives χ² 133 on their 56 times.
  Refitting only c's and d's mean anomalies (by 2.3° and 1.2°, i.e. rounding
  and epoch) gives 104, against their 96.
- **3pA2 fails the finder's Hill pre-filter.** c's apocentre and d's pericentre are
  2.8 mutual Hill radii apart; `is_hill_stable` asks for 2√3 = 3.5. Yeh et al.
  find it stable for 10⁶ yr. So no fit by the finder could reach it, which adds to
  "Why not Yeh's 144 d?" above: the pre-filter is too strict here.
- **Spread:** a Laplace approximation at each solution, with the covariance
  shrunk until the draws' median Δχ² matches the χ²₁₃ median. Unshrunk it
  overshoots: 40% of the draws are unstable, and importance weights against it
  leave ~2 effective samples. For the 196 d mode the shrunk widths match the
  MCMC's 68% intervals for most of b's and c's parameters to ~25%, but are 2×
  too narrow for P_c / P_b and ~2.5× for d's. For the Yeh-data ~158 d fit the
  shrinking hit its floor (0.05). So the spreads are lower bounds. 3pA2 has
  no spread.
- **Within a mode:** the other profile dips (thin lines in the plot) move c by
  up to ~2 h by 2027.

**When TESS sees Kepler-396** (RA 296.13°, Dec +48.98°): from the published
pointing tables (tess.mit.edu, Years 2, 4, 6, 8, 9) and a check of the camera
boresights, it is on silicon in sectors 14, 15, 41, 54, 55, 74, 75, 76, 81 and
82 (and maybe at the edge of 40), which includes every sector with a measured
transit. Nothing in sectors 97–118 (to July 2027). Next: **sectors 119–121,
3 July – 19 September 2027** (camera 2). Pointings after September 2027 are not
published. The Web TESS Viewing Tool was unreachable (HTTP 403), so this is a
geometric check, not `tess-point`.

Predicted transits, relative to the ~196 d solution (minutes; spread of each in
brackets):

| Transit (UTC) | TESS | ~196 d | ~158 d (H + T) | ~158 d (Yeh) | 144 d (3pA2) |
|---|---|---|---|---|---|
| b, 2027-07-29 23:45 | S120 | 0 (2) | −30 (3) | −7 (1) | +30 |
| b, 2027-09-10 23:31 | S121 | 0 (2) | −32 (3) | −7 (1) | +30 |
| c, 2027-09-05 18:33 | S121 | 0 (30) | −281 (41) | −303 (39) | −344 |
| c, 2026-12-14 05:57 | – | 0 (29) | −451 (34) | −395 (31) | −374 |
| c, 2027-03-12 18:13 | – | 0 (29) | −383 (36) | −360 (34) | −365 |
| c, 2027-06-09 06:22 | – | 0 (29) | −327 (38) | −324 (37) | −348 |

**What this means:**

- **c's transit in sector 121 (2027-09-05) decides between ~196 d and the
  shorter periods.** The ~196 d solution puts it 4.7–5.7 h later than ~158 d
  or 144 d. With these spreads and a 20 min TESS error that is ≥ 5σ (≥ 9σ
  against 3pA2), and still ~3σ with the spreads doubled.
- **b does not.** In sectors 120 and 121 the solutions differ by 7–30 min from
  ~196 d, about one TESS error bar.
- **158 d against 144 d** is harder: 41–63 min apart for c in sector 121, and
  37–62 min for b in sectors 120 and 121, i.e. ~2–3σ per transit. Two b
  transits and one c transit together could separate them.
- **The two ~158 d fits agree** to within ~25 min, so they are one mode.
- **Earlier:** c's transits on 2026-12-14, 2027-03-12 and 2027-06-09 also
  differ by 5.5–7.5 h between ~196 d and the rest. Ground-based or CHEOPS
  timing of any one of them would decide before TESS returns.

**Published predictions (9 December 2026).** The times of b and c from December 2026
to September 2027 for ~196 d, ~158 d (Holczer + TESS) and 144 d (3pA2) are fixed in
[docs/predictions/kepler396.md](predictions/kepler396.md), with a CSV and the tag
`kepler396-predictions-2026-12`. 3pA2 now has a spread
(`examples/kepler396_prediction_page.py`): the calibrated Laplace method at a full
refit on Yeh's times (χ² 104 → 84, P_d 143.96 d), plus the refit's shift of the
predicted times (b 12–15 min, c 7–18 min) in quadrature, since the finder's reproduction of
3pA2 is not exact. That gives b ±12–15 min and c ±50 min. The UTC times there are
proper geocentric UTC (the table above lists BJD read as UTC, a few minutes off).

![Three-planet fit, Kepler times only](images/benchmarks/kepler396_three_planet.png)

![Profile over d's period, Kepler times only](images/benchmarks/kepler396_period_d_profile.png)

![Three-planet fit, Kepler + TESS times](images/benchmarks/kepler396_three_planet_tess.png)

![Profile over d's period, Kepler + TESS times](images/benchmarks/kepler396_period_d_profile_tess.png)

![Nested sampling, three planets, Kepler + TESS times](images/benchmarks/kepler396_nested_three_planet_tess.png)

![MCMC around the best three-planet fit, Kepler + TESS times](images/benchmarks/kepler396_three_planet_tess_mcmc.png)

![MCMC around the ~158 d mode, Kepler + TESS times](images/benchmarks/kepler396_three_planet_tess_mcmc_158.png)

![Profile over d's period, Yeh et al.'s times](images/benchmarks/kepler396_period_d_profile_yeh.png)

![Profile over d's period 90–125 d, near-circular starts, Yeh et al.'s times](images/benchmarks/kepler396_period_d_profile_yeh_short.png)

![Profile over d's period 90–125 d, near-circular starts, Kepler + TESS times](images/benchmarks/kepler396_period_d_profile_tess_short.png)

![Predicted O − C of b and c to 2031 for each candidate d, with TESS sectors](images/benchmarks/kepler396_tess_predictions.png)

### 21. Transit durations: is there enough signal?

```bash
uv run python examples/tdv_sizing.py --results examples/data/tdv_sizing.json
```

Timing leaves Kepler-396's masses degenerate with eccentricity (sections 14
and 19). Transit durations might help. Near resonance, each planet's
eccentricity has a forced part that oscillates on the TTV super-period, with
size ≈ μ'/Δ. The duration follows the sky speed at transit, so it oscillates
too. The free eccentricity, which timing trades against mass, changes only
slowly. The design for using durations is `docs/design/tdv.md`. This check
asks first whether the signal is big enough, using no training: a few seconds
of one core.

- **Observed:** Holczer et al. (2016) give a fractional duration change (TDV)
  per transit for KOIs with S/N > 10. For each planet: χ² about the mean, and
  the amplitude of a sinusoid at the TTV super-period. Rows flagged
  `f_TDV = *`, `Out ≠ 0` or `Over = 1` are dropped.
- **Predicted:** short REBOUND runs over the Kepler baseline give the sky
  speed at each transit, so TDV = (1/v) / mean(1/v) − 1 (impact parameter 0).
  The same sinusoid fit is applied. Pericentres are varied over 4 values.

| Planet | TDVs | χ² / dof | Observed amplitude | Predicted amplitude |
|---|---|---|---|---|
| Kepler-88 b | 119 | 255 / 118 | 0.0196 ± 0.0031 | 0.021 at the MCMC solution; 0.013 at half m_c |
| Kepler-396 b | 29 | 37 / 28 | 0.005 ± 0.006 | 0.0002 (valley, 3 / 2.4 M⊕) to 0.0015 (published, 75.5 / 17.9 M⊕) |
| Kepler-396 c | 12 | 19 / 11 | 0.009 ± 0.003 | 0.0001 (valley) to 0.0013 (published) |

**What this shows:**

- **Kepler-88 b's durations vary, and the timing solution predicts them.**
  The 6σ amplitude matches the MCMC solution's 0.021 without any fitting.
  It is a check that the TTV model is physically right, beyond the times
  themselves.
- **The free eccentricity hardly changes the signal.** At the same masses,
  circular and eccentric orbits give the same amplitude (Kepler-396 valley:
  0.00020 vs 0.00021). That is why durations could break the degeneracy in
  principle.
- **For Kepler-396 the signal is far too small.** Every solution, from the
  valley to the published masses, predicts S/N ≤ 0.4. Kepler durations
  cannot choose between them.
- **The general limit:** the signal grows with μ'/Δ, so it is large only when
  TTVs are large, which is when timing already pins the masses. Kepler-88's
  TDVs alone would give m_c to ~±20%, while timing gives ±1%.

**Decision:** the exact-likelihood option (design PRs 1–3) is still worth
doing as a consistency check. Feeding durations to the network (PRs 4–6) is
on hold, unless the same check over the catalog KOIs with Holczer TDVs
(section 16) finds systems where the solutions timing allows differ by ≥ 3σ
in predicted TDV.

### 22. Transit durations in the exact fit: Kepler-88 and Kepler-396

```bash
uv run python examples/research/kepler88_tdv.py --steps 20000 \
    --results examples/data/kepler88_tdv.json --plot docs/images/kepler88_tdv.png
uv run python examples/research/kepler396_profile.py \
    --results examples/data/kepler396_profile_timing.json
uv run python examples/research/kepler396_profile.py --durations \
    --results examples/data/kepler396_profile_tdv.json
```

`TimingLikelihood(durations=True)` (design `docs/design/tdv.md` §4) now fits
Holczer's TDVs together with the transit times. After the usual phase and
period matching, the N-body run also returns each transit's star–planet
distance and sky speed. The duration model turns them into a template stretch
at a mean impact parameter b̄, which is a free parameter (`impact_b`, and
`impact_b_c` for the companion). A weighted constant is removed, as the linear
ephemeris is for the times. The TDV residuals come after the timing residuals,
so `refine`, MCMC and nested sampling need no changes. With
`durations=False` every χ² is exactly what it was (tested against values from
`main`). Radius ratios are fixed at the KOI table values (0.0386 for
Kepler-88 b).

**Kepler-88 b (122 times, 119 TDVs).** The light curve gives b̄ = 0.77
(+0.06 / −0.34) (KOI table).

| | χ²_time | χ²_tdv (119) | m_c [M⊕] | b̄ |
|---|---|---|---|---|
| No TDV model (TDVs about their mean) | – | 255.0 | – | – |
| Timing-only best fit, TDVs predicted at b̄ = 0 | 100.3 | 263.8 | 211.9 ± 1.8 (section 10) | 0 (fixed) |
| Joint fit, b̄ free | 99.9 | 196.0 | 212.2 ± 1.7 (MCMC) | 0.588 ± 0.022 (MCMC) |

![Kepler-88 b TDVs with the joint fit and the timing-only prediction](images/kepler88_tdv.png)

- **The section 21 check was too optimistic.** The 0.021 amplitude there
  came from four trial pericentres, not from the best fit itself. At b̄ = 0
  the best timing solution predicts TDVs about twice as large as observed,
  and fits them *worse* than no model at all (χ² 264 vs 255).
- **The shape and phase are right, but the amplitude needs b̄ ≈ 0.6.** The
  impact parameter term works against the velocity term (design §2), so
  b̄ = 0.59 shrinks the predicted TDVs to about 0.45 of their b̄ = 0 size.
  With that one extra parameter χ²_tdv drops to 196, 59 below the no-model
  value (≈ 7.7σ), and the
  TDV residuals show no periodic signal (false-alarm probability 0.83).
  b̄ = 0.59 is inside the light-curve range (0.43–0.83). So timing plus
  durations measure Kepler-88 b's impact parameter, b̄ = 0.588 ± 0.022.
  Inflate that by ~1.3, because χ²_tdv / N = 1.65 means Holczer's TDV errors
  look too small (fitted TDV jitter 0.018 against median σ 0.022).
- **The masses do not move.** m_c is 212.2 (+1.8 / −1.7) M⊕ with durations
  against 211.9 ± 1.8 from timing alone. Eccentricities and period ratio
  agree to well inside 1σ; the MCMC converged (τ ≤ 234 steps, 20k steps).
- **TDVs cannot weigh the companion on their own.** The amplitude scales
  roughly as m_c × (1 − b̄²/(AB)), so a TDV-only fit trades m_c against b̄.
  With b̄ fixed at 0, the TDVs alone would prefer about 0.6 m_c; at
  b̄ = 0.59, χ²_tdv is nearly flat from 0.9 to 2 m_c. The "±20% on m_c
  from TDVs" estimate in section 21 assumed b̄ was known. Here the masses
  come from timing and the TDVs measure the geometry.
- **Duration model accuracy:** at p = 0.0386 the chord S(b) overestimates
  d ln S / d ln b̄ by 4% at b̄ = 0.6 (8.5% at 0.77) against a limb-darkened,
  30-min-binned template fit (PR 2's check). Near b̄ = 0.6 that moves the
  fitted b̄ by about +0.01, which is less than its error. The fit bound was
  0.95; the data stay well below 0.75.

**Kepler-396: mass profile with TDVs.** The section 19 grid is rerun twice on
the current data (30 transits of b after the epoch 19 fix of section 20, 13
of c, 4.9 min jitter): once with times only, and once with b's 29 and c's 12
TDVs and both impact parameters free in [0, 0.75], where the chord model is
accurate.

| Cell (m_b, m_c) [M⊕] | χ² times only | χ²_time with TDVs | χ²_tdv b (29) | χ²_tdv c (12) |
|---|---|---|---|---|
| 2, 2 (best) | 55.8 | 55.8 | 37.1 | 19.0 |
| 5, 5 | 61.6 | 61.1 | 37.3 | 19.0 |
| 10, 10 | 76.2 | 76.2 | 37.3 | 18.9 |
| 20, 18 | 124.1 | 124.1 | 37.3 | 18.7 |
| 75, 18 (published) | 398.4 | 398.4 | 37.1 | 18.1 |
| 120, 30 | 659.9 | 660.3 | 37.2 | 17.4 |

- **No cell moves.** Across all 35 cells χ²_tdv is 54.6–56.6. b's TDVs give
  37.0–37.3 everywhere, the same as about their mean (37.2): they carry no
  information. c's give 17.3–19.3. The published masses fit c's durations
  better by about 1, which is not significant, and the timing difference
  between the valley and the published masses is about 340. Where χ²_time
  changed by more than 1 (up to −6 in four cells), the extra parameters
  helped the optimiser find a slightly better timing solution; the TDVs
  themselves did not move it.
- c's impact parameter goes to the 0.75 bound in every cell (KOI table:
  0.24 ± 0.2): the model tries to fit c's slight excess (χ² 19 for 12
  TDVs) by making its tiny TDVs as large as possible. A first run with the
  bound at 1.0 put b̄_c near 1, a grazing geometry where the chord model is
  not valid. Even there χ²_tdv changed by only ~6 between cells.
- This confirms the sizing check (section 21): Kepler durations cannot break
  Kepler-396's mass–eccentricity degeneracy.

**What this shows:** the exact likelihood with durations works and costs
nothing extra (the same N-body runs). For Kepler-88 it is a real consistency
check: the timing solution predicts the shape and phase of the TDVs, and the
amplitude gives an impact parameter that agrees with the light curve. The
masses stay as they were. For Kepler-396 it adds nothing, as predicted.
Feeding durations to the network (design PRs 4–6) stays on hold.

### 23. Kepler-396: is the Hill pre-filter too strict?

```bash
uv run python examples/research/kepler396_hill_stability.py --workers 4    # ~80 min on 4 cores
uv run python examples/research/kepler396_hill_robustness.py --workers 4   # ~20 min on 4 cores
```

Section 20 found d at ~158 d (or ~196 d) rather than Yeh et al.'s 144 d, but
Yeh's 3pA2 fails the finder's Hill pre-filter. `is_hill_stable` asks every
neighbouring pair for a gap (outer pericentre − inner apocentre) of more than
2√3 mutual Hill radii (Gladman 1993), and 3pA2's c–d gap is 2.8. The filter
runs before every exact-likelihood evaluation and every training simulation,
so "~158 d beats 144 d" holds only among systems that pass it. Gladman's
criterion is sufficient for two-planet Hill stability, not necessary. This
section tests long-term stability directly.

**Setup.** Each system is the exact initial state `TimingLikelihood` simulates
(osculating Jacobi elements at t_ref, coplanar), integrated with REBOUND
WHFast (dt = P_b/20, corrector 11) with MEGNO. MEGNO stays near 2 for regular
(quasi-periodic) orbits and grows with time for chaotic ones. A run stops if
two planets come within one mutual Hill radius or one goes beyond 5 AU.
10⁵ orbits of b is 11.8 kyr.

| Solution | c–d gap [R_H] | Passes filter | MEGNO at 10⁵ P_b | Lyapunov time [P_b] | MEGNO at 10⁶ P_b | max Δa/a (10⁶ P_b) |
|---|---|---|---|---|---|---|
| 144 d, Yeh 3pA2 (PR #24 reproduction) | 2.79 | no | **1.94** | – | 7.2 (T_L 1.8 × 10⁵) | 5 × 10⁻⁴ |
| ~196 d, MCMC best (Holczer + TESS) | 4.21 | yes | **2.01** | 7 × 10⁷ | – | 6 × 10⁻⁴ (10⁵) |
| ~158 d, profile best (Holczer + TESS) | 6.01 | yes | **23.9** | 4.5 × 10³ | 284 | 2 × 10⁻³ |
| ~158 d, profile best (Yeh's times) | 4.33 | yes | **111** | 1.5 × 10³ | 1900 | 8.5% (d), Δe_d 0.17 |

All four survive 10⁵ orbits (and the three tested, 10⁶ orbits, ~118 kyr) with
no close encounter. b's gap to c is 9–10 R_H in every case.

- **3pA2 draws.** 100 element sets from Yeh's Table 5 1σ errors (independent
  Gaussians, converted and phase-shifted like the nominal fit): all survive
  10⁵ orbits; 86 have MEGNO < 2.5 (median 2.00, max 9.4); 95 fail the filter
  (c–d gaps 1.7–3.6 R_H). Largest Δa/a 1.3 × 10⁻³, largest Δe 0.09.
- **MEGNO map** over P_d 138–150 d × e_d 0–0.3 (30 × 15 cells, 2 × 10⁴ orbits
  of b each, every other element at 3pA2): 312 of 450 cells are regular
  (MEGNO < 2.5), 9 go unstable. The filter rejects 246 cells, 109 of them
  regular, i.e. **35% of the regular region**. It cuts in at e_d ≈ 0.13–0.17,
  but chaos only starts near e_d ≈ 0.19–0.21 (a little lower near 140 and
  143 d). 3pA2 (e_d = 0.147) lies in that regular band the filter removes.
- **Robustness.** IAS15 (adaptive, 2 × 10⁴ orbits) and WHFast at dt = P_b/50
  (10⁵ orbits) give the same verdicts: 144 d and 196 d regular (MEGNO
  1.97–2.00), ~158 d (Yeh's times) chaotic in all three (MEGNO 30–44, Lyapunov
  times 0.7–4.6 × 10³ P_b), ~158 d (Holczer + TESS) chaotic with a Lyapunov
  time of 0.5–1 × 10⁴ P_b (MEGNO 3.5–3.9 at 2 × 10⁴ orbits, 23.5 at 10⁵). In a
  chaotic orbit the exact MEGNO value depends on the run, the sign does not.
- **Mode draws** (20 per mode, PR #24's calibrated Laplace spreads, 3 × 10⁴
  orbits): ~196 d 20/20 regular; ~158 d (Holczer + TESS) 10/20 regular,
  median MEGNO 2.5; ~158 d (Yeh's times) 2/20 regular, median 35.

![MEGNO map around d = 144 d with the 2√3 R_H filter boundary, and MEGNO against the c–d gap](images/benchmarks/kepler396_hill_stability.png)

**What this shows.**

- **The filter is the wrong test here, in both directions.** It rejects 3pA2
  and a third of the regular region around it, yet it accepts the ~158 d best
  fits, which are strongly chaotic. The c–d gap does not predict MEGNO for
  these systems (right panel): what matters is the resonance structure
  (P_c/P_b ≈ 2.06 near 2:1; P_d/P_c ≈ 1.63 at 144 d, 1.78–1.79 at ~158 d,
  2.2 at 196 d), not the separation.
- **3pA2 is long-term regular to 10⁵ orbits and survives 10⁶** with a, e
  bounded (Δa/a < 10⁻³). Its MEGNO creeps to 7 by 10⁶ orbits, i.e. weak chaos
  on a ~20 kyr Lyapunov time with no sign of diffusion. Yeh et al.'s stability
  claim holds in the finder's setup.
- **The ~158 d mode is chaotic.** Its Lyapunov times are ~60–500 yr. Neither
  fit goes unstable in 118 kyr, so this does not rule it out. But on Yeh's
  times d's semi-major axis wanders by 8.5% and e_d by 0.17 within 10⁶
  orbits: that is chaotic diffusion, not bounded chaos, and long-term survival
  over the star's age is doubtful. On Holczer + TESS times half the mode is
  regular, so it is not excluded there.
- **So "158 d beats 144 d" (section 20) may well be a filter artefact.** 144 d
  was never allowed into any fit by the finder, and the stability evidence now leans
  slightly against 158 d. Section 20's χ² comparison needs a rerun with the
  filter relaxed before it can be called a result.

**Relaxed filter: the d-period profile rerun.** The filter is now a setting.
`is_hill_stable(system, factor)`, both simulators and `make_simulator` take a
`hill_factor`: the default stays 2√3 (Gladman), so the network's training prior
and every existing run are unchanged; `0` rejects only crossing orbits, and
`None` drops the separation test and leaves stability to the N-body run (period
order is always checked). `kepler396_period_d_profile.py` gained
`--hill-factor` and `--extra-seeds`, and `kepler396_yeh_seed.py` carries 3pA2
from Yeh's epoch back to the config's t_ref (IAS15) as a start (χ² 103.9 on
Yeh's times, unchanged by the conversion).

    uv run python examples/research/kepler396_yeh_seed.py
    uv run python examples/research/kepler396_period_d_profile.py \
        --config configs/kepler396_three_planet_yeh.yaml \
        --transits examples/data/kepler396b_yeh2026.ecsv \
        --companion examples/data/kepler396c_yeh2026.ecsv \
        --search examples/data/kepler396_three_planet_yeh.json \
        --extra-seeds examples/data/kepler396_yeh_3pa2_seed.json "Yeh et al. times" \
        --hill-factor 0 --periods $(seq 135 0.5 165) --workers 16 \
        --results examples/data/kepler396_period_d_profile_yeh_hill0.json \
        --plot docs/images/benchmarks/kepler396_period_d_profile_yeh_hill0.png
    uv run python examples/research/kepler396_hill_profile_megno.py --workers 12

Three profiles, all with `--hill-factor 0` and 16 workers (~20–24 min each):
Yeh's times with and without the 3pA2 start (135–165 d in 0.5 d steps), and
Holczer + TESS times with 2.75 min jitter and the 3pA2 start (the same grid
plus 190–200 d in 1 d steps). MEGNO is for 10⁵ orbits of b, as above.

| Data, profile | χ² at 144 d | Best near ~158 d | Best overall | MEGNO 144 d / ~158 d |
|---|---|---|---|---|
| Yeh's times, default filter (section 20) | 173.3 | 66.8 (158.5 d) | 66.8 (158.5 d) | – |
| Yeh's times, factor 0, no extra start | 171.8 | 66.8 (158.5 d) | 66.8 (158.5 d) | 2.1 (141 d, χ² 96.8) / 84 |
| Yeh's times, factor 0, 3pA2 start | **85.5** | 66.8 (158.5 d) | 66.8 (158.5 d) | **2.0** / 84 |
| Holczer + TESS, 2.75 min jitter, factor 0, 3pA2 start | **50.0** | 43.9 (161 d) | 43.9 (161 d) | **1.8** / 5.8 (161 d), 29 (157.5 d) |

For reference, Yeh et al. quote χ² 96.0 for 3pA2 (56 times), and the ~196 d
MCMC mode reaches 28.2 on Holczer + TESS with the same jitter (section 21).

![d-period profile on Yeh's times with the relaxed filter and the 3pA2 start](images/benchmarks/kepler396_period_d_profile_yeh_hill0.png)

![d-period profile on Holczer + TESS times with the relaxed filter](images/benchmarks/kepler396_period_d_profile_tess_hill0.png)

**What the rerun shows.**

- **The finder now reaches Yeh's 144 d fit, and beats it:** χ² 85.5 against their
  96.0 on the same 56 times, with MEGNO 2.0 (regular). Its c–d orbits nearly
  touch (gap < 0.01 R_H, e_c 0.14, e_d 0.18), so it passes only with the filter
  off, yet it is regular for 10⁵ orbits: the separation is again not the test.
- **But only from Yeh's start.** Without it the relaxed profile is unchanged
  at 144 d (171.8). The filter was one barrier; the other is that the finder's
  search never puts a start in that basin. The profile is a local fit from a
  handful of starts, so its points are upper bounds and the curve is jagged
  (neighbouring 0.5 d points differ by up to ~90).
- **~158 d still leads, narrowly.** On Yeh's times 158.5 d beats 144 d by
  Δχ² 18.7 (was 106); on Holczer + TESS 161 d beats 144 d by Δχ² 6.0. With
  14 parameters, Δχ² 6 is no preference and 19 is a mild one. And the ~158 d
  fits are chaotic (MEGNO 84 on Yeh's times; 29 at 157.5 d on Holczer + TESS),
  while 144 d is regular. The new 161 d point on Holczer + TESS is milder
  (MEGNO 5.8, gaps 11.2 / 3.9 R_H; on Yeh's times 161 d gives χ² 67.7, MEGNO 11).
- **Why the 190–200 d points miss the ~196 d mode (best 51.4 at 196 d, not
  28.2).** Not jitter (both use 2.75 min) and not the filter (the mode passes
  it at 4.2 R_H): it is the grid. The MCMC posterior has P_d = 195.857
  (195.837–195.874) d, 0.04 d wide. Holding P_d at 196.00 d and refining from
  the MCMC best point itself reaches only χ² 56.6 (55.8 from the search seed);
  at 195.85 d the same refinement gives 28.3. A 1 d grid steps over the mode, so
  the profile at 190–200 d is an upper bound and ~196 d (28.2) remains the best
  fit overall on Holczer + TESS. The other modes may be just as narrow, which
  is also why the profiles are jagged.
- **Net.** With the filter relaxed, 144 d is back in play: it fits as well as
  Yeh found (better on their times), it is regular, and its χ² deficit against
  ~158 d shrinks to 6–19 while ~158 d is chaotic. On Holczer + TESS the ranking
  is ~196 d (28.2), then 161 d / 144 d (44–50). Section 20's "158 d beats 144 d"
  was mostly the filter.

**What would settle it.** An MCMC (or nested sampling) started at the 144 d
fit with the filter off, to compare its best χ² and evidence with the ~158 d
and ~196 d modes; and c's TESS transit in sector 121 (section 22), which splits
~196 d from the shorter periods.

### 24. Warning: "another planet is likely"

```bash
uv run python examples/research/extra_planet_calibration.py sims --models models \
    --results examples/data/catalog/extra_planet_sims.json      # ~2 h on 16 cores
uv run python examples/research/extra_planet_calibration.py real --models models --n 5000 \
    --results examples/data/extra_planet_real.json               # ~25 min
uv run python examples/research/extra_planet_calibration.py summary \
    --results examples/data/catalog/extra_planet_sims.json
```

The finder's network and its exact check fit **two** planets. Kepler-396 (sections 20
and 23) needs three: with Kepler + TESS times, two planets give χ² 2470 and
three give 149. A public demo must not hand out a confident companion for such a
system, so the physics check now says when another planet is likely. This is a
warning only; the network stays two-planet.

**The test.** After the best two-planet fit (with the quoted errors, so the
jitter option does not change it), the finder asks whether what is left has
*structure in time* that larger error bars cannot remove:

1. Inflate every error bar by one extra error s, chosen so that the *median*
   transit fits (median z² = median of χ²₁). Unlike the maximum-likelihood
   jitter, a few badly missed transits (the signal being tested for) cannot
   inflate s and hide themselves.
2. Two tests on z = residual / √(σ² + s²):
   - the strongest periodic signal (Lomb–Scargle false-alarm probability, as in
     section 13);
   - clustering in time: consecutive transits are grouped into about 8 chunks
     (a gap of more than 10 periods, such as Kepler to TESS, always starts a new
     chunk), and Σ (Σ z)² / n over the chunks is χ² with one degree of freedom
     per chunk for white noise. A slow drift, or a block of TESS transits that
     the Kepler fit cannot predict, adds up within a chunk instead of averaging
     out.
3. The two false-alarm probabilities are combined (1 − (1 − min)²); with a
   companion's own transit times (joint fit) both planets are tested and
   combined the same way.

The level is **likely** below 1e-6, **possible** below 1e-3, otherwise none.
It is saved in the report (`extra_planet`, `extra_planet_fap`; older reports
load as "none"), printed by `umbra infer` as a `WARNING:` line, added to the
verdict sentence, and shown in the UI as a banner above the result.

The first version used the maximum-likelihood jitter and the periodogram only.
On Kepler-396 (Kepler + TESS, both planets) it gave only 8e-5: c's four TESS
transits are 2–5 h late (z up to 23), and one shared jitter grows until they
look ordinary. Hence the median-based jitter and the clustering test.

**Calibration on simulations.** The section 18 catalog, rerun with the same
templates, seeds and injections (two planets, so every warning is a false
alarm), plus 84 three-planet injections: c from the band's prior, and a planet
d exterior to it (P_d / P_c 1.3–3, 0.3–100 M⊕, e < 0.2) that the check never
models. "S/N" is the strength of the TTV signal; for the three-planet set,
"S/N of d" is the strength of the difference d makes to b's times.

| Two planets (false alarms) | Systems | Likely | Possible | Old "poor fit" sentence |
|---|---|---|---|---|
| S/N < 3 | 88 | 0 | 0 | 0 |
| S/N 3–10 | 28 | 0 | 0 | 0 |
| S/N 10–30 | 20 | 0 | 0 | 1 |
| S/N > 30 | 32 | 4 | 3 | 13 |
| **All** | **168** | **4** | **3** | **14** |

| Three planets (detections) | Systems | Likely | Possible |
|---|---|---|---|
| S/N of d < 3 | 69 | 2 | 0 |
| S/N of d 3–10 | 8 | 1 | 0 |
| S/N of d 10–30 | 4 | 0 | 2 |
| S/N of d > 30 | 3 | 1 | 0 |

- **No false alarms below S/N 30** (0 of 136; at 95% confidence the rate is
  below 2.2%). Under pure white noise the test is also quiet: a unit test
  draws 200 noise sets with error bars quoted 3× too small: none is "likely" and one is "possible".
- **Every false alarm is a failed search.** All 7 are strong signals (S/N 36–
  2000) where the fit missed the true two-planet orbit (section 18): verdict
  "poor fit", χ² from 2.6× to 13,000× the expected value, wrong family in 4 of
  7. The companion estimate was wrong in each, so "the estimate may be wrong"
  holds; only "another planet" is the wrong cause. Above S/N 30 the note now
  adds that the search may have missed the right two-planet orbit.
- **The old wording was twice as trigger-happy.** Without jitter, the "poor
  fit" sentence already said "another planet is likely"; it fired on 14 of
  168 two-planet systems. It now says so only when the warning fires, and
  otherwise points to the error bars.
- **It catches a third planet only when d's pull is strong.** Most injected d's
  barely move b (median S/N of d 0.1), and a refitted c absorbs much of what is
  left. Of the 15 with S/N of d ≥ 3, the warning catches 4. The warning is
  conservative by design: it is meant to stop confident wrong answers, not to
  find planets.

**Real systems** (`examples/data/extra_planet_real.json`; network draws, then
the check as `umbra infer` runs it):

| System | Planets known | Verdict (no jitter / jitter) | χ² / dof | Extra-planet FAP | Warning |
|---|---|---|---|---|---|
| Kepler-88 b | 3 (c causes the TTVs; d is far out) | confirmed / confirmed | 100 / 114 | 0.88 | none |
| Kepler-396 b, Kepler | 2 + proposed d | ambiguous / poor fit | 48 / 22 | 6e-4 | possible |
| Kepler-396 b, Kepler + TESS | 2 + proposed d | ambiguous / ambiguous | 54 / 27 | 0.04 | none |
| Kepler-396 b + c, Kepler | 2 + proposed d | poor fit / fits | 628 / 35 | 5e-3 | none |
| **Kepler-396 b + c, Kepler + TESS** | 2 + proposed d | poor fit / poor fit | 2171 / 44 | < 1e-12 | **likely** |
| Kepler-51 b | 4 | poor fit / ambiguous | 69 / 22 | 0.92 | none |
| KOI-142.01 (Kepler-88 b, catalog model) | 3 | confirmed / confirmed | 154 / 113 | 0.71 | none |
| KOI-806.03 (Kepler-30 b) | 3 | confirmed / confirmed | 61 / 38 | 0.80 | none |
| KOI-377.01 (Kepler-9 b) | 3 | poor fit / ambiguous | 440 / 62 | 1.1e-3 | none (just above) |
| KOI-520.01 (Kepler-176 c) | 4 | ambiguous / ambiguous | 123 / 94 | 0.74 | none |
| KOI-1215.01 (Kepler-277 b) | 2 | poor fit / ambiguous | 339 / 72 | 0.50 | none |
| KOI-152.02 (Kepler-79 c) | 4 | ambiguous / ambiguous | 62 / 43 | 0.05 | none |
| KOI-884.02 (Kepler-247 d) | 3 | poor fit / confirmed | 722 / 57 | 0.69 | none |
| **KOI-157.01 (Kepler-11 c)** | 6 | poor fit / **confirmed** | 928 / 91 | 4e-4 | **possible** |
| KOI-250.01 (Kepler-26 b) | 4 | poor fit / confirmed | 323 / 99 | 0.16 | none |
| **KOI-1576.02 (Kepler-307 c)** | 2 | poor fit / poor fit | 491 / 94 | 5e-5 | **possible** |

(The warning uses the fit with the quoted errors, so it is the same with and
without the jitter option.)

- **Kepler-88 does not warn** (0.88, and 0.71 with the catalog model), nor do
  the clean confirmations (Kepler-30 b).
- **Kepler-396 with both planets' Kepler + TESS times warns "likely"**, in both
  modes. The test is driven by c's TESS transits, 2.4–5.4 h later than the
  two-planet fit predicts.
- **Planet b's times alone do not show the third planet.** Kepler-396 b with
  Kepler + TESS times gets no warning (0.04): b's TESS transits sit within about
  1σ of the two-planet prediction (section 20), and its Kepler residuals are
  close to white once the error bars are inflated a little. With Kepler times
  only it reaches "possible". The evidence for d is in c's times, so a b-only
  analysis (the web UI and the demo's Kepler-396 example) cannot raise it.
- **Kepler-396 b + c with Kepler times only** gets no warning (5e-3) although
  section 20 found a third planet strongly favoured (ΔBIC −403). Those
  residuals are large (c needs ~5 min of extra error) but not ordered in time;
  only the TESS times turn them into a drift.
- **The warning catches one "confirmed" that should not be trusted:**
  Kepler-11 c, a six-planet system, is "confirmed" with jitter but gets
  "possible". Kepler-307 c gets "possible" too, matching section 16's residual
  pattern.
- **Most multi-planet systems stay quiet** (Kepler-51, Kepler-26, Kepler-79,
  Kepler-176): their two-planet residuals look like noise after a little extra
  error. For them the existing verdicts already do the job (ambiguous, or poor
  fit pointing to the error bars).

**Cost.** The test reuses the best fit: one 1-D root find and two
periodogram-sized sums, milliseconds per system. The quick three-planet
ΔBIC search suggested in the plan was not needed for Kepler-396 and would cost
minutes to hours (section 20), so it was left out.

## Milestones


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
- ✅ **Simulated test catalog** (section 18): the finder's "confirmed" is right 9 times in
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
- ✅ **Transit-duration sizing** (section 21): Kepler-88 b's TDVs match the timing
  solution; Kepler-396's are far too small, so the network does not get durations for now.
- ✅ **"Another planet is likely" warning** (section 24): no false alarms on 136 simulated
  two-planet systems below S/N 30; Kepler-396 with Kepler + TESS times of both planets
  warns, Kepler-88 does not.
