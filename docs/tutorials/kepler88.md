# Recover Kepler-88 c from the command line

Kepler-88 b (KOI-142.01) is the "king of TTVs": its transits arrive up to 12 hours early
or late. The cause, Kepler-88 c, never transits; it was found from these timings alone
(Nesvorný et al. 2013). This tutorial recovers it from the transit times of b, without
being told the answer.

You need a [source install](../getting-started.md#from-source) with all extras. Training
takes about 40 minutes on a laptop CPU and under 1 GB of RAM.

## 1. Get the transit times

The repository ships the 122 measured transit times in `examples/data/kepler88b.ecsv`.
To measure them yourself from Kepler light curves (7 MB download, about a minute):

```bash
ttvcompanion measure "KOI-142 b" --koi 142.01 --mission kepler --out kepler88b.ecsv
```

![Measured O − C of Kepler-88 b](../images/kepler88_oc.png)

## 2. Train a model for this kind of system

`configs/kepler88.yaml` narrows the prior to systems like Kepler-88 (transiting period,
stellar mass, Kepler time span) while keeping the companion broad: 0.3–1000 M⊕ and
period ratios 1.2–3.5.

```bash
ttvcompanion simulate --config configs/kepler88.yaml                 # 60,000 systems, ~20 s
ttvcompanion simulate --config configs/kepler88.yaml --n 300 --seed 1088
ttvcompanion train data/simulations/sims_60000_seed88.npz --config configs/kepler88.yaml
```

## 3. Check calibration

```bash
ttvcompanion validate models/kepler88/posterior.pt data/simulations/sims_300_seed1088.npz \
    --config configs/kepler88.yaml --plot calibration.png
```

On systems the network never saw, the 50% / 68% / 95% credible intervals should contain
the truth about 50% / 68% / 95% of the time. The model is marked as validated only if
they do.

![Calibration: empirical vs nominal coverage](../images/kepler88_calibration.png)

## 4. Infer the companion

```bash
ttvcompanion infer models/kepler88/posterior.pt examples/data/kepler88b.ecsv \
    --config configs/kepler88.yaml --report kepler88_report.json
```

The network proposes several period-ratio families (near 2:1, 5:2 and 3:1). The physics
check refits each with the exact N-body likelihood: the 2:1 family wins and every other
family is worse by Δχ² > 1,000, so the verdict is **confirmed**.

## 5. Error bars

```bash
uv run python examples/mcmc_from_check.py --check kepler88_report.json
```

|  | Result | Published (Kepler-88 c) |
|---|---|---|
| Mass | 211.9 ± 1.8 M⊕ | 214.1 M⊕ |
| Period (osculating, at the start of the Kepler data) | 22.2668 ± 0.0013 d | 22.2649 d |
| Eccentricity | 0.0581 ± 0.0004 | 0.0572 |

The fit has χ² = 99.8 for 122 transits. Published period *ratios* can differ slightly
from this one because they use a different period definition (mean versus osculating).

## Next

- Open the same analysis in the [web app](web-app.md).
- [Analyse your own planet](../how-to/analyse-your-planet.md).
