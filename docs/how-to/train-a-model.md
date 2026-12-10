# Train a model for your systems

Train a new model when no existing one covers your star (transiting period, stellar
mass, number of transits) or you want a narrower, sharper prior.

## 1. Write a config

Copy `configs/default.yaml` (or `configs/kepler88.yaml` for a targeted example) and edit:

| Section | Key | What to set |
|---|---|---|
| `prior` | `log10_mass_earth`, `period_ratio`, `eccentricity` | Range for the hidden companion |
| `prior` | `transiting_period_days`, `transiting_mass_earth`, `stellar_mass_msun` | Range of systems the model should cover |
| `prior` | `third_planet` (optional) | Add a third, non-transiting planet to exact-likelihood fits |
| `observation` | `windows` | Missions and time spans with typical timing errors |
| `observation` | `max_transits`, `missing_fraction` | Upper limit on transits; random gaps |
| `simulation` | `n_simulations` | Training set size (default 100,000) |
| `training` | `embedding`, `max_epochs`, `patience` | Network and stopping |

## 2. Simulate, train, validate

```bash
ttvcompanion simulate --config configs/my.yaml
ttvcompanion simulate --config configs/my.yaml --n 300 --seed 1001     # held-out test set
ttvcompanion train data/simulations/<sims file> --config configs/my.yaml
ttvcompanion validate models/my/posterior.pt data/simulations/sims_300_seed1001.npz --config configs/my.yaml
```

The web app's **Models** panel prints these commands for the config you pick.

- Long runs: `--checkpoint-every N` and `--resume` continue an interrupted training run.
- Low memory: `--fresh-per-epoch N` simulates new systems each epoch instead of
  holding a large set in memory.
- Sharper posterior for one star: `ttvcompanion sequential` runs truncated sequential NPE
  around a single observation.

## 3. Use it

A model that passed `ttvcompanion validate` appears in the web app's **Models** panel and can
be used with `ttvcompanion infer`. Models that failed calibration are refused unless you pass
`--allow-uncalibrated`.
