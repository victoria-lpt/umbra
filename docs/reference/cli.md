# Command line

All commands are subcommands of `umbra`. `umbra --version` prints the version;
`umbra <command> --help` lists every option. Most commands take `--config`
(default `configs/default.yaml`, or the copy shipped with the package).

| Command | What it does |
|---|---|
| `umbra simulate` | Run the forward model in parallel and save a (θ, x) dataset |
| `umbra train DATA` | Train the neural posterior estimator; writes the model and its run record |
| `umbra validate MODEL DATA` | Calibration report (SBC rank uniformity + interval coverage) on held-out simulations |
| `umbra measure PLANET` | Measure real transit times from MAST light curves |
| `umbra infer MODEL TIMES` | Posterior for a hidden companion, then the exact N-body physics check |
| `umbra sequential MODEL DATA TIMES` | Truncated sequential NPE: sharpen the posterior for one observed system |
| `umbra ui` | Launch the web app |

## simulate

```bash
umbra simulate --config configs/default.yaml --n 2000 --seed 42
```

| Option | Meaning |
|---|---|
| `--n` | Override `simulation.n_simulations` |
| `--workers` | Worker processes (0 = all cores) |
| `--seed` | Override the seed; use a new one for test sets |
| `--out` | Output file (default under `data/simulations/`) |

## train

```bash
umbra train data/simulations/sims_2000_seed42.npz
```

| Option | Meaning |
|---|---|
| `--out` | Model path |
| `--resume` | Continue from the last checkpoint (`<model>.ckpt`) instead of starting over |
| `--checkpoint-every` | Save a checkpoint every N epochs (default 5) |
| `--embedding` | Override `training.embedding`: `deepsets`, `conv` or `transformer` |
| `--fresh-per-epoch` | Simulate this many new systems every epoch (DATA then only supplies the validation split) |

## validate

```bash
umbra validate models/posterior.pt data/simulations/sims_300_seed1001.npz --plot coverage.png
```

Writes the calibration result into the model's run record; `umbra infer` and the web
app refuse models that have not passed. `--out` writes the report as JSON, `--plot`
a coverage plot (needs the `plots` extra).

## measure

```bash
umbra measure "KOI-142 b" --koi 142.01 --mission kepler --out kepler88b.ecsv
```

| Option | Meaning |
|---|---|
| `PLANET` | NASA Exoplanet Archive name, e.g. `'KOI-142 b'` |
| `--koi` | KOI for the Holczer mean ephemeris, e.g. `142.01` |
| `--mission` | `kepler` and/or `tess` (default `kepler`) |
| `--out` | Output ECSV of transit times (required) |
| `--search-hours` | Half-width of the TTV search window (default 24) |
| `--min-delta-chi2` | Detection threshold (default 25 = 5σ) |
| `--cache` | Download cache (default `data/raw`) |

## infer

```bash
umbra infer models/posterior.pt examples/data/kepler88b.ecsv --report report.json
```

The network's draws are a fast first guess. By default every period-ratio family they
contain is then refitted with the exact N-body likelihood, and the verdict comes from
that fit.

| Option | Meaning |
|---|---|
| `--stellar-mass` | Defaults to the value stored in TIMES |
| `--n` | Posterior draws (default 5000) |
| `--seed` | Random seed (default 0) |
| `--out` | Save the posterior draws |
| `--report` | Write the physics check as JSON |
| `--no-check` | Skip the physics check |
| `--workers` | Processes for the physics check (0 = all cores) |
| `--jitter` | Also fit an extra timing error for each family, and judge the fit by whether the residuals still contain a periodic signal |
| `--companion-times` | Measured transit times of the companion too (ECSV): fit both planets jointly instead of comparing period-ratio families |
| `--allow-uncalibrated` | Run even if the model has not passed `umbra validate` (not recommended) |

For MCMC error bars on a confirmed result, run
`examples/mcmc_from_check.py --check report.json`.

## sequential

```bash
umbra sequential models/kepler88/posterior.pt data/simulations/sims_60000_seed88.npz examples/data/kepler88b.ecsv
```

Starts from an amortized model and runs `--rounds` (default 3) rounds of
`--n-per-round` (default 20,000) simulations focused on one observed system. Output goes
to `<model dir>/tsnpe` unless `--out` is given.

## ui

```bash
umbra ui --port 8501 --address localhost
```

`--headless` skips opening a browser; `--address 0.0.0.0` shares the app on your
network. See [Web app](../tutorials/web-app.md).
