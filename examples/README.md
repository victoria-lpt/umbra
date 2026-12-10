# Examples

Run from the repository root (paths such as `examples/data/` are relative to it).

| Script | What it shows |
|---|---|
| `kepler88.py` | End to end on Kepler-88: fetch transit times, infer the companion, plots. Start here. |
| `kepler396_three_planet.py` | Kepler-396: does a third, non-transiting planet fit the transit times better than two? |
| `mcmc_from_check.py` | Proper error bars: MCMC started from a saved physics check (`ttvcompanion infer --report`). |
| `nested_joint.py` | Nested sampling (model evidence) for a joint fit; needs the `nested` extra. |
| `kepler88_likelihood.py` | Checks the neural posterior for Kepler-88 against the exact N-body timing likelihood. |
| `kepler396_tess_predictions.py`, `kepler396_prediction_page.py` | Dated TESS transit predictions for Kepler-396 and the [predictions page](../docs/predictions/kepler396.md). |
| `tdv_columns.py`, `tdv_sizing.py` | Transit-duration variations: add them to the example files, and check there is enough signal; see [design/tdv](../docs/design/tdv.md). |
| `catalog_data.py`, `kepler396_yeh_times.py` | Inputs for configs in `configs/`: the catalog-run targets, and Kepler-396 times as used by Yeh et al. (2026). |

`data/` holds transit times and saved results the docs and tests use.
`research/` holds one-off scripts that reproduce sections of the research log.
