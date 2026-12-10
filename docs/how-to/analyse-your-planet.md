# Analyse your own planet

## 1. Get transit times

Choose one:

- **Web app, Star step:** look the planet up in the NASA Exoplanet Archive. For Kepler
  systems, give the KOI to fetch published Kepler transit times (Holczer et al. 2016).
- **Measure from light curves:**
  `ttvcompanion measure "KOI-142 b" --koi 142.01 --mission kepler --mission tess --out times.ecsv`
- **Bring your own:** write an ECSV in the [file format](../reference/file-formats.md),
  with times in BJD_TDB and errors in minutes.

## 2. Find a model that covers it

A model is valid only inside its training prior: transiting period, stellar mass and
number of transits. In the web app, **Models** shows which trained models cover the star
you loaded. If none does, [train one](train-a-model.md).

## 3. Run the search

Web app: **Search**. Command line:

```bash
ttvcompanion infer models/<name>/posterior.pt times.ecsv --report report.json
```

- Add `--jitter` if the quoted timing errors may be too small.
- If the companion also transits, add `--companion-times companion.ecsv` to fit both
  planets jointly.

## 4. Read the result

Look at the [verdict and the extra-planet warning](../reference/verdicts.md):

- **confirmed:** quote the companion and get error bars with
  `examples/mcmc_from_check.py --check report.json`.
- **ambiguous:** the timing data alone cannot decide; the report lists which families
  remain. The forecast shows when new transits would separate them.
- **poor fit:** likely a third body or underestimated errors.

## 5. Export

Web app: **Export** writes the transit times (ECSV), the JSON report and a LaTeX table.
On the command line, `--report` writes the JSON report.
