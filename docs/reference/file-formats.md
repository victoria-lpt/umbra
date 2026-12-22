# File formats

Supply one [ECSV](https://docs.astropy.org/en/stable/io/ascii/ecsv.html) file per
planet. `ttvcompanion measure` and the web app's **Transits** step write this format from
Kepler/TESS light curves.

| Column | Unit | Meaning |
|---|---|---|
| `epoch` | | Transit number (integer; gaps are fine) |
| `time_bjd_tdb` | d | Mid-transit time, BJD in the TDB time scale |
| `sigma` | min | 1σ timing error |
| `mission` | | `kepler` or `tess`; used to [treat the missions separately](verdicts.md#data-from-two-missions) in the extra-planet check |

The metadata must give `stellar_mass_msun` (stellar mass in solar masses); the
command line can override it with `--stellar-mass`.

Example: [`examples/data/kepler88b.ecsv`](https://github.com/victoria-lpt/umbra/blob/main/examples/data/kepler88b.ecsv),
the 122 Holczer et al. (2016) transit times of Kepler-88 b.

## Both planets transit

If the companion transits too, give its times in a second file of the same format:

```bash
ttvcompanion infer MODEL kepler396b.ecsv --companion-times kepler396c.ecsv
```

Both planets are then fitted jointly instead of comparing period-ratio families. In
the web app, load both files in the **Transits** step.

## Tips

- Times must be BJD_TDB. Convert at input; everything inside works in BJD_TDB days.
- If the quoted errors may be too small, add `--jitter` to `ttvcompanion infer`.
- A model covers only the transiting period, stellar mass and number of transits it
  was trained on; the web app's **Models** panel shows which models cover your star.
