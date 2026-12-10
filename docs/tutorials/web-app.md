# Web app

Run `ttvcompanion ui` from the project root (it needs the `ui` extra). It opens
<http://localhost:8501>; use `--address 0.0.0.0` to share it on your network and
`--headless` to skip opening a browser.

## Start screen

![Start screen with the Kepler-88 and Kepler-396 examples](../images/ui/start.webp)

The steps on the left are:

1. **Star:** look up a transiting planet in the NASA Exoplanet Archive. Kepler systems
   are often listed by KOI; giving the KOI fetches published Kepler transit times
   (Holczer et al. 2016) and a mean period.
2. **Transits:** load an ECSV of transit times, or measure mid-times now from Kepler/TESS
   light curves via MAST.
3. **Search:** run the network and the physics check.
4. **Export:** ECSV, the JSON report and a LaTeX table.

**Recent analyses** on the start screen reopen earlier results without recomputing.

## Result

![Kepler-88 result: orbit sketch, O − C timing strip and the verdict](../images/ui/result.webp)

The orbit sketch shows the transiting planet and the inferred companion. Drag along the
timing strip to see where the companion was at each transit. Switch the strip to
**Residuals** (data − model, in σ), tick **published** to overlay the published
solution, or hover a point for its values. Opening a step's panel moves the view aside
instead of covering it.

The panel on the right gives the verdict, the companion's mass, period, period ratio and
eccentricity, and the χ² of the fit. When the companion also transits, both planets are
fitted together:

![Kepler-396: joint fit of both planets, the extra-planet warning, and dashed candidate orbits for planet d](../images/ui/kepler396.webp)

The banner appears when the [extra-planet check](../reference/verdicts.md#another-planet) finds
structure that the two-planet model cannot explain. The orbit view then draws the
possible extra planet, clearly marked as hypothetical:

- **No known candidates:** a faint dashed ring and a blurred "?" body just outside the
  outermost modelled orbit, labelled "Possible extra planet: orbit unknown". The check
  says that another planet is there, not where, so no period or mass is shown.
- **Candidate orbits from research:** one dashed ring per candidate, the preferred one
  stronger. For Kepler-396 these are planet d at ~144 d (Yeh et al. 2026) and ~158 d
  and ~196 d (this tool's three-planet fits), linked to the
  [Kepler-396 predictions](../predictions/kepler396.md).

A saved analysis can carry such candidates as `candidate_orbits` in its `meta.json`.

## Report and orrery explorer

| Report | Orrery explorer |
|---|---|
| ![Network posterior, residual periodogram and forecast](../images/ui/report.webp) | ![Move a companion and watch the exact N-body TTVs change](../images/ui/explore.webp) |
| Network posterior with the N-body best fit (×), Lomb–Scargle periodogram of the residuals with false-alarm levels, posterior-predictive O − C and a forecast of future transits | Sliders for the companion's mass, period ratio, e, ω and phase. Transit times are exact N-body (TTVFast); TTV amplitude, nearest resonance and super-period update live |

## Models

![Models panel: training summary and calibration plot for each trained model](../images/ui/models.webp)

**Models** lists every trained model: what it was trained on, how long it took, and its
calibration (coverage of credible intervals on held-out simulations). Models that have
not passed `ttvcompanion validate` are marked, and the app shows which models cover the star
you loaded. The panel also prints the commands to train a model for a new config.
