# Validation and limitations

## Tests

| Test | Outcome |
|---|---|
| Two N-body backends (REBOUND, TTVFast) | Agree to 10⁻⁴ s; match the analytic near-resonant TTV formula to ~10% |
| Calibration on held-out simulations | 50% / 68% / 95% credible intervals contain the truth 45–55% / 65–73% / 94–98% of the time (Kepler-88 model, all 9 parameters) |
| 168 injected companions | When the verdict is **confirmed** it is right 9 times in 11; many strong signals stay **ambiguous** |
| 84 Kepler TTV planets (Holczer, P = 10–30 d) | 5 confirmed, 78 ambiguous, 1 poor fit; the true neighbour's family is never excluded |
| Kepler-88 | **Confirmed**, matching the published Kepler-88 c to within 1% in mass |
| Kepler-396, Kepler-51 | **Poor fit**, correctly: two-planet models cannot explain them (a third planet fits Kepler-396, [research log §20](research-log.md#20-kepler-396-a-third-planet)) |
| Extra-planet warning on 136 simulated two-planet systems (S/N < 30) | Never fired |
| TESS-only timing | Too noisy so far |

Most real systems come out **ambiguous**. That is the honest answer when the timing data
allow several companions.

## Assumptions and limitations

- **Two planets, coplanar and edge-on.** The transiting planet's mass (and, in some
  configs, eccentricity) are fitted nuisance parameters; its phase and mean period are
  matched to the data.
- **No additional bodies in the network.** Multi-planet systems tend to give
  *poor fit*, and the extra-planet warning flags those whose residuals show it.
  Exact-likelihood fits can add a non-transiting third planet with the optional
  `prior.third_planet` block (see `configs/kepler396_three_planet.yaml`).
- **Valid only inside the training prior** (transiting period, stellar mass, number of
  transits). The app shows which models cover a given star.
- **Timing only.** Transit mid-times use a trapezoid model: fine for timing, not for
  depths or shapes. No photodynamical modelling.
- **Very strong TTVs** (hours): the optimiser can miss a solution that fits.
- **The extra-planet check is conservative.** It flags only planets whose pull is
  clearly visible in the residuals.

## Open prediction

Kepler-396's candidate third planets predict different transit times for planet c in
TESS's July–September 2027 observations: [Kepler-396 predictions](predictions/kepler396.md).
