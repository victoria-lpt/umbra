# Design: transit duration variations (TDVs) as a network input

Status: PRs 0–3 done (sizing, data, simulator, exact likelihood); PRs 4–6 on hold.
Roadmap science item 1.

## Why

Near a mean-motion resonance, transit *times* trade the perturber's mass
against free eccentricity (research log, sections 14 and 19: Kepler-396's
m_b ≈ m_c valley). Transit *durations* see a different combination:

- The sky velocity at mid-transit is v ∝ (1 + e sin ω) / √(1 − e²), so the
  duration changes as D ∝ 1/v ≈ 1 − k with k = e sin ω.
- The free eccentricity precesses slowly. Over the Kepler baseline it is
  nearly constant and goes into the mean duration, which we subtract.
- The **forced** eccentricity oscillates on the TTV super-period. Its size is
  roughly δe ≈ μ' |f| / (j |Δ|) for a j:j−1 pair (Lithwick, Xie & Wu 2012;
  N-body TDV amplitudes are 1.2× this for the inner and ~0.8× for the outer
  planet near 2:1, PR 2 test 4), where μ' is the
  perturber's mass ratio, f the resonance coefficient (≈ 1.19 for the inner
  planet of a 2:1 pair, ≈ 0.43 for the outer one) and Δ the distance from
  resonance. It does **not** depend on the free eccentricity.

So the TDV amplitude measures μ'/Δ directly, which is the term that timing
alone mixes up with Z_free. With Δ fixed by the period ratio, TDVs measure the
mass. If the orbit is not edge-on, the impact parameter b also changes with the
orbital distance (b ∝ r ∝ 1 − k), which scales the signal up or down (below).

### Is the signal big enough? (sizing check, `examples/tdv_sizing.py`)

Observed: Holczer table3, ignoring rows with `f_TDV = *`, `Out ≠ 0` or
`Over = 1`. The amplitude is a sinusoid at the TTV super-period, fitted with a
constant and a linear trend. Predicted: short REBOUND runs over the Kepler
baseline, velocity part only (b̄ = 0).

| Planet | TDVs used | median σ_TDV | χ² about the mean / dof | Observed amplitude | Predicted amplitude |
|---|---|---|---|---|---|
| Kepler-88 b (KOI-142.01) | 119 | 0.022 | **255 / 118** | **0.0196 ± 0.0031** | 0.021 (the finder's MCMC); 0.013 at half m_c |
| Kepler-396 b (KOI-2672.02) | 29 | 0.015 | 37 / 28 | 0.005 ± 0.006 | 0.0002 (valley) to 0.0015 (published) |
| Kepler-396 c (KOI-2672.01) | 12 | 0.0046 | 19 / 11 | 0.009 ± 0.003 | 0.0001 (valley) to 0.0013 (published) |

TDVs are fractional, so these are fractions of the duration.

- **Kepler-88 b has detected TDVs (6σ), and the timing solution predicts them.**
  Nesvorný et al. (2013) also reported TDVs for KOI-142. On its own the TDV
  amplitude would give m_c to roughly ±20%, while timing already gives ±1%.
  So for Kepler-88 TDVs are a consistency check of the model, not new
  information.
- **The free eccentricity hardly matters, as expected.** At fixed masses,
  circular and eccentric runs give the same amplitude (Kepler-396 valley:
  0.00020 vs 0.00021).
- **Kepler-396 is out of reach.** Every solution, from the valley's low end to
  the published 75.5 / 17.9 M⊕, predicts S/N ≤ 0.4 in either planet. Kepler
  TDVs cannot tell them apart. c's fitted amplitude (0.009 ± 0.003) is larger
  than any prediction, but its overall χ² (19 for 11, p = 0.06) is not
  significant.
- **Holczer gives TDVs for only about half the KOIs.** 44 of 89 multi-transit
  KOIs in the cache have them, presumably those with higher S/N.

So the sizing check (PR 0, done) says **no-go for the network PRs 4–6 for
now**; see "Go/no-go" in section 6.

> **Side finding (now fixed):** Kepler-396 b epoch 19 in Holczer has
> `Out = 56`, `Over = 1` (it overlaps a transit of c), TPV 2.36, TDV 0.34 and
> an O−C error of 0.7 min against 2 min for its neighbours. It had entered
> every Kepler-396 fit, because `holczer_from_table` drops only `f_O-C = *`.
> PR #16 removes it from `examples/data/kepler396b.ecsv` and
> `kepler396b_kepler_tess.ecsv`. The general rule for `Out`/`Over` rows is
> still open (open question 1).

---

## 1. Data

### Sources

1. **Holczer et al. 2016, table3 (first choice for Kepler).** It is the same
   VizieR table the finder already reads (`J/ApJS/225/9/table3`), so no new download is
   needed. Columns: `TDV` is the fractional duration variation (dimensionless),
   with `e_TDV` and the flag `f_TDV`. `TPV`, `Out` and `Over` are also useful.
   See "What Holczer's TDV measures" below.

### What Holczer's TDV measures (open question 2, settled)

From the paper (arXiv:1606.01744, sections II.2–II.5). The VizieR ReadMe could
not be read: the CDS server returned 404 on 2026-12-08.

- **Template:** all transits of a KOI are folded and fitted with one model.
  This is a Mandel–Agol model with quadratic limb darkening for 2579 of 2599
  KOIs (Legendre or Fermi-function shapes for the rest). The model is
  averaged over the 30-min long-cadence exposure.
- **Per transit:** first a grid search in time with duration and depth fixed.
  Then a Nelder–Mead fit with **time, duration and depth free together**. The
  template is rebuilt from the new times and the fit repeated (three
  iterations).
- **TDV** = the duration found for that transit, as a fractional change
  relative to the **duration of the transit model** (the template), not to
  the mean of the transits. Only the duration scale changes; the template's
  shape (ingress fraction, limb darkening) stays fixed. In effect it is a
  **stretch of the template's time axis**, TDV = stretch − 1. The paper does
  not say whether the duration parameter is T14 or another duration, but for a
  stretch of a fixed shape that does not matter.
- **Errors:** from the inverted Hessian. If the Hessian is singular, the error
  is set to the KOI's median error and flagged with `*` (that is `f_TDV`). The
  paper checks timing errors against scatter, but not TDV errors.
- **Coverage:** durations and depths only for KOIs with transit S/N > 10 and
  duration > 1.5 h (779 KOIs, 64k transits after outlier and overlap
  removal). All others have timing only, which matches the ~50% seen in the
  cache.
- **Flags:** `Over = 1` marks a transit within about two durations of another
  planet's transit with a comparable signal. `Out` codes number the outlier
  tests in the order the paper lists them. The text and table footnote
  disagree on the count, so the finder treats any `Out ≠ 0` as an outlier.
- The template is the fit to the folded transits, so the weighted mean TDV is
  close to zero but not exactly (−0.002 for KOI-142.01). We treat it as a
  nuisance and subtract it, in data and simulations alike.
2. **The finder's own light-curve fits (later, mostly for TESS).** `measure_transit_time`
   already fits a `duration` per transit, but `MeasurementReport.to_transit_times`
   drops it, and its error is never computed (it would be `cov[2, 2]`). The free
   trapezoid ingress correlates strongly with duration. Before using its durations,
   change to a template fit: stack the transits into a shape, then fit each transit
   for (tc, stretch, depth, baseline). This matches Holczer's definition, where the
   stretch − 1 is the TDV. TESS durations of Kepler-88/396 will have errors of
   tens of percent and will mostly enter as missing (see §3).

Flags: a TDV row is used only if `f_TDV ≠ *`, `Out = 0` and `Over = 0`.
Whether `Out`/`Over` should also drop the **timing** row is a separate decision
(open question 1).

### Storage

**Domain.** Add two optional fields to `TransitTimes`:

```python
tdv: FloatArray | None = None  # fractional duration variation, NaN = not measured
sigma_tdv: FloatArray | None = None  # 1-sigma, NaN where tdv is NaN
```

Validation: both or neither; same length as `epochs`; `sigma_tdv > 0` wherever
`tdv` is finite. One object keeps times and durations aligned by epoch
through `merge`, sorting, `observe` and the store, and the 30+ existing call
sites stay unchanged (the default is None). A separate `TransitDurations` type
was considered. It keeps `TransitTimes` smaller, but every function that
filters or merges transits would need to keep the two in step, which is how
alignment bugs creep in. `TimingResiduals` gets the same two fields, copied
through by `timing_residuals`.

**ECSV** (`data/store.py`): optional columns `tdv` (dimensionless) and
`sigma_tdv`, written only when present, NaN for transits without a duration.
`load_transit_times` reads files with or without them, so old files keep working.
`merge` fills NaN for parts with no durations. The metadata records the source
(`tdv_source: holczer2016 | umbra`), because the two definitions differ slightly.

**Catalog** (`data/catalogs.py`): `holczer_from_table(table, durations=True)`
fills the new fields from `TDV`/`e_TDV` and applies the flags above.

## 2. Simulation

### Geometry: tilt the observer, not the orbits

Today the model is coplanar and edge-on (REBOUND orbits in the x–y plane,
observer along +x), so every transit has b = 0. For a **coplanar** system, the
inclination to the sky is only a rigid rotation of the whole system about the
sky-plane y axis. The dynamics are unchanged. The transit condition (y = 0,
x > 0) is unchanged too, so the TTVs stay the same to O(δ²).

So the N-body code does not need an inclination parameter. It reports, at each
mid-transit n:

- r_n: the star–planet distance, and
- v_n: the sky-plane speed (the velocity component perpendicular to the line of sight).

A pure-numpy duration model (`simulation/duration.py`) then computes, for a mean
impact parameter b̄ and radius ratio p, the quantity Holczer measures: the
**stretch** of a fixed-shape template that best matches each transit (§1):

```
b_n   = b̄ · r_n / mean(r)            # coplanar: b ∝ r at conjunction
s_n   = S(b_n; b̄, p) · v̄ / v_n         # stretch vs the template at (b̄, v̄)
tdv_n = s_n / mean_w(s) − 1          # template ≈ fit to all transits
```

- **Velocity part, exact:** a change in sky speed only rescales the time axis,
  so the shape is unchanged and the stretch is exactly v̄/v_n.
- **Impact-parameter part, approximate:** changing b changes T14 and T23 by
  different amounts, so the shape changes and no stretch fits it exactly.
  S(b_n) is the best-fit stretch. Its first version is the mid-ingress to
  mid-egress duration, [√((1+p)² − b²) + √((1−p)² − b²)] / 2, divided by its
  value at b̄. PR 2 checks this against a numerical least-squares stretch fit
  of a limb-darkened, 30-min-averaged transit (as Holczer's template is). If
  they differ by more than 10% of the TDV, use a small table of dS/db over
  (b̄, p) from that fit instead. It is cheap and computed once.
  **PR 2 result** (quadratic limb darkening u = 0.4, 0.25, ~3 h transit,
  30-min binning, free depth): d ln S/d ln b from the chord formula is within
  10% of the fit for b̄ ≤ 0.7 (2–9%, i.e. ≤ 2% of the TDV for b̄ ≤ 0.5), but
  10% (p = 0.03) to 26% (p = 0.08) too large at b̄ = 0.85. So the chord S is
  kept for b̄ ≲ 0.75; if PR 3 lets `impact_b` go higher (check Kepler-88 b's
  b̄), it needs the dS/db table first.
  **PR 3 check** at Kepler-88 b's p = 0.0386: the chord slope is 4% too large
  at b̄ = 0.6 and 8.5% at 0.77 (light-curve b̄). Close to the cancellation
  that is a large error in the TDV itself, but with b̄ free it only shifts
  the fitted b̄ (by ≈ +0.01 at 0.6). The joint fit gives b̄ = 0.59, so the
  table is not needed yet.
- **Template reference:** Holczer's template is the fit to all folded
  transits, so the TDVs are relative to roughly the weighted mean. The model
  divides by the weighted mean stretch, and the likelihood removes a constant
  offset as well (§4).

R* cancels in the fraction, so no stellar radius is needed. Linearised:
d ln D ≈ −δk · (1 − b̄²/((1+p)² − b̄²)), where δk = d(e sin ω) at transit. The b
term works against the velocity term and cancels it near b̄ ≈ 0.7. So b̄
matters, and it is a parameter (§3 and §4). For grazing transits (b_n > 1 − p),
S uses the T14 term only. If b_n > 1 + p at any transit, the sample is rejected,
because the planet would stop transiting.

Mutual inclination (nodal precession, which changes b̄ itself) is out of scope;
see "Later".

### Backends

`TransitTimeSimulator` gains a second method. `transit_times` stays as a thin
wrapper, so no existing caller changes:

```python
class TransitStates(NamedTuple):
    times: FloatArray  # days from t=0
    r: FloatArray  # AU, star–planet distance at mid-transit
    v_sky: FloatArray  # AU/day


def transit_states(self, system, span_days, planet=0) -> TransitStates: ...
```

- **REBOUND:** after the Newton refinement at the y = 0 crossing, read
  |r_rel| and √(vy² + vz²) from the relative state. This costs nothing extra.
- **TTVFast:** `_ttvfast` already returns `rsky` and `vsky` per transit, and
  `TTVFastSimulator` currently throws them away (`planet_idx, _, times, _, _`).
  In edge-on geometry rsky ≈ 0, so rotate the initial cartesian state by a fixed
  small angle δ₀ (1e-3 rad) about the sky axis. Then r_n = rsky_n / sin δ₀
  exactly, and the TTVs change by O(δ₀²). We must check that TTVFast's transit
  time (minimum sky separation) still matches REBOUND's (y = 0) to well below a
  second (a test in PR 2).

**Cost:** zero extra N-body work, plus O(n_transits) numpy per system. That is
well under 1% of the ~0.2 s per system.

### Observation noise

`ObservationModel.observe` adds Gaussian noise to tdv_n and applies a second,
independent missing mask for durations:

- **σ_TDV per transit is drawn jointly with σ_t from one real row**
  (`sigma_file` gains a `sigma_tdv` column). Both errors scale with the
  transit's S/N, and drawing them independently would break that correlation.
  `sigma_tdv_constant` is used when the file has none.
- `durations.missing_fraction`: per-transit loss, matching Holczer's NaNs and
  flagged rows.
- `durations.series_dropout`: the probability that a whole system has no
  durations (e.g. 0.3). With this, one network handles KOIs with and without
  Holczer TDVs and falls back to timing-only behaviour.
- `durations.jitter`: an optional extra error added in quadrature, drawn from a
  range, in case the quoted errors are too small.
- Per-window σ for TESS: either a large constant or "always missing".

After noise, subtract the weighted mean TDV (as Holczer's near-zero mean
implies), in both simulated and real data.

## 3. Network input

### Feature layout v2

Stored per transit (ragged rows), `N_ROW_CHANNELS` 3 → 6:

```
[time_frac, asinh(O−C min), log(σ_t min),
 asinh(100·tdv) · has_dur, log(100·σ_tdv) · has_dur, has_dur]
```

`pad_batch` adds the padding mask as before, giving 7 channels in the dense layout.

- **Scaling:** 100·tdv is a percentage. Real values are about 0.1–10, and asinh
  keeps outliers bounded, like O−C. The σ channel uses log, like timing.
- **Missing durations:** the two value channels are 0 and `has_dur = 0`. The
  padding mask and `has_dur` stay separate: padding means "no transit",
  `has_dur = 0` means "transit without a duration".
- **The layout is a versioned object, not module constants.**
  `FeatureLayout(durations: bool)` sets `n_row_channels`, `n_channels`
  and `feature_dim(width)`. `features.N_CHANNELS` and friends remain as
  aliases for the timing-only layout, so old code and tests keep working.
- **Storage cost:** 6 float32 instead of 3 per transit, so ~1 KB grows to
  ~1.7 KB per system (1M systems ≈ 1.7 GB in RAM, still padded per batch).

### Embeddings

`_split` and the three embeddings take `n_channels` from the layout instead of
importing constants:

- `ConvEmbedding`: `inp = Conv1d(n_channels, hidden, 1)`. `has_dur` is already an
  input channel, just as the padding mask is, so the convolutions can learn to
  skip missing durations. Nothing else changes. TTVs and TDVs share the
  super-period, so neighbouring transits carry the useful TDV structure (slope,
  phase relative to O−C), which is exactly what conv sees.
- `TimingEmbedding` (DeepSets): `phi` input becomes `n_channels − 1`.
- `TransformerEmbedding`: `inp` input becomes `n_channels − 1 + 2·n_freqs`.

All of them stay exactly invariant to padding width; existing tests extend to v2.

### Context and θ

- **Context unchanged in v1** (mean period, stellar mass). Fractional TDVs do
  not need R* or ρ*.
- **θ gains `impact_b`** (mean impact parameter, uniform on
  `prior.impact_parameter`), after the sampled parameters and before
  `period_b_offset`. It sets the sign and size of the b term, so it must be
  inferred, or at least marginalised over. Targeted configs (`kepler88.yaml`)
  narrow its range to the light-curve value ± its error, as is already done for
  period and mass.
- **The radius ratio p is sampled but not inferred.** It comes from a narrow
  `prior.radius_ratio` and is marginalised, like phase_b, since its effect is
  small.
- `to_system` dispatches on `len(theta)` (6/8/11/13). Geometry parameters must
  be removed **by name** before that call, in both `simulate_one` and
  `system_from_posterior`; never by length. This is a risk; see Risks.
- **Later option:** a `b_obs` context entry (the light-curve impact parameter
  with noise), so one general network can use it without a narrow prior.

### Model files and real data

- `TrainedPosterior` saves `layout` (and `theta_names` already includes
  `impact_b`). Old `.pt` files without a layout load as timing-only.
- `apply.encode_observation` builds v2 rows if the model has durations. If the
  data have none, every row gets `has_dur = 0`, which training covered through
  `series_dropout`. A timing-only model fed data with durations ignores them
  and prints a note.
- CLI/config: an `observation.durations` block (absent = off) and
  `prior.impact_parameter`/`prior.radius_ratio` (required when it is on).
  `ttvcompanion infer` uses ECSV TDV columns when present.

## 4. Exact-likelihood path

`TimingLikelihood(..., durations: bool = False, tdv_jitter: float = 0.0)`:

- **Model:** after `_match` (phase and period scale), call `transit_states`
  on the matched system at the observed epochs and apply the duration model
  with θ's `impact_b` and a fixed p (from config or catalog).
- **Residuals:** (tdv_obs − tdv_model − c)/σ_tdv, where c is the best weighted
  constant. It is removed analytically, like the linear ephemeris for times.
  Only transits with a finite tdv count. `residuals()` appends them after b's
  and the companion's residuals, so `refine`, `chi2`, `chi2_many`, MCMC and
  nested sampling all work unchanged.
- **Companion durations:** in joint fits (`companion=`), c's TDVs are used too
  if present, with the companion's own `impact_b_c` (needed for Kepler-396 c).
- **Error terms:** `sigma_all` gains the TDV σ (with `tdv_jitter` in
  quadrature), so `neg2_log_like` and `fit_jitter` stay correct. Fit the TDV
  jitter separately from the timing jitter, because they measure different
  things.
- **`ANGLE_NAMES`/bounds:** `impact_b` is an ordinary bounded parameter.
- **Diagnostics:** report χ²_time and χ²_tdv separately, and apply the
  `residual_fap` periodogram to the TDV residuals too.

This path needs no training, so it is the cheapest real test: refit Kepler-88
with durations, and redo the Kepler-396 mass profile (section 19) with b's and
c's TDVs, to see whether any cell's χ² changes.

**Done (PR 3).** As above, plus: `with_geometry` appends the impact
parameters to names and bounds; `chi2_parts` gives χ²_time, χ²_tdv(b) and
χ²_tdv(c); `with_tdv_jitter` mirrors `with_jitter`; `tdv_slice` locates the
TDV residuals for `fit_jitter` and `residual_fap`. With durations, one
`transit_states` run per planet gives both the times and the states (for
TTVFast the tilt moves the times by ~0.01 s). Results (research log section
22): Kepler-88 b̄ = 0.588 ± 0.022 with the masses unchanged; Kepler-396
χ²_tdv is 54.6–56.6 in every profile cell, so no cell moves.

## 5. Validation plan

### Unit tests (fast, no network, CI)

1. **Duration model:** circular edge-on orbit with b̄ = 0 gives tdv ≡ 0; one
   eccentric orbit agrees with the analytic D ∝ (1 + e sin ω)⁻¹ to 1e-6; the
   b-term linearisation matches; grazing transits are handled, and non-transits
   are rejected. The approximate S(b) matches a numerical stretch fit of a
   limb-darkened, 30-min-averaged template (the Holczer-style check, §2).
2. **Zero-mass companion** gives tdv = 0 to numerical precision in both backends.
3. **REBOUND vs TTVFast:** r_n and v_sky agree (TDV to < 1e-4) on the systems
   already used for the timing agreement test. TTVFast times with the δ₀ tilt
   match the untilted times to < 1 s.
4. **Forced-eccentricity amplitude** vs the Lithwick–Xie–Wu estimate near 2:1
   (order of magnitude, as in section 17 for TTVs).
5. **Store/catalog:** ECSV round trip with and without TDV columns; old files
   load; `merge` fills NaN; the Holczer parser applies `f_TDV`/`Out`/`Over`
   (a fixture with the Kepler-396 b epoch-19 row).
6. **Features/embeddings:** v2 encode/decode round trip; all-missing durations
   give `has_dur = 0` everywhere; all three embeddings are padding-width
   invariant with 7 channels; timing-only models still load and give identical
   output.
7. **Likelihood:** at the true θ, χ²_tdv ≈ N_tdv on simulated data;
   `durations=False` reproduces today's χ² exactly.

### Simulated check: do TDVs narrow the posterior?

1. **Exact likelihood first (cheap, deterministic):** simulate a
   Kepler-396-like and a Kepler-88-like system with Holczer-like errors and
   cadence. Profile χ² along the mass–eccentricity valley with and without TDVs.
   This answers "is there information?" without training, and checks the
   sizing table above.
2. **Network:** two `kepler88.yaml`-style models with the same budget (same
   fresh-simulation epochs, conv embedding), one timing-only and one
   timing+TDV. Compare on the same held-out set:
   - SBC/coverage for both (`ttvcompanion validate`); the TDV model must stay calibrated;
   - 68% widths of `log10_mass_c_earth`, `ecc_c` (and `ecc_b`), and the
     mass–eccentricity correlation coefficient;
   - the same metrics split by whether durations are present
     (`series_dropout`), to show the network falls back gracefully.
3. **Injection test** on Kepler-88's real cadence with real σ_t and σ_TDV pairs
   (like section 9).

### Real targets

- **Kepler-88 (first):** TDVs are detected (χ² 255/118), the masses are known
  (MCMC 211.9 ± 1.8 M⊕), and Nesvorný et al. (2013) reported TDVs. Success means
  the exact fit with durations reproduces the observed TDVs at the timing
  solution (χ²_tdv ≈ N). The sizing check already shows the amplitudes agree.
- **Kepler-396:** the sizing check rules it out as a TDV target with Kepler
  data (S/N ≤ 0.4 for every solution).

## 6. Scope and steps

Each PR is small, independently mergeable, and leaves `main` working. Run
nothing heavy while the current fits are running.

| # | PR | Content | Effort |
|---|---|---|---|
| 0 | **Sizing** (done) | `examples/tdv_sizing.py`: Holczer TDV stats per KOI (χ² about the mean, flags) plus forced-e amplitude for Kepler-88/396 from a few REBOUND runs; a research-log note. Go/no-go for PRs 4–6. | 0.5 d |
| 1 | **Data** (done) | `TransitTimes.tdv/sigma_tdv`, ECSV columns, `merge`, Holczer parsing with `f_TDV`/`Out`/`Over`; TDV columns added to `examples/data/kepler88b.ecsv`, `kepler396{b,c}.ecsv` and the `_kepler_tess` files by `examples/tdv_columns.py` (rows and metadata kept, so b's epoch 19 stays dropped); tests 5. | 1 d |
| 2 | **Simulator** (done) | `transit_states` (REBOUND + TTVFast with δ₀ tilt), `simulation/duration.py`; tests 1–4. No behaviour change for existing users. | 1.5 d |
| 3 | **Exact likelihood** (done) | `TimingLikelihood(durations=…)`, `impact_b` (+ `impact_b_c`), TDV jitter, split χ² report; Kepler-88 refit with TDVs and the Kepler-396 profile with TDVs; research-log section. | 1.5 d + CPU |
| 4 | **Observation + features** | Noise model (joint σ draws, missing, series dropout, jitter), `FeatureLayout` v2, ragged dataset v2 with backward-compatible load; tests 6 (features). | 1.5 d |
| 5 | **Network** | Layout-aware embeddings, layout saved in `TrainedPosterior`, `apply`/CLI/config, `impact_b` in θ via name-based splitting; tests 6 (embeddings). | 1 d |
| 6 | **Experiment** | Timing-only vs timing+TDV models on Kepler-88; SBC, widths, injection; README/research-log. | 1 d + training hours |

PRs 1 and 2 can run in parallel; 3 needs both; 4 needs 2; 5 needs 4; 6 needs 5.
**Go/no-go (from PR 0):**

- **PRs 1–3: go, at low priority.** They are cheap and give a TDV consistency
  check in exact fits (Kepler-88 now, and a test for missing physics such as
  mutual inclination).
- **PRs 4–6 (network): no-go for now.** The TDV signal scales with μ'/Δ. It is
  detectable only for massive perturbers, where timing already pins the mass
  (Kepler-88: ±20% from TDVs against ±1% from timing). In the degenerate
  low-mass regime (Kepler-396) the predicted S/N is ≤ 0.4.
- **What would reopen PRs 4–6:** running the sizing check over the section 16
  catalog KOIs that have Holczer TDVs, and finding systems where the
  solutions timing allows differ in predicted TDV amplitude by ≥ 3σ.

**Later (not in this design):** mutual inclination (nodal precession changes
b̄; needs real 3D tilts and R*/ρ*), the finder's own template-stretch TDVs for TESS,
a `b_obs` context entry, and the photo-eccentric constraint (absolute duration
with ρ* constrains e_b sin ω_b, which bears directly on the degeneracy).

### Open questions

1. **Holczer `Out`/`Over` rows in timing.** Kepler-396 b epoch 19, an
   overlapping transit with a suspicious 0.7 min error, was dropped by hand in
   PR #16. Should `holczer_from_table` drop every `Over = 1` row (and which
   `Out` codes) from O−C as well? That would change catalog-run inputs, so it
   needs its own PR and a re-check of section 16.
2. ~~What exactly is Holczer's TDV?~~ **Settled:** a fractional stretch of the
   KOI's fixed-shape template, fitted together with time and depth (see §1).
   Still open: the exact `Out` code list (the CDS ReadMe was unreachable), and
   whether Holczer's TDV errors are realistic. They were never checked against
   scatter.
3. ~~Infer `impact_b` or fix it?~~ **Settled (PR 3): infer it.** For
   Kepler-88 the amplitude needs b̄ = 0.59 ± 0.02; fixing it at 0 would
   make the TDVs fit worse than no model (research log section 22).
4. ~~How does TTVFast define its transit time and rsky?~~ **Settled (PR 2):**
   mid-transit is the minimum astrocentric sky separation (x·ẋ + y·ẏ = 0,
   z > 0), found with a two-body drift from the neighbouring steps;
   rsky = √(x² + y²), vsky = √(ẋ² + ẏ²) there. With the tilt this differs
   from REBOUND's y = 0 crossing by ≈ e P δ₀²/(2π): 0.01 s at δ₀ = 1e-3, so
   `transit_times` stays untilted and the two agree to < 1 s. rsky/sin δ₀
   matches REBOUND's r to ~3e-7 and the TDVs to < 1e-6.
5. **Is Kepler-88 b's TDV signal all forced eccentricity?** PR 3: the
   timing solution predicts the phase and shape; with b̄ free χ²_tdv is
   196 / 119 (TDV jitter 0.018, no periodic residual). So yes, up to errors
   that look ~30% too small. Earlier note: the amplitude
   matches (0.020 observed vs 0.021 predicted). The PR 3 fit checks the phase
   and χ²_tdv; keep a TDV jitter term.

### Risks

- **The signal is too small where we most want it.** This is now confirmed
  for Kepler-396. TDVs scale with μ'/Δ, so they are large only where TTVs are
  large and timing already constrains the masses. Mitigation: the go/no-go
  below.
- **Model misspecification:** mutual inclination or a third planet produce
  TDVs the coplanar model cannot. Fitting them with
  velocity TDVs alone could bias masses upward. Mitigation: TDV jitter, a
  residual periodogram on TDVs, report χ²_tdv separately, and never let TDVs
  silently override timing.
- **Catalog systematics:** 30-min long cadence, spots and limb darkening
  affect durations more than times. Mitigation: the flags above, jitter, and
  comparing Holczer with the finder's own fits on Kepler-88.
- **Parameter bookkeeping:** `to_system` dispatches on length. Adding
  `impact_b` without name-based splitting would silently mis-assign
  parameters. Mitigation: split by name in one helper, with a test for each of
  the 6/8/11/13 layouts plus geometry.
- **Network regression:** extra channels add noise for timing-only data.
  Mitigation: `series_dropout`, and the PR 6 comparison on the duration-free
  subset must match the timing-only model.
- **Model compatibility:** old `.pt` files and datasets must keep loading
  (default layout = timing-only; tested).
