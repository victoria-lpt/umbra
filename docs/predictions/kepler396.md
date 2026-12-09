# Kepler-396: predicted transit times, December 2026 – September 2027

**Made 9 December 2026, before any of these transits happened.** Fixed by the git tag
[`kepler396-predictions-2026-12`](https://github.com/victoria-lpt/umbra/releases/tag/kepler396-predictions-2026-12);
the fits behind it are in commit `27d9a46` on `main`. The numbers on this page will not
be edited after the release; later results go on a new page.

## What and why

Kepler-396 has two transiting planets, b (43 d) and c (88 d). Their transit times
wobble, and two planets alone cannot explain the wobble. A third, non-transiting
planet d fixes it (umbra [research log §20](../research-log.md#20-kepler-396-a-third-planet)).
The timing data allow three periods for d:

| Candidate | Fitted to | χ² | Masses b / c / d [M⊕] |
|---|---|---|---|
| **d at ~196 d** | Holczer + TESS times, 52 (2.75 min jitter) | 28.1 | 6.1 / 4.6 / 8.1 |
| **d at ~158 d** | Holczer + TESS times, 52 (2.75 min jitter) | 45.1 | 24.5 / 9.0 / 5.9 |
| **d at 144 d** | Yeh et al. (2026) model 3pA2, on their 56 times | 104 (theirs: 96) | 9.2 / 4.2 / 4.3 |

~196 d fits the times best, but the others are not ruled out. Each predicts c's next
transits **4.7–7.5 hours away** from ~196 d. So the next transits of c decide between
them, without any new modelling.

![Predicted transit times of Kepler-396 c and b for each candidate d, as offsets from the ~196 d solution](../images/predictions/kepler396_predictions.png)

## Predictions

Mid-transit times, geocentric UTC, ±1σ in minutes. TESS = TESS sector that observes
it. BJD_TDB for every row is in
[`kepler396_predictions_2026-12.csv`](kepler396_predictions_2026-12.csv)
(columns: candidate, planet, epoch, bjd_tdb, utc, sigma_min, tess_sector).
Epochs count from the Holczer + TESS linear ephemeris.

**Kepler-396 c**

| Epoch | TESS | d ~196 d | d ~158 d | d 144 d |
|---|---|---|---|---|
| 72 | – | 2026-12-14 05:57 ± 29 | 2026-12-13 22:26 ± 34 | 2026-12-13 23:43 ± 50 |
| 73 | – | 2027-03-12 18:15 ± 29 | 2027-03-12 11:51 ± 36 | 2027-03-12 12:09 ± 50 |
| 74 | – | 2027-06-09 06:19 ± 29 | 2027-06-09 00:53 ± 38 | 2027-06-09 00:32 ± 50 |
| 75 | S121 | 2027-09-05 18:28 ± 30 | 2027-09-05 13:47 ± 41 | 2027-09-05 12:44 ± 51 |

**Kepler-396 b**

| Epoch | TESS | d ~196 d | d ~158 d | d 144 d |
|---|---|---|---|---|
| 149 | – | 2026-12-27 01:01 ± 2 | 2026-12-27 00:33 ± 3 | 2026-12-27 01:34 ± 15 |
| 150 | – | 2027-02-08 00:47 ± 2 | 2027-02-08 00:20 ± 3 | 2027-02-08 01:19 ± 15 |
| 151 | – | 2027-03-23 00:29 ± 2 | 2027-03-23 00:01 ± 3 | 2027-03-23 01:02 ± 14 |
| 152 | – | 2027-05-05 00:13 ± 2 | 2027-05-04 23:45 ± 3 | 2027-05-05 00:44 ± 13 |
| 153 | – | 2027-06-16 23:55 ± 2 | 2027-06-16 23:25 ± 3 | 2027-06-17 00:27 ± 13 |
| 154 | S120 | 2027-07-29 23:41 ± 2 | 2027-07-29 23:10 ± 3 | 2027-07-30 00:11 ± 12 |
| 155 | S121 | 2027-09-10 23:27 ± 2 | 2027-09-10 22:55 ± 3 | 2027-09-10 23:57 ± 12 |

## How to check

TESS observes Kepler-396 again in **sectors 119–121, 3 July – 19 September 2027**.
A single TESS transit time of b or c is good to about ±20 min. Below, "σ" combines
both predictions' spreads and that 20 min.

| Transit | Decides | Predicted difference | Significance |
|---|---|---|---|
| **c, 5 Sep 2027 (S121)** | ~196 d vs ~158 d | 4.7 h | 5σ |
| **c, 5 Sep 2027 (S121)** | ~196 d vs 144 d | 5.7 h | 5.5σ |
| b, 29 Jul + 10 Sep 2027 (S120, S121) | ~158 d vs 144 d | 61 min | ~2.6σ each, ~3σ together |
| b, same | ~196 d vs either | ~30 min | ~1.5σ each |
| c, 5 Sep 2027 (S121) | ~158 d vs 144 d | 63 min | ~1σ |

- **The claim that can fail:** if d is at ~196 d, c transits on 5 September 2027
  near 18:30 UTC. If d is at ~158 d or 144 d, it transits near 13:00–14:00 UTC.
  One TESS transit of c separates these.
- **~158 d against 144 d** needs b's two TESS transits as well, and is only ~3σ.
- **Earlier chances:** c's transits on 14 December 2026, 12 March 2027 and
  9 June 2027 differ in the same way (5.5–7.5 h). They are hard from the ground:
  c's transit is shallow, and in December the Kepler field is low in the west after
  dusk. A space telescope or a well-placed observer with good photometry could
  still decide it before TESS.
- **If a transit lands far from all three** (several hours from every prediction),
  none of these solutions is right, and the model for planet d needs rethinking.

## How the spreads were made, and their limits

- **~196 d and ~158 d:** a Laplace approximation at each fit, shrunk until random
  draws fit the data as well as draws from the posterior would, then propagated
  through the N-body integrator (`examples/kepler396_tess_predictions.py`). For
  ~196 d these widths match the long MCMC's for most parameters, but are 2–2.5×
  too narrow for some. Treat them as **lower bounds**. The c verdict survives:
  with every model spread doubled, it is still ~3σ.
- **144 d:** the same method, at a refit of 3pA2 with all parameters free on Yeh
  et al.'s times (`examples/kepler396_prediction_page.py`). The refit moves b's
  transits by 12–15 min, more than that spread, because umbra's reproduction of
  3pA2 is not exact (χ² 104 against their 96). So the 144 d σ is that spread and
  this shift added in quadrature. The central times are 3pA2's own.
- **Times:** the integrator gives BJD_TDB. The UTC column removes the light-travel
  time across the Solar System and TDB − UTC, so it is the time at Earth's centre
  (topocentric differences are under a second).
- **~158 d on Yeh et al.'s times** gives c within 25–60 min and b within ~25 min of the ~158 d
  column (research log §20), so it is the same candidate.

Rebuild the CSV and figure (~1.5 min on 4 cores):

```bash
uv run python examples/kepler396_prediction_page.py --workers 4
```
