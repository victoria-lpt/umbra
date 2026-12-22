# Verdicts and warnings

Every analysis ends with a verdict from the exact N-body refit, plus a warning level
for a possible extra planet.

## Verdicts

| Verdict | Criterion | Reading |
|---|---|---|
| **confirmed** | One period-ratio family fits; all others worse by Δχ² > 25 | Quote the companion; get error bars with `examples/mcmc_from_check.py` |
| **ambiguous** | Several families fit comparably | The timing data alone cannot decide |
| **poor fit** | Even the best two-planet fit misses the data | Likely a third body, or underestimated errors (try `--jitter`) |

Most real systems come out **ambiguous**. Near resonance, very different companions
(for example a lighter, more eccentric one and a heavier, circular one) produce almost
the same timing signal.

## Another planet?

Every verdict also comes with a warning level: *likely*, *possible* or none.

After the best two-planet fit, the finder inflates the error bars until a typical
transit fits, then asks whether what is left is still ordered in time: a periodic
pattern, or a block of transits that drift away. Optimistic error bars leave white
noise; a planet the model lacks leaves structure.

- On 136 simulated two-planet systems with S/N < 30 it never fired.
- It warns on Kepler-396 with both planets' Kepler + TESS times and stays quiet on
  Kepler-88.
- It is conservative: it flags only planets whose pull is clearly visible in the
  residuals. For very strong signals it can also mean the search missed the right
  two-planet orbit.

### Data from two missions

When the times come from both Kepler and TESS (the `mission` column of the
[input file](file-formats.md)), the check treats them separately:

- **Error bars.** Each mission with at least 8 transits gets its own error inflation,
  measured around that mission's typical offset, so a block of transits that is late as
  a whole does not pass for a noisy one. Missions with fewer transits share one value.
- **Offset test.** If the warning fires, the orbit is refitted with a free timing offset
  between the missions (one per planet). The warning then says whether it stays, and
  how large the offset would have to be. An offset of a few minutes could be instrumental,
  so do not rely on that warning alone; an offset of hours could not.

For Kepler-396 an offset could replace the third planet only if TESS saw planet c almost
six hours late but planet b a few minutes early, which no instrument effect does.

The level itself (*likely*, *possible*) is not changed by the offset test. With only one or
two transits after the gap, a free offset can absorb almost anything, so a warning that
goes away there means "not settled", not "no planet".

In the web app, a *possible* or *likely* warning also draws the possible extra planet in
the orbit view: a dashed ring of unknown orbit, or the candidate orbits when research has
proposed some (see the [web app tour](../tutorials/web-app.md#result)).


![The warning banner on the Kepler-396 result](../images/ui/kepler396.webp)
