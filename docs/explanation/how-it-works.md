# How it works

## Transit timing variations

A lone planet transits at a fixed period. A second planet pulls on it, so each transit
comes a little early or late. Near a mean-motion resonance (period ratio close to 2:1,
3:2, …) these shifts add up into a slow, large oscillation, the TTV "super-period".
The size and shape of that signal depend on the companion's mass, period and
eccentricity, which is what makes the companion detectable even if it never transits.

## Step 1: a neural posterior

Running an N-body integration for every guess is slow, so a neural network learns the
inverse problem from simulations instead:

1. Draw companions (and the transiting planet's nuisance parameters) from the prior.
2. Integrate each system with an N-body code (REBOUND or TTVFast) and record the
   transit times, with realistic gaps and timing errors.
3. Train a neural posterior estimator (`sbi`, a normalizing flow) to map transit times
   to companion parameters.

Once trained, the network gives a posterior for a new system in seconds. This is
*amortized simulation-based inference*. Every model is checked for calibration on
held-out simulations (`ttvcompanion validate`) before it may be used.

## Step 2: the exact N-body check

Near resonance, very different companions can produce almost the same timing signal
(for example the mass–eccentricity degeneracy, or 2:1 versus 3:1). So the network's
answer is treated as a first guess:

1. Group the posterior draws into period-ratio families.
2. Refit each family with the exact N-body likelihood (χ² against the measured times).
3. Compare: one family clearly best (Δχ² > 25) gives **confirmed**; several close give
   **ambiguous**; none fitting gives **poor fit**.

## Step 3: is there another planet?

After the best two-planet fit, the error bars are inflated until a typical transit fits,
and the residuals are tested for order in time: a periodic pattern, or a block of
transits that drift away. Noise left by optimistic error bars is white; a planet the
model lacks leaves structure. The test says *whether* another planet is likely, not
where it is, so the web app draws it as a dashed orbit of unknown size unless candidate
orbits are known. See [Verdicts and warnings](../reference/verdicts.md).

## More detail

- [Architecture](../architecture.md): code layout, what the network infers, costs.
- [Transit durations (design)](../design/tdv.md): adding duration variations.
- [Research log](../research-log.md): every experiment, with commands to reproduce it.
