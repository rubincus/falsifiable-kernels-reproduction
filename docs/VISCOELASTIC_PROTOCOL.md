# Exact numerical protocol: the viscoelastic case

Companion to `NUMERICAL_PROTOCOL.md`, which covers the trajectory domain.
Everything below is fixed before the studies run and is reproduced verbatim in
the `protocol` block of each result file.

## Random streams

Root seed `20260813` via NumPy `SeedSequence`.  Q1 spawns one child stream per
`(truth, tau mode, k, bandwidth)` cell; Q2 spawns one per `(alpha, bandwidth)`
cell plus two for the sliding-window diagnostics.  The synthetic dataset uses
six independent children of the same root.

## Measurement model

- Frequencies: `points_per_decade = 10`, log-spaced, centred on
  `omega_ref = 10 rad/s`.
- Noise: independent multiplicative log-normal on `G'` and `G''` with relative
  size `rel_sigma = 0.02` and unit mean (2 % is typical DSR repeatability).
- Weights: every fit minimises `sum ((model - observed) / sigma)^2` with
  `sigma = rel_sigma |observed|`, floored at `1e-6` of the median `|G*|`.

## Reference materials

| name | definition |
|---|---|
| springpot | `G* = V (i w)^a`, `|G*| = 1 MPa` at 10 rad/s, `a` as stated |
| 2S2P1D binder | `k = 0.28`, `h = 0.56`, `delta = 2.01`, `beta = 12.6`, `G_e = 0`; scales `G_g = 1 GPa`, `tau = 1 ms` |
| aged binder | same, with `k = 0.25`, `h = 0.51`, `tau = 100 ms` |
| modified binder | 2S2P1D binder in parallel with one Maxwell mode (`g = 3e5 Pa`, `tau = 20 s`) |

The binder's four **dimensionless** parameters are a published 2S2P1D fit to a
penetration-grade 70/100 bitumen: Table 5 of Iwanski et al., *Materials* 14
(2021) 2803, doi:10.3390/ma14112803, open access under CC BY 4.0, fitted to DSR
data at 13/25/40/60 C over 0.1-10 Hz.  They were read by automated extraction
and should be checked against the published PDF before submission.

The two **scales** -- glassy modulus and characteristic time -- are declared
round numbers, not taken from that table.  Nothing depends on them: every
quantity this protocol reports is invariant under changes of both, which
`tests/test_synthetic_reference.py` verifies directly on the computed
observables.  The ageing state and the modified binder are constructed, not
published: in those cases what is under test is a predicted direction or a
predicted failure, so the magnitude is ours to choose.

A simulated response built on someone else's fitted parameters is still a
simulation.  Nothing here is a measurement of any bitumen.

Temperature dependence: WLF with `C1 = 19`, `C2 = 92 C`, reference 25 C.  The
network branch of the modified binder instead follows an Arrhenius law with
180 kJ/mol, which is what makes that material thermorheologically complex.

## Q1 -- degeneracy (`results/viscoelastic_degeneracy.json`)

- Grid: bandwidths `{1, 1.5, 2, 2.5, 3, 4, 5, 6}` decades; `k` in `{2,3,4,5}`;
  truths = springpot at `alpha` in `{0.3, 0.6, 0.8}` plus the 2S2P1D binder;
  both tau modes.
- Fixed tau: `k` relaxation times log-spaced over the band padded by 1.5
  decades on each side; amplitudes by NNLS (the A5-consistent fit).  The padding
  is the value that minimises the systematic misfit of this family over the
  whole grid -- the competing model is given its best configuration.
- Free tau: the same NNLS amplitudes, with the `k` positions optimised by
  variable projection (Nelder--Mead over `log tau`, 2 starts, positions clipped
  to the padded band extended by half its span).  The optimiser is local, so its
  residual can only be too high; the resulting thresholds are therefore
  conservative in the direction of over-rejection.
- Statistic: the weighted chi-square of the fit.
- Calibration: parametric bootstrap under the *fitted null*.  The k-mode model
  is first fitted to the noise-free truth; replicates are then generated around
  that best in-band approximation, refitted, and the `1 - level` quantile of the
  statistic is taken as the threshold.  `level = 0.01`.
- Replicates: 400 per cell by default, with an equal number of calibration
  replicates.  The count that produced a given result file is recorded in its
  own `protocol` block -- read it there rather than here.
  The calibration sample size is not a free choice: estimating a 1 % tail from
  `n` draws is biased low --- the 99th order statistic of 100 covers 99/101, not
  0.99 --- so a small sample sets the threshold too low and over-rejects.
  Measured effective level against a nominal 1 %: 1.9 % at 100 replicates,
  1.5 % at 200, 1.2 % at 400.  The springpot retention reported in every cell is
  the check that this is under control.
- Reported thresholds: `min_band_reject_90pct` is the first *grid* bandwidth at
  which rejection reaches 90 %, so its resolution is the grid spacing whatever
  the replicate count; `crossing_band_reject_90pct` interpolates the crossing
  linearly between the two bracketing bands.  Both are stored, and a claim
  should say which one it rests on.
- Springpot control: the same replicates fitted with a springpot, thresholded
  the same way.  When the truth is a springpot this must retain it at
  `1 - level`; when the truth is 2S2P1D the same number is a test of the
  fractional single-exponent reading itself.

## Why the Q1 thresholds are material-independent (`results/viscoelastic_mode_spacing.json`)

Q1 finds the same bandwidth threshold for a springpot at any exponent and for a
2S2P1D binder.  This measures the mechanism.  For each truth, mode count and
noise level the band is widened until the systematic misfit of the best
free-position k-mode fit exceeds the noise, and the spacing of the fitted corner
frequencies is recorded there, with the share of the misfit falling in the outer
tenth of the band at each end.

- Grid: 4 truths x k in {3,4,5} x sigma in {1,2,5,10} %, bands from 0.5 to 8
  decades in steps of 0.25.
- The invariant is the spacing, not the bandwidth: about one decade at 2 %
  error, growing as `sigma^0.18`.  The bandwidth threshold then follows as
  spacing x (k-1) less the overhang the fit takes beyond the band.

## Operator discrimination (`results/viscoelastic_discrimination.json`)

Which distinctions between the *fractional* operators the field competes does a
measured band support?  Catalogue, ordered by shape parameters: springpot (1),
Havriliak-Negami (2), Huet-Sayegh (3), 2S2P1D (4).  All four are admissible, so
A5 settles nothing and the comparison is genuine.

- Every ordered pair is run: the entry `(truth, candidate)` is the smallest band
  at which the candidate is rejected in 90 % of replicates.  The diagonal is the
  calibration check and must sit near `1 - level`.
- Bands are **anchored at their high-frequency end** and extended downwards.
  Unlike Q1, this is not scale invariant: Huet-Sayegh and 2S2P1D differ only in
  the terminal behaviour, so what matters is how far *down* the window reaches,
  which is also what costs a laboratory time and temperature.
- 200 replicates per cell, thresholds by parametric bootstrap under the
  candidate's best in-band fit, warm-started from that fit.

## Robustness to correlated error (`results/viscoelastic_robustness.json`)

Every threshold in this package assumes errors independent between frequencies.
This measures what that assumption costs.  Thresholds are calibrated the way the
pipeline calibrates them and then applied to data whose multiplicative error is
an Ornstein-Uhlenbeck process in `log10 omega`, with half the variance shared
between the storage and loss channels and the *same total variance*, so any
change is attributable to structure alone.

- Two nulls, both true by construction, so every rejection counted is a false
  one: the springpot on springpot data, and the k-mode spectrum on its own best
  in-band approximation.
- Correlation lengths 0, 0.25, 0.5, 1 and 2 decades; bands 2, 4 and 6 decades;
  400 replicates.
- The result runs in both directions: the springpot test over-rejects (up to
  6x the nominal level, worst at intermediate correlation), the k-mode test
  under-rejects.  Quote both; they qualify different claims.

## Operator identifiability (`results/viscoelastic_operator_identifiability.json`)

Is the six-parameter 2S2P1D operator identifiable from the modulus channel
alone, which is how pavement practice usually fits it?  Two diagnostics that
must agree, on a 6-decade binder curve at 2 % error:

- **Conditioning**, evaluated at the *true* parameters on the *noise-free*
  curve.  This is deliberate: the condition number at a fitted optimum inherits
  wherever the optimiser stopped and varies by orders of magnitude between noise
  replicates, so it describes a draw rather than a design.  Reported: the
  eigenvalues of `J^T J` in the optimisation coordinates, the condition number
  and the softest eigenvector.
- **Sampling spread**, 100 independent replicates fitted in each channel, with
  the median, sd and 5/95 percentiles of every parameter.  This is the statement
  A6 asks for and the one to quote.

Profiles of all six parameters, with the other five refitted, are also stored
for one representative replicate.  Scan half-widths are set per parameter from
the marginal standard error (four sigma, capped), because a fixed width is far
too coarse for the stiff parameters and far too narrow for the soft ones -- and
telling those two cases apart is the entire purpose.

## Measurement quality (`results/viscoelastic_operator_power.json`)

The complement of Q1: Q1 asks how much *bandwidth* separates two models at a
fixed data quality, this asks how small the measurement error must be for the
test to have power at a given bandwidth.  Truth is the 2S2P1D binder, the model
under test a single springpot, the threshold calibrated exactly as in Q1.

- Grid: bandwidths {1, 2, 3} decades, relative error {2, 3, 5, 7, 10, 15} %,
  400 replicates per cell.
- Reported per bandwidth: the largest relative error at which the springpot is
  still rejected in at least 90 % of replicates, and the systematic misfit of
  the best springpot as a fraction of `|G*|`.
- This is the number that decides whether digitised literature curves (3--5 %
  error) are good enough, and it is quoted as a requirement in the manuscript's
  experimental programme.

## Q2 -- identifiability (`results/viscoelastic_identifiability.json`)

- Grid: the same bandwidths, `alpha` in `{0.3, 0.6, 0.8}`, 400 replicates per
  cell.
- Estimator: weighted non-linear least squares on `(G', G'')` in pivot
  coordinates `(alpha, log|G*|(omega_ref))`, `omega_ref` the geometric centre of
  the band.
- Reported per cell: the spread of `alpha` across replicates, the mean
  uncertainty each single fit reports for itself (their ratio is the honesty
  check), the empirical and predicted correlations in both parametrisations,
  the frequency at which the correlation vanishes, and the profile-likelihood
  half-width at `delta chi-square = 1`.
- Sliding window: a 2-decade window stepped across 6 decades in 9 positions;
  the apparent exponent is flat for a springpot and drifts for 2S2P1D.

## Material pipeline (`results/viscoelastic_pipeline.json`)

Run on the synthetic reference dataset by default, on a laboratory master curve
with `--master-curve`.

1. Provenance and model-free passivity screening.
2. A5: NNLS and unconstrained spectrum fits on `tau = 1/omega` log-spaced at 2
   per decade over the band padded 0.5 decades, plus complete-monotonicity
   checks of both fitted `G(t)`.
3. Operators: springpot and 2S2P1D fitted to the full complex modulus.
4. A6: both fits repeated on centred bands of `{6,5,4,3,2,1.5,1}` decades.
5. Falsifiers at `level = 0.01` (0.05 for the directional ageing test):
   - phase prediction from `|G*|` alone, for the springpot and for 2S2P1D;
   - creep interconversion, for the springpot, 2S2P1D and the discrete spectrum;
   - van Gurp--Palmen superposition over all isotherm pairs with at least 0.25
     decades of common `|G*|`;
   - ageing direction, one-sided against `H0: delta alpha >= 0`.
6. Instrument-inertia sweep: `-I w^2` added to `G'` with `I` set so the artefact
   is `{0, 2, 5, 10, 20, 40} %` of `|G*|` at the top frequency; the smallest
   fraction at which negative spectral weight appears is reported.

## Falsifier level and power (`results/viscoelastic_falsifier_calibration.json`)

A declared level is a claim about repetition, so it is measured rather than
assumed. The synthetic binder **is** a `TwoS2P1D`, which makes every rejection of
that operator on data drawn from it a false rejection and the rate observable by
redrawing the sweep.

`scripts/run_falsifier_calibration.py` draws 100 independent sweeps from
`REFERENCE_BINDER` on the stored grid and noise level, runs falsifier 1 on each,
and repeats the whole thing with instrument inertia added -- the contamination no
relaxation operator can represent -- so that level and power are read together. A
band that reaches nominal level by never rejecting is a disabled test, not a
repaired one, and only the pair distinguishes the two.

Both ensembles are run. `ensemble_channel="complex"` is the construction the
first version of the case study used, kept reachable so its false-rejection rate
is reproducible instead of merely asserted; `"magnitude"` is the correction and
the default. The difference is that replicates refitted to `G'` and `G''`
together collapse onto the base fit, because the phase channel determines the
direction along which the magnitude channel is soft.

`springpot_audit` runs the same falsifier on a springpot truth (200 realisations)
and against the binder, which supplies the comparison that makes the result
general: the level of a falsifier is a property of the operator--observation
pair, and it degrades where the operator is weakly identified.

## Sequential Monte Carlo calibration (`results/sequential_mc_*.json`)

The falsifier's declared level is 1 %, and a Monte Carlo test with `B` replicates
has smallest attainable p-value `1/(B+1)`. The first calibration used `B = 25`,
so its smallest possible p-value was `1/26 = 0.038` and it could not reject at
the level it declared: the "0 % false rejections" it reported was arithmetic.
Twenty external realisations could not have caught that either -- `0/20` has a
Wilson interval reaching 16 %, and a true rate of 5 % produces `0/20` more than a
third of the time.

`scripts/run_sequential_mc.py` replaces both halves:

- p-value `p = (1 + #{T* >= T_obs}) / (B + 1)`, the exact Monte Carlo form.
- `B = 999` for the level arms, chosen so `(B+1)*alpha = 10` is an integer, which
  is the condition for the test to be exact rather than conservative (Marriott
  1979; Davison & Hinkley 1997, S4.2.5). `B = 499` for the power and design arms,
  exact on the same criterion at half the cost.
- Sequential stopping (Besag & Clifford, *Biometrika* 78 (1991) 301): draw until
  10 exceedances or the budget. Unremarkable statistics stop in a few dozen
  draws; only extreme ones spend the budget. Measured saving on arm (a): 24 609
  replicates instead of 499 500, a factor of 20.

The statistic is the production falsifier unchanged -- 2S2P1D fitted to `|G*|`
alone, `T = sum(((delta_obs - delta_pred)/sigma_delta)^2)`. Only its reference
distribution changes. The null operator is the *two-channel* fit: simulating the
null needs a complete operator, and under the null both fits are consistent while
the two-channel one has lower variance. Replicates pass through the identical
fitting pipeline as the data, `n_starts = 4` on both sides; a parametric null is
only valid if they do.

| arm | data | M | B | reports |
|---|---|---|---|---|
| (a) | 2S2P1D, iid multiplicative | 500 | 999 | level |
| (b) | 2S2P1D, correlated 0.25 dec | 200 | 999 | level |
| (c) | 2S2P1D + instrument inertia | 200 | 499 | power |
| (d) | 2S2P1D, 5 bandwidths x 3 sampling densities | 100/cell | 499 | level per design |

Arm (c) contaminates the *data* only; its null replicates are clean 2S2P1D
sweeps, because the hypothesis under test is that a 2S2P1D is adequate. Every
realisation's seed, statistic, replicate count, exceedances, p-value and decision
are written to the JSON, so the supplement tables are built from the file.

## Interconversion

`G(t) -> J(t)` solves the second-kind Volterra equation
`G(0) J(t) + int_0^t G'(t-s) J(s) ds = 1` by exact recursive convolution over a
Prony kernel: 40 log-spaced steps per decade, exponentials integrated
analytically within each step, `J` linear inside a step.  Accuracy against the
two available closed forms is 9e-5 (single Maxwell) and 1.3e-3 (springpot
through a dense Prony representation); the defining identity
`int_0^t G(t-s) J(s) ds = t` holds to 6e-5.  Models without a closed-form `G(t)`
are represented by a dense non-negative Prony series whose worst `|G*|` error
inside the measured band is recorded with the result.
