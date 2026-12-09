# Exact numerical protocol (Version 5)

## Random streams

- Root seed 20260807 via NumPy SeedSequence for the degeneracy and
  identifiability experiments (independent child streams), the robustness sweep
  (declared seeds) and the DD refinement (each replicate seeded independently).
- The other studies declare their own root seeds: selection 20260811, battery
  20260812, open set 20260814, pooled transfer 20260815, sample size 20260825,
  joint noise-aware likelihood 20261209, CTRW counting function 20261210; the
  viscoelastic studies declare theirs in their scripts.  Within a study, cells
  and families are seeded independently.

## Primary degeneracy experiment

- Seed: root 20260807 (child stream).
- N = 2000 trajectories; T = 4096 unit steps.
- Target alpha = 0.70; fBm H = alpha/2.
- EAMSD exponent: unweighted log-log OLS on integer times 32,...,T.
- TAMSD curves: 32 requested log-spaced lags on [1,T/8], integer-rounded and
  deduplicated; slope excludes lag 1.
- EB lag: T/32.
- Ageing: ta=T/4 and increment duration t=T/8.
- Kurtosis: displacement over [T/2,T].
- MC standard error: recompute each statistic in 10 disjoint trajectory
  batches, take batch SD/sqrt(10).

## Robustness sweep

- alpha in {0.50,0.70,0.85}.
- Seeds {20260807, ..., 20260830} (24 seeds); generator seed offset by
  int(1000 alpha), as recorded in source.
- N=600, T=2048 in each alpha-process-seed cell.
- Processes: CTRW, fBm and SBM.
- Complete output: `results/robustness_sweep.json`.

## Identifiability experiment

- fBm alpha=0.70; 400 independent trajectories per condition.
- T in {64,128,256,512,1024,2048,4096}.
- Localization noise sigma in {0,0.05,0.20}, independent Gaussian samples.
- Estimator: unweighted OLS of log(TAMSD) on log(lag).
- Default lags: unique integer-rounded values from
  `geomspace(1,floor(T/10),min(30,floor(T/10)))`.
- At T=4096: 26 default lags; sensitivity uses all 409 integer lags.
- A CTRW trajectory with no positive TAMSD has undefined log-slope; it remains
  in ensemble statistics but is excluded from slope summaries/histograms.
- Misfit surface: 221 by 221 grid, alpha in [0.48,0.92], log D in [-1.55,0.15];
  per-lag diagonal weights with sigma floor 0.08; plotted Q-Qmin contours are
  diagnostic, not calibrated confidence regions.

## Fixed-window bias experiment (V4)

- Lags: unique integers from geomspace(1, 51, 20), identical for all T >= 512.
- sigma in {0, 0.05, 0.20}; same fBm ensembles as the main study.
- Purpose: separate noise-floor persistence from the dilution caused by the
  default max-lag = T/10 rule.

## Pivot-coordinate misfit surface (V4)

- Coordinates (alpha, log a*), log Delta* = sum(w log Delta)/sum(w).
- 221x221 grid; alpha in [0.48, 0.92]; log a* centered on the weighted mean
  of log TAMSD +- 0.55.
- Reported: profile width of alpha at Delta Q <= 2.30; centered correlation
  (0 by construction); uncentered artifact correlation for documentation.

## Diffusing-diffusivity refinement (V4)

- dt in {1, 1/2, 1/4, 1/8}; N=600, T=2048; independently seeded cells.
- Output: results/dd_refinement.json.

## Discrimination study (V4)

- 240 experiments/family x 4 families; N=100 trajectories, T=1024, alpha=0.7.
- Features: EA slope, TA slope, log EB, ageing ratio, kurtosis (all scale
  invariant). Classifier: regularized QDA, equal priors, stratified 5-fold CV.
- Reserved falsification statistic: ageing (withheld panel variant reported).
- Output: results/select_study.json, sections/numbers_select.tex.
- Runner: python src/mkoif_select.py (after src/reproduce.py).

## Estimator battery (V5)

- Independent root seed: `SeedSequence(20260812)`.
- fBm alpha=0.70; T in {256,1024,4096}; localization sigma in {0,0.2};
  400 independent paths per condition.
- OLS: log-TAMSD regression with the conventional independent-residual
  interval. Oracle GLS: across-replicate log-TAMSD covariance plus
  `1e-4 * diag(covariance)`.
- Exact Gaussian fGn likelihood: H grid [0.05,0.95] with parabolic point
  refinement and profile-likelihood intervals. Clean signal variance is
  profiled. In noisy cells the true localization variance and unit fGn signal
  scale are fixed and declared as an oracle observation model.
- Output: `results/estimator_battery.json`, generated macros and full table.

## Discrimination scaling and OOD study (V5)

- Primary cell unchanged: 240 experiments per family, N=100, T=1024,
  alpha=0.7, sigma_loc=0.
- Screening grid: alpha in {0.5,0.7,0.85}, T in {256,1024,4096}, sigma_loc in
  {0,0.1,0.2}, N in {50,200}; 24 experiments per family in each of 54 cells.
- Metrics: balanced accuracy, log loss and ten-bin expected calibration error.
- OOD stress test: 120 experiments each from tempered CTRW, fBm plus a smooth
  trend, and within-experiment CTRW/fBm mixtures. Report maximum-posterior
  histograms and forced catalogue labels; no OOD class is added to training.
- Output: `results/select_grid.json` and the `out_of_catalogue` block in
  `results/select_study.json`.

## Diffusing-diffusivity refinement, revised (V6.1)

The earlier table drew an independent seed per time step, which mixed
discretisation error with Monte Carlo error; its non-monotone entries were
therefore not evidence of convergence in either direction.  The study now uses
common random numbers: the Ornstein-Uhlenbeck path is simulated once on the
finest grid and subsampled for the coarser ones (exact, since an OU process
sampled on any grid is again an exact AR(1)), and the displacement Gaussian of
each unit step is shared.  Eight replicates give a mean and standard error per
step, and the finest pair is compared as a paired difference.

The generator itself gained a `substeps` parameter with integrated volatility;
`substeps=1` reproduces the Version 5 generator bitwise, so the archived results
remain reproducible.

**Result.** The central experiment was already converged.  Paired at the central
configuration (N=2000, T=4096), the difference between `substeps=1` and
`substeps=8` is 0.24 % on kurtosis, 0.24 % on ergodicity breaking and 0.52 % on
ageing -- 30 to 100 times smaller than the Monte Carlo standard error the study
already reports.  The apparent 4.31 -> 3.59 movement in the earlier table was a
seeding artefact.  The central experiment is therefore *not* rerun at finer
steps: the evidence that would have justified it says the opposite.

## Open-set study (`results/select_openset.json`)

Abstention rule, open-set metrics and a reserved falsifier scored on every case.

- Blocks: train / calibration / test / out-of-catalogue, all disjoint.
- Abstention score: the maximum unnormalised class log-density, thresholded at
  the 1 % quantile of the calibration block.  The normalised posterior cannot
  express distance from every class and is not used for this.
- Reserved falsifier: per-class interval containing 99 % of the training values
  of the withheld ageing ratio, fixed before test data are seen, and computed on
  the *first half* of each trajectory while the classifier's features come from
  the second.  Evaluated on correct predictions (calibration), errors (power)
  and foreign generators (open-set power).
- Two conditions: the primary one, and the hardest cell of a declared 2x2 grid
  over record length and localisation noise, so that the power on errors is
  measured on a sample large enough to mean something.

## Joint noise-aware likelihood (first revision)

- Root seed `SeedSequence(20261209)`, spawned into six children in the
  battery's order (record length outer, noise inner), so that each condition is
  generated exactly as in the battery but from an independent stream.
- Design of the battery: fBm alpha=0.70; T in {256,1024,4096}; localization
  sigma in {0,0.2}; 400 paths per condition.
- Increment covariance `s^2 Gamma_H + sigma^2 M`, with `M` of first row
  (2,-1,0,...). The amplitude `s^2` is profiled analytically; the ratio
  `r = sigma^2 / s^2` is evaluated on {0} and 41 log-spaced values in [1e-4,1],
  and an interior minimum is refined by the parabola through three points in
  log r (a minimum at r=0, at 1e-4 or at 1 is kept). H uses the battery's grid,
  point refinement and likelihood-ratio cutoff 3.841.
- Noise estimate: read at the grid H of the profile minimum, with `s^2`
  interpolated in log r by the same parabola; zero when the minimum is at r=0.
- Oracle on the same paths: unit amplitude and true sigma fixed (in the clean
  cells it therefore also fixes the amplitude, which the battery profiles).
- Output: `results/joint_noise_mle.json` (summaries and per-trajectory
  estimates), `numbers_joint_noise.tex` and `table_jointnoise.tex`.
- Runner: `python scripts/joint_noise_mle.py`.

## Finite-time counting function of the CTRW (first revision)

- Root seed `SeedSequence(20261210)`, 60 children: 20 batches of 2000 renewal
  paths for each alpha in {0.50,0.70,0.85}.
- Waiting times `1 + rng.pareto(alpha)`, the unit-scale Pareto law of
  `ctrw_paths`; n(t) counted on the integer times t <= 2048.
- Slope: unweighted log-log OLS on integer times 32,...,2048, the rule of the
  robustness sweep; also on 25 log-spaced times, to show the effect of the
  fitting points. Jackknife standard error over the 20 batches.
- Series: the non-vanishing terms, k(1-alpha) <= 1, of the expansion of the
  counting function, and its first two terms plus the constant, fitted on the
  same times.
- Output: `results/ctrw_finite_time.json` and `numbers_ctrw_finite_time.tex`.
- Runner: `python scripts/ctrw_finite_time.py`.
