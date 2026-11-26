"""Q1 -- how much bandwidth is needed to reject a discrete relaxation spectrum?

The confounder of the viscoelastic case is not heterogeneity but a *finite
discrete spectrum*: a handful of Maxwell modes can imitate a power law over a
narrow window.  The question with an operational answer is therefore not "are
they distinguishable in principle" but "over how many decades does the data
separate them at a stated error rate".

Protocol (per cell: truth model, bandwidth ``B``, mode count ``k``, tau mode)

1. Sample the truth on ``B`` decades at ``points_per_decade``, centred on
   ``omega_ref``, with multiplicative noise of relative size ``rel_sigma``.
2. **Calibrate.**  Fit the k-mode model to the *noise-free* truth; that best
   in-band k-mode approximation is the null.  Simulate replicates around it,
   refit, and take the ``1 - level`` quantile of the weighted chi-square as the
   rejection threshold.  Calibrating against the fitted null rather than a
   nominal chi-square distribution is what makes the reported thresholds
   trustworthy under a non-negativity constraint, where the effective number of
   parameters is neither ``k`` nor known in advance.

   The size of the calibration sample matters more than it looks.  Estimating a
   1 % tail from ``n`` draws is biased low --- the 99th order statistic of 100
   covers 99/101, not 0.99 --- so a small calibration sample sets the threshold
   too low and over-rejects.  Measured effective level against a nominal 1 %:
   1.9 % with 100 replicates, 1.5 % with 200, 1.2 % with 400.  The springpot
   retention reported in every cell is the check that this is under control.
3. **Power.**  Simulate replicates around the truth, fit the k-mode model, and
   count how often the statistic exceeds the threshold.
4. **Control.**  Fit the springpot to the same replicates with a threshold
   calibrated the same way.  When the truth is a springpot this must retain it
   at ``1 - level``; when the truth is 2S2P1D the same number becomes a genuine
   test of the fractional reading itself.

Both tau modes are run.  Fixed, log-spaced relaxation times give a convex NNLS
problem and a *lower bound* on the required bandwidth; free positions (variable
projection over the k positions, amplitudes still NNLS) let the discrete
spectrum imitate the power law far better and give the thresholds that should be
quoted.  The free-position optimiser is a local search, so its residual can only
be too high -- that bias is toward over-rejection, and it is stated rather than
hidden.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .data import MasterCurve, log_spaced_omega, master_curve_from_model
from .fitting import chi_square, fit_springpot
from .models import LinearViscoelasticModel, Springpot
from .spectra import fit_k_modes, fit_spectrum

DEFAULT_BANDS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
DEFAULT_MODES = (2, 3, 4, 5)
DEFAULT_ALPHAS = (0.3, 0.6, 0.8)
OMEGA_REF = 10.0
POINTS_PER_DECADE = 10
REL_SIGMA = 0.02
LEVEL = 0.01
# Local-search starts of the free-position k-mode fit in the production Q1 grid;
# multistart_verification checks exactly this setting.
PRODUCTION_N_STARTS = 2


@dataclass(frozen=True)
class CellResult:
    truth: str
    bandwidth_decades: float
    k: int
    free_tau: bool
    threshold: float
    rejection_fraction: float
    springpot_retained_fraction: float
    median_chi_square: float
    n_replicates: int
    n_calibration: int
    seconds: float

    def summary(self) -> dict:
        return {
            "truth": self.truth,
            "bandwidth_decades": self.bandwidth_decades,
            "k": self.k,
            "free_tau": self.free_tau,
            "threshold": round(self.threshold, 4),
            "rejection_fraction": self.rejection_fraction,
            "springpot_retained_fraction": self.springpot_retained_fraction,
            "median_chi_square": round(self.median_chi_square, 4),
            "n_replicates": self.n_replicates,
            "n_calibration": self.n_calibration,
            "seconds": round(self.seconds, 2),
        }


def _noisy(curve: MasterCurve, rng: np.random.Generator) -> MasterCurve:
    return curve.with_noise(rng)


def _k_mode_chi_square(curve: MasterCurve, k: int, free_tau: bool, rng, n_starts: int) -> float:
    fit = fit_k_modes(curve, k, free_tau=free_tau, rng=rng, n_starts=n_starts)
    return fit.chi_square


def run_cell(
    truth: LinearViscoelasticModel,
    truth_name: str,
    bandwidth: float,
    k: int,
    free_tau: bool,
    rng: np.random.Generator,
    n_replicates: int,
    n_calibration: int,
    level: float = LEVEL,
    points_per_decade: int = POINTS_PER_DECADE,
    rel_sigma: float = REL_SIGMA,
    omega_ref: float = OMEGA_REF,
    n_starts: int = PRODUCTION_N_STARTS,
) -> CellResult:
    """One (truth, bandwidth, k, tau-mode) cell of the study."""
    started = time.perf_counter()
    omega = log_spaced_omega(bandwidth, points_per_decade, omega_ref)
    exact = master_curve_from_model(truth, omega, rel_sigma=rel_sigma, label=truth_name)

    # 1. Nulls: the best in-band k-mode and springpot approximations of the truth.
    null_k = fit_k_modes(exact, k, free_tau=free_tau, rng=rng, n_starts=n_starts).prony
    null_springpot = fit_springpot(exact).model
    null_k_curve = master_curve_from_model(null_k, omega, rel_sigma=rel_sigma)
    null_springpot_curve = master_curve_from_model(null_springpot, omega, rel_sigma=rel_sigma)

    # 2. Calibration under each null.
    calibration_k = np.array(
        [
            _k_mode_chi_square(_noisy(null_k_curve, rng), k, free_tau, rng, n_starts)
            for _ in range(n_calibration)
        ]
    )
    calibration_springpot = np.array(
        [
            chi_square(noisy := _noisy(null_springpot_curve, rng), fit_springpot(noisy).model)
            for _ in range(n_calibration)
        ]
    )
    threshold_k = float(np.quantile(calibration_k, 1.0 - level))
    threshold_springpot = float(np.quantile(calibration_springpot, 1.0 - level))

    # 3./4. Power and control on replicates of the truth.
    statistics = np.empty(n_replicates)
    springpot_statistics = np.empty(n_replicates)
    for index in range(n_replicates):
        replicate = _noisy(exact, rng)
        statistics[index] = _k_mode_chi_square(replicate, k, free_tau, rng, n_starts)
        springpot_statistics[index] = chi_square(replicate, fit_springpot(replicate).model)

    return CellResult(
        truth=truth_name,
        bandwidth_decades=float(bandwidth),
        k=int(k),
        free_tau=bool(free_tau),
        threshold=threshold_k,
        rejection_fraction=float(np.mean(statistics > threshold_k)),
        springpot_retained_fraction=float(np.mean(springpot_statistics <= threshold_springpot)),
        median_chi_square=float(np.median(statistics)),
        n_replicates=n_replicates,
        n_calibration=n_calibration,
        seconds=time.perf_counter() - started,
    )


def minimum_bandwidth(bands: tuple[float, ...], fractions: list[float], target: float = 0.9):
    """Smallest tested bandwidth whose rejection fraction reaches ``target``."""
    for band, fraction in zip(bands, fractions):
        if fraction >= target:
            return float(band)
    return None


def crossing_bandwidth(bands: tuple[float, ...], fractions: list[float], target: float = 0.9):
    """Interpolated bandwidth at which the rejection fraction crosses ``target``.

    :func:`minimum_bandwidth` can only ever return a grid point, so its
    resolution is the grid spacing no matter how many replicates are run.  This
    linear interpolation between the two bracketing bands is finer, at the cost
    of assuming the rejection curve is locally straight; both are reported so a
    reader can see which one a claim rests on.
    """
    previous_band, previous_fraction = None, None
    for band, fraction in zip(bands, fractions):
        if fraction >= target:
            if previous_band is None or fraction == previous_fraction:
                return float(band)
            weight = (target - previous_fraction) / (fraction - previous_fraction)
            return float(previous_band + weight * (band - previous_band))
        previous_band, previous_fraction = band, fraction
    return None


def multistart_verification(
    seed: int = 20260813,
    modes: tuple[int, ...] = (3, 4, 5),
    bands: tuple[float, ...] = (1.5, 2.5, 4.0),
    n_starts_few: int = PRODUCTION_N_STARTS,
    n_starts_many: int = 24,
    dense_modes: int = 200,
    tolerance: float = 0.05,
    progress: bool = True,
) -> dict:
    """Is the free-position search finding the best k-mode spectrum, or only a local one?

    It matters in one direction only.  If the optimiser settles short of the
    best k-mode fit, the candidate is rejected before its time and the bandwidth
    thresholds of :func:`run_study` are anti-conservative -- the claim that four
    decades suffice would be resting on a search failure.  The check fits a set
    of representative noise-free cells with the production number of starts and
    with twelve times as many, and compares the objective; a dense
    fixed grid is fitted alongside as a floor on the achievable residual, to
    confirm the data are representable at all and that what a k-mode fit cannot
    do is a consequence of having k modes.
    """
    from .synthetic import REFERENCE_BINDER, REFERENCE_SPRINGPOT

    truths = [
        ("springpot_alpha_0.60", REFERENCE_SPRINGPOT),
        (
            "springpot_alpha_0.30",
            Springpot(V=REFERENCE_SPRINGPOT.magnitude_at(OMEGA_REF) / OMEGA_REF**0.30, alpha=0.30),
        ),
        ("2s2p1d_binder", REFERENCE_BINDER),
    ]
    started = time.perf_counter()
    rows = []
    for truth_name, truth in truths:
        for k in modes:
            for band in bands:
                omega = log_spaced_omega(band, POINTS_PER_DECADE, OMEGA_REF)
                exact = master_curve_from_model(truth, omega, rel_sigma=REL_SIGMA)
                few = fit_k_modes(
                    exact, k, free_tau=True, rng=np.random.default_rng(seed), n_starts=n_starts_few
                )
                many = fit_k_modes(
                    exact,
                    k,
                    free_tau=True,
                    rng=np.random.default_rng(seed + 1),
                    n_starts=n_starts_many,
                )
                dense = fit_spectrum(
                    exact,
                    np.logspace(
                        -np.log10(omega[-1]) - 2.0, -np.log10(omega[0]) + 2.0, dense_modes
                    ),
                    constrained=True,
                )
                gain = (few.chi_square - many.chi_square) / max(few.chi_square, 1e-30)
                rows.append(
                    {
                        "truth": truth_name,
                        "k": int(k),
                        "bandwidth_decades": float(band),
                        "chi_square_few_starts": float(few.chi_square),
                        "chi_square_many_starts": float(many.chi_square),
                        "relative_gain": float(gain),
                        "improved": bool(gain > tolerance),
                        "chi_square_dense_grid": float(dense.chi_square),
                    }
                )
                if progress:
                    print(
                        f"  {truth_name:22s} k={k} B={band:4.1f}: "
                        f"{few.chi_square:10.3f} -> {many.chi_square:10.3f} "
                        f"({100 * gain:+.2f} %)",
                        flush=True,
                    )
    gains = np.array([row["relative_gain"] for row in rows])
    return {
        "protocol": {
            "seed": seed,
            "truths": [name for name, _ in truths],
            "curves": "noise-free",
            "k_modes": list(modes),
            "bands_decades": list(bands),
            "n_starts_few": n_starts_few,
            "n_starts_many": n_starts_many,
            "dense_grid_modes": dense_modes,
            "improvement_tolerance": tolerance,
            "note": (
                "a positive gain means the production setting missed the better optimum, "
                "which would make the Q1 thresholds anti-conservative"
            ),
        },
        "rows": rows,
        "n_cells": len(rows),
        "n_improved": int(sum(row["improved"] for row in rows)),
        "worst_relative_gain": float(gains.max()),
        "median_relative_gain": float(np.median(gains)),
        "dense_grid_max_chi_square": float(max(row["chi_square_dense_grid"] for row in rows)),
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }


def mode_spacing_study(
    seed: int = 20260813,
    noise_levels: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10),
    modes: tuple[int, ...] = (3, 4, 5),
    band_grid: tuple[float, ...] = tuple(float(value) for value in np.arange(0.5, 8.01, 0.25)),
    points_per_decade: int = POINTS_PER_DECADE,
    omega_ref: float = OMEGA_REF,
    edge_fraction: float = 0.1,
    progress: bool = True,
) -> dict:
    """Why the Q1 thresholds do not depend on the material.

    Q1 finds that the bandwidth needed to reject a k-mode spectrum is the same
    for a springpot at any exponent and for a 2S2P1D binder, whose local slope
    varies by a factor of three across the window.  That invariance needs an
    explanation, and this study supplies one by measuring *where the fit is
    placing its modes when it fails*.

    For each truth, mode count and noise level it widens the band until the
    noiseless misfit of the best free-position k-mode fit exceeds the noise, and
    records the spacing of the fitted corner frequencies there, together with how
    much of the misfit sits in the outer ``edge_fraction`` of the band at each
    end.  The reading to check is whether the spacing at failure is the invariant
    -- a property of the noise level alone -- with the bandwidth threshold then
    following as ``spacing x (k - 1)`` minus the overhang the fit is allowed.
    """
    from .synthetic import REFERENCE_BINDER, REFERENCE_SPRINGPOT

    truths: list[tuple[str, LinearViscoelasticModel]] = [
        (
            f"springpot_alpha_{alpha:.2f}",
            Springpot(V=REFERENCE_SPRINGPOT.magnitude_at(omega_ref) / omega_ref**alpha, alpha=alpha),
        )
        for alpha in DEFAULT_ALPHAS
    ]
    truths.append(("2s2p1d_binder", REFERENCE_BINDER))

    root = np.random.SeedSequence(seed + 8)
    children = root.spawn(len(truths) * len(modes) * len(noise_levels))
    index = 0
    rows: list[dict] = []
    for truth_name, truth in truths:
        for rel_sigma in noise_levels:
            for k in modes:
                rng = np.random.default_rng(children[index])
                index += 1
                record = None
                for band in band_grid:
                    omega = log_spaced_omega(band, points_per_decade, omega_ref)
                    exact = master_curve_from_model(truth, omega, rel_sigma=rel_sigma)
                    fit = fit_k_modes(exact, k, free_tau=True, rng=rng, n_starts=3)
                    # chi-square is in units of sigma, so this is the systematic
                    # misfit as a fraction of |G*|.
                    misfit = float(np.sqrt(fit.chi_square / (2 * exact.size)) * rel_sigma)
                    if misfit <= rel_sigma:
                        continue
                    corners = np.sort(np.log10(1.0 / fit.prony.tau))
                    per_frequency = fit.residuals[: exact.size] ** 2 + fit.residuals[exact.size :] ** 2
                    position = np.linspace(0.0, 1.0, exact.size)
                    at_edge = (position < edge_fraction) | (position > 1.0 - edge_fraction)
                    record = {
                        "truth": truth_name,
                        "rel_sigma": float(rel_sigma),
                        "k": int(k),
                        "band_decades": float(band),
                        "mode_spacing_decades": float(np.mean(np.diff(corners))),
                        "mode_span_decades": float(corners[-1] - corners[0]),
                        "overhang_decades": float((corners[-1] - corners[0]) - band),
                        "misfit_fraction": misfit,
                        "edge_share_of_misfit": float(
                            per_frequency[at_edge].sum() / per_frequency.sum()
                        ),
                        "uniform_edge_share": float(2.0 * edge_fraction),
                    }
                    break
                if record is None:
                    continue
                rows.append(record)
                if progress:
                    print(
                        f"  {truth_name:22s} sigma={rel_sigma:5.1%} k={k}: rejected at "
                        f"B={record['band_decades']:4.2f}, mode spacing "
                        f"{record['mode_spacing_decades']:.2f} decades, "
                        f"{record['edge_share_of_misfit']:.0%} of the misfit at the edges",
                        flush=True,
                    )

    by_noise = {}
    for rel_sigma in noise_levels:
        spacings = [row["mode_spacing_decades"] for row in rows if row["rel_sigma"] == rel_sigma]
        if not spacings:
            continue
        by_noise[f"{rel_sigma:.2f}"] = {
            "mean_spacing_decades": float(np.mean(spacings)),
            "min_spacing_decades": float(np.min(spacings)),
            "max_spacing_decades": float(np.max(spacings)),
            "n_cells": len(spacings),
        }
    spacings = np.array([row["mode_spacing_decades"] for row in rows])
    sigmas = np.array([row["rel_sigma"] for row in rows])
    exponent = float(np.polyfit(np.log(sigmas), np.log(spacings), 1)[0]) if rows else float("nan")
    edges = np.array([row["edge_share_of_misfit"] for row in rows])
    return {
        "protocol": {
            "seed": seed,
            "noise_levels": list(noise_levels),
            "k_modes": list(modes),
            "band_grid_step": float(band_grid[1] - band_grid[0]) if len(band_grid) > 1 else 0.0,
            "points_per_decade": points_per_decade,
            "omega_ref_rad_s": omega_ref,
            "edge_fraction_each_end": edge_fraction,
            "criterion": "systematic misfit of the noiseless fit exceeds the noise level",
        },
        "rows": rows,
        "by_noise": by_noise,
        "spacing_noise_exponent": exponent,
        "spacing_spread_at_fixed_noise": float(
            np.mean([entry["max_spacing_decades"] - entry["min_spacing_decades"] for entry in by_noise.values()])
        )
        if by_noise
        else float("nan"),
        "edge_share_mean": float(np.mean(edges)) if rows else float("nan"),
        "edge_share_uniform": float(2.0 * edge_fraction),
    }


def noise_power_study(
    seed: int = 20260813,
    bands: tuple[float, ...] = (1.0, 2.0, 3.0),
    noise_levels: tuple[float, ...] = (0.02, 0.03, 0.05, 0.07, 0.10, 0.15),
    n_replicates: int = 400,
    level: float = LEVEL,
    points_per_decade: int = POINTS_PER_DECADE,
    omega_ref: float = OMEGA_REF,
    target: float = 0.1,
    progress: bool = True,
) -> dict:
    """At what measurement quality does the single-springpot reading stop being testable?

    The Q1 grid asks how much *bandwidth* separates two models at a fixed data
    quality.  This asks the complementary question the laboratory actually faces:
    at a given bandwidth, how small must the measurement error be for the test to
    have power at all.  A 2S2P1D binder is the truth and a single springpot the
    model under test; the answer is a specification a DSR protocol can be held
    to, and it is the number that decides whether digitised literature curves
    (3-5 % error) are good enough.

    Returns, per bandwidth, the largest relative error at which the springpot is
    still rejected in at least ``1 - target`` of replicates.
    """
    from .synthetic import REFERENCE_BINDER

    root = np.random.SeedSequence(seed + 2)
    children = root.spawn(len(bands) * len(noise_levels))
    index = 0
    rows: list[dict] = []
    for band in bands:
        omega = log_spaced_omega(band, points_per_decade, omega_ref)
        for rel_sigma in noise_levels:
            rng = np.random.default_rng(children[index])
            index += 1
            exact = master_curve_from_model(REFERENCE_BINDER, omega, rel_sigma=rel_sigma)
            null = fit_springpot(exact).model
            null_curve = master_curve_from_model(null, omega, rel_sigma=rel_sigma)
            calibration = np.array(
                [
                    chi_square(noisy := _noisy(null_curve, rng), fit_springpot(noisy).model)
                    for _ in range(n_replicates)
                ]
            )
            threshold = float(np.quantile(calibration, 1.0 - level))
            statistics = np.array(
                [
                    chi_square(noisy := _noisy(exact, rng), fit_springpot(noisy).model)
                    for _ in range(n_replicates)
                ]
            )
            # Systematic misfit of the best springpot, as a fraction of |G*|.
            misfit = float(np.sqrt(chi_square(exact, null) / (2 * exact.size)) * rel_sigma)
            rows.append(
                {
                    "bandwidth_decades": float(band),
                    "rel_sigma": float(rel_sigma),
                    "springpot_retained_fraction": float(np.mean(statistics <= threshold)),
                    "systematic_misfit_fraction": misfit,
                    "n_points": int(exact.size),
                }
            )
            if progress:
                print(
                    f"  B={band:4.1f} sigma={rel_sigma:5.1%}: springpot retained "
                    f"{rows[-1]['springpot_retained_fraction']:5.3f} "
                    f"(systematic misfit {100 * misfit:5.2f} % of |G*|)",
                    flush=True,
                )

    requirement: dict[str, float | None] = {}
    for band in bands:
        usable = [
            row["rel_sigma"]
            for row in rows
            if row["bandwidth_decades"] == band and row["springpot_retained_fraction"] <= target
        ]
        requirement[f"{band:.1f}"] = max(usable) if usable else None
    return {
        "protocol": {
            "seed": seed,
            "truth": "2s2p1d_binder",
            "model_under_test": "springpot",
            "bands_decades": list(bands),
            "noise_levels": list(noise_levels),
            "n_replicates": n_replicates,
            "level": level,
            "power_target": 1.0 - target,
            "points_per_decade": points_per_decade,
        },
        "rows": rows,
        "largest_usable_rel_sigma_by_band": requirement,
    }


def run_study(
    seed: int = 20260813,
    bands: tuple[float, ...] = DEFAULT_BANDS,
    modes: tuple[int, ...] = DEFAULT_MODES,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    n_replicates_fixed: int = 400,
    n_replicates_free: int = 400,
    tau_modes: tuple[bool, ...] = (False, True),
    include_2s2p1d: bool = True,
    level: float = LEVEL,
    n_starts: int = PRODUCTION_N_STARTS,
    progress: bool = True,
) -> dict:
    """The full Q1 grid.  Returns the JSON-ready result dictionary."""
    from .synthetic import REFERENCE_BINDER, REFERENCE_SPRINGPOT

    truths: list[tuple[str, LinearViscoelasticModel]] = []
    for alpha in alphas:
        truths.append(
            (
                f"springpot_alpha_{alpha:.2f}",
                Springpot(V=REFERENCE_SPRINGPOT.magnitude_at(OMEGA_REF) / OMEGA_REF**alpha, alpha=alpha),
            )
        )
    if include_2s2p1d:
        truths.append(("2s2p1d_binder", REFERENCE_BINDER))

    root = np.random.SeedSequence(seed)
    children = root.spawn(len(truths) * len(bands) * len(modes) * len(tau_modes))
    cells: list[dict] = []
    index = 0
    started = time.perf_counter()
    for truth_name, truth in truths:
        for free_tau in tau_modes:
            replicates = n_replicates_free if free_tau else n_replicates_fixed
            for k in modes:
                for band in bands:
                    rng = np.random.default_rng(children[index])
                    index += 1
                    cell = run_cell(
                        truth,
                        truth_name,
                        band,
                        k,
                        free_tau,
                        rng,
                        n_replicates=replicates,
                        n_calibration=replicates,
                        level=level,
                        n_starts=n_starts,
                    )
                    cells.append(cell.summary())
                    if progress:
                        print(
                            f"  {truth_name:22s} tau={'free ' if free_tau else 'fixed'} "
                            f"k={k} B={band:4.1f}: reject {cell.rejection_fraction:5.3f} "
                            f"springpot kept {cell.springpot_retained_fraction:5.3f} "
                            f"({cell.seconds:5.1f} s)",
                            flush=True,
                        )

    # Roll-up: minimum bandwidth to reject each k at 90 %, per truth and tau mode.
    rollup: dict[str, dict] = {}
    for truth_name, _ in truths:
        for free_tau in tau_modes:
            key = f"{truth_name}|{'free' if free_tau else 'fixed'}"
            entry: dict[str, object] = {}
            for k in modes:
                fractions = [
                    next(
                        cell["rejection_fraction"]
                        for cell in cells
                        if cell["truth"] == truth_name
                        and cell["free_tau"] == free_tau
                        and cell["k"] == k
                        and cell["bandwidth_decades"] == band
                    )
                    for band in bands
                ]
                entry[str(k)] = {
                    "rejection_fraction_by_band": fractions,
                    "min_band_reject_90pct": minimum_bandwidth(bands, fractions),
                    "crossing_band_reject_90pct": crossing_bandwidth(bands, fractions),
                }
            springpot_kept = [
                next(
                    cell["springpot_retained_fraction"]
                    for cell in cells
                    if cell["truth"] == truth_name
                    and cell["free_tau"] == free_tau
                    and cell["k"] == modes[0]
                    and cell["bandwidth_decades"] == band
                )
                for band in bands
            ]
            entry["springpot_retained_by_band"] = springpot_kept
            rollup[key] = entry

    return {
        "protocol": {
            "seed": seed,
            "bands_decades": list(bands),
            "k_modes": list(modes),
            "alphas": list(alphas),
            "tau_modes": ["fixed" if not mode else "free" for mode in tau_modes],
            "omega_ref_rad_s": OMEGA_REF,
            "points_per_decade": POINTS_PER_DECADE,
            "rel_sigma": REL_SIGMA,
            "level": level,
            "n_replicates_fixed_tau": n_replicates_fixed,
            "n_replicates_free_tau": n_replicates_free,
            "n_starts_free_tau": n_starts,
            "calibration": "parametric bootstrap under the best in-band null",
        },
        "cells": cells,
        "rollup": rollup,
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }


__all__ = [
    "run_study",
    "run_cell",
    "noise_power_study",
    "mode_spacing_study",
    "multistart_verification",
    "CellResult",
    "minimum_bandwidth",
    "crossing_bandwidth",
    "DEFAULT_BANDS",
    "DEFAULT_MODES",
    "DEFAULT_ALPHAS",
    "OMEGA_REF",
    "POINTS_PER_DECADE",
    "REL_SIGMA",
    "LEVEL",
]
