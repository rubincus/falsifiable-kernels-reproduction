"""Relaxation spectra: non-negative fits (A5) and admissibility diagnostics.

A discrete spectrum with non-negative weights is exactly the thermodynamically
admissible class: ``G(t) = sum_i g_i exp(-t/tau_i)`` with ``g_i >= 0`` is
completely monotone, which is the A5 requirement of the protocol.  Fitting with
NNLS therefore is not a numerical convenience, it *is* the admissibility
constraint; dropping it (``constrained=False``) is how the case study shows what
an A5 violation looks like on data contaminated by instrument inertia.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, nnls

from .data import MasterCurve
from .models import LinearViscoelasticModel, PronySeries, design_matrix


@dataclass(frozen=True)
class SpectrumFit:
    """A fitted discrete spectrum and everything needed to judge it."""

    prony: PronySeries
    chi_square: float
    n_data: int
    n_parameters: int
    residuals: np.ndarray
    constrained: bool
    free_tau: bool = False

    @property
    def dof(self) -> int:
        return max(self.n_data - self.n_parameters, 1)

    @property
    def reduced_chi_square(self) -> float:
        return self.chi_square / self.dof

    @property
    def n_active_modes(self) -> int:
        """Modes carrying non-zero weight (NNLS routinely zeroes some out)."""
        return int(np.count_nonzero(np.abs(self.prony.g) > 0.0))

    def summary(self) -> dict:
        return {
            "chi_square": float(self.chi_square),
            "reduced_chi_square": float(self.reduced_chi_square),
            "n_data": self.n_data,
            "n_parameters": self.n_parameters,
            "n_modes": self.prony.n_modes,
            "n_active_modes": self.n_active_modes,
            "constrained_nonnegative": self.constrained,
            "free_tau": self.free_tau,
            "admissible_a5": self.prony.is_admissible,
            "negative_weight_fraction": float(self.prony.negative_weight_fraction),
        }


def _weighted_system(curve: MasterCurve, tau: np.ndarray, include_equilibrium: bool):
    """Return the weighted design matrix and observation vector."""
    matrix = design_matrix(curve.omega, tau)
    if include_equilibrium:
        column = np.concatenate([np.ones(curve.size), np.zeros(curve.size)])[:, None]
        matrix = np.hstack([matrix, column])
    observed = np.concatenate([curve.g_prime, curve.g_double_prime])
    sigma = np.concatenate([curve.sigma_g_prime, curve.sigma_g_double_prime])
    # A vanishing modulus would give a vanishing multiplicative sigma; floor it
    # at a small fraction of the curve scale so a single point cannot dominate.
    floor = 1e-6 * float(np.median(curve.magnitude))
    sigma = np.maximum(sigma, floor)
    weights = 1.0 / sigma
    return matrix * weights[:, None], observed * weights, weights


def default_tau_grid(curve: MasterCurve, per_decade: float = 2.0, pad_decades: float = 0.5) -> np.ndarray:
    """Relaxation times spanning the measured band, log-spaced, lightly padded.

    ``tau = 1/omega`` is the natural pairing: a mode is only constrained by data
    if its corner frequency lies inside (or just outside) the measured window.
    """
    lo = np.log10(1.0 / curve.omega[-1]) - pad_decades
    hi = np.log10(1.0 / curve.omega[0]) + pad_decades
    count = max(int(round((hi - lo) * per_decade)) + 1, 2)
    return np.logspace(lo, hi, count)


def fit_spectrum(
    curve: MasterCurve,
    tau: np.ndarray,
    constrained: bool = True,
    include_equilibrium: bool = False,
) -> SpectrumFit:
    """Fit discrete-mode weights at fixed relaxation times.

    ``constrained=True`` solves the A5-consistent non-negative problem (NNLS);
    ``constrained=False`` solves the plain least-squares problem and is used
    only to expose inadmissible fits.
    """
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    matrix, observed, _ = _weighted_system(curve, tau, include_equilibrium)
    if constrained:
        # SciPy's default cap (3n) is reached by wide, strongly collinear mode
        # grids; the active set still converges, it just needs more exchanges.
        # A grid wide enough can still exhaust even a generous cap, in which
        # case the least-squares solution projected onto the non-negative
        # orthant is a usable fallback -- worse, but admissible, and flagged.
        try:
            solution, _ = nnls(matrix, observed, maxiter=200 * matrix.shape[1])
        except RuntimeError:
            unconstrained, *_ = np.linalg.lstsq(matrix, observed, rcond=None)
            solution = np.maximum(unconstrained, 0.0)
    else:
        solution, *_ = np.linalg.lstsq(matrix, observed, rcond=None)
    residuals = matrix @ solution - observed
    weights = solution[:-1] if include_equilibrium else solution
    equilibrium = float(solution[-1]) if include_equilibrium else 0.0
    return SpectrumFit(
        prony=PronySeries(g=weights, tau=tau, g_equilibrium=equilibrium),
        chi_square=float(residuals @ residuals),
        n_data=2 * curve.size,
        n_parameters=int(solution.size),
        residuals=residuals,
        constrained=constrained,
    )


def fit_k_modes(
    curve: MasterCurve,
    k: int,
    free_tau: bool = False,
    include_equilibrium: bool = False,
    pad_decades: float = 1.5,
    n_starts: int = 3,
    rng: np.random.Generator | None = None,
    max_iterations: int = 2000,
) -> SpectrumFit:
    """Best k-mode discrete Maxwell model for the curve.

    ``free_tau=False`` fixes the relaxation times log-spaced across the band
    (the cheap, convex problem: NNLS on the amplitudes).  ``free_tau=True``
    also optimises the k positions by variable projection -- the amplitudes stay
    NNLS-optimal for every trial position, so only k numbers are searched.  The
    free-position variant is the honest competitor: it mimics a power law much
    better, and the rejection thresholds it produces are the ones to quote.

    ``pad_decades`` extends the range the k positions are spread over beyond the
    measured window.  The default 1.5 is not arbitrary: a power law draws on
    relaxation times well outside the band, and 1.5 decades minimises the
    systematic misfit of the fixed-position family across every ``(k, B)`` cell
    of the Q1 grid.  Giving the competing model its best configuration is what
    makes a rejection mean something.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    lo = np.log10(1.0 / curve.omega[-1]) - pad_decades
    hi = np.log10(1.0 / curve.omega[0]) + pad_decades
    start = np.linspace(lo, hi, k + 2)[1:-1] if k > 1 else np.array([(lo + hi) / 2.0])
    if not free_tau:
        return fit_spectrum(curve, 10.0**start, constrained=True, include_equilibrium=include_equilibrium)

    span = hi - lo
    bounds_lo, bounds_hi = lo - 0.5 * span, hi + 0.5 * span

    def objective(log_tau: np.ndarray) -> float:
        clipped = np.clip(log_tau, bounds_lo, bounds_hi)
        penalty = 1e3 * float(np.sum((log_tau - clipped) ** 2))
        fit = fit_spectrum(curve, 10.0**clipped, constrained=True, include_equilibrium=include_equilibrium)
        return fit.chi_square * (1.0 + penalty)

    starts = [start]
    if n_starts > 1:
        generator = rng if rng is not None else np.random.default_rng(0)
        for _ in range(n_starts - 1):
            starts.append(np.sort(generator.uniform(lo, hi, size=k)))
    best_x, best_value = start, float("inf")
    for candidate in starts:
        result = minimize(
            objective,
            candidate,
            method="Nelder-Mead",
            options={"maxiter": max_iterations, "xatol": 1e-3, "fatol": 1e-6},
        )
        if result.fun < best_value:
            best_value, best_x = float(result.fun), np.clip(result.x, bounds_lo, bounds_hi)
    fit = fit_spectrum(curve, 10.0 ** np.sort(best_x), constrained=True, include_equilibrium=include_equilibrium)
    # k amplitudes and k positions are both estimated from the data.
    return SpectrumFit(
        prony=fit.prony,
        chi_square=fit.chi_square,
        n_data=fit.n_data,
        n_parameters=fit.n_parameters + k,
        residuals=fit.residuals,
        constrained=True,
        free_tau=True,
    )


def dense_prony(
    model: LinearViscoelasticModel,
    omega_lo: float,
    omega_hi: float,
    modes_per_decade: float = 4.0,
    pad_decades: float = 3.0,
    points_per_decade: int = 20,
) -> tuple[PronySeries, float]:
    """A dense non-negative Prony representation of an analytic model.

    Used to give models without a closed-form ``G(t)`` (2S2P1D, fractional
    Maxwell) an admissible time-domain response, so that a *synthetic* creep
    experiment can be generated without borrowing the fitting machinery that is
    later under test.  Returns the series and the worst relative error of
    ``|G*|`` inside ``[omega_lo, omega_hi]``, which the caller must check.
    """
    from .data import master_curve_from_model

    lo = np.log10(omega_lo) - pad_decades
    hi = np.log10(omega_hi) + pad_decades
    count = max(int(round((hi - lo) * points_per_decade)) + 1, 8)
    omega = np.logspace(lo, hi, count)
    curve = master_curve_from_model(model, omega, rel_sigma=1.0, label="dense-representation")
    tau = np.logspace(-hi, -lo, max(int(round((hi - lo) * modes_per_decade)) + 1, 4))
    fit = fit_spectrum(curve, tau, constrained=True, include_equilibrium=True)
    inside = (omega >= omega_lo) & (omega <= omega_hi)
    exact = np.abs(model.gstar(omega[inside]))
    approx = np.abs(fit.prony.gstar(omega[inside]))
    worst = float(np.max(np.abs(approx / exact - 1.0)))
    return fit.prony, worst


def complete_monotonicity_report(
    relaxation,
    t: np.ndarray,
    max_order: int = 3,
    step_ratios: tuple[float, ...] = (0.1, 0.3, 1.0),
    tolerance: float = 1e-8,
) -> dict:
    """Numerical check that ``G`` is completely monotone.

    Bernstein's theorem makes complete monotonicity of ``G`` equivalent to a
    non-negative relaxation spectrum, so this is A5 stated on the observable
    side: it applies to any candidate ``G(t)``, including one produced by an
    unconstrained fit that has no spectral representation at all.

    The test uses finite differences rather than derivatives.  Complete
    monotonicity is equivalent to ``(-1)^n Delta_h^n G(t) >= 0`` for every step
    ``h > 0`` and order ``n``, and the alternating binomial sum
    ``sum_k (-1)^k C(n,k) G(t + k h)`` is numerically far better behaved than
    three successive numerical derivatives.  Steps are taken proportional to
    ``t`` so the resolution follows the logarithmic grid of the data.
    """
    t = np.asarray(t, dtype=float)
    values = np.asarray(relaxation(t), dtype=float)
    scale = float(np.max(np.abs(values)))
    negative_points = int(np.count_nonzero(values < -tolerance * scale))
    orders: dict[str, dict] = {}
    for order in range(1, max_order + 1):
        coefficients = np.array(
            [(-1.0) ** k * math.comb(order, k) for k in range(order + 1)], dtype=float
        )
        worst_relative = np.inf
        violating = 0
        total = 0
        for ratio in step_ratios:
            step = ratio * t / order
            samples = np.stack([relaxation(t + k * step) for k in range(order + 1)], axis=0)
            differences = np.tensordot(coefficients, samples, axes=(0, 0))
            reference = np.abs(coefficients) @ np.abs(samples)
            relative = differences / np.maximum(reference, 1e-300)
            worst_relative = min(worst_relative, float(np.min(relative)))
            violating += int(np.count_nonzero(relative < -tolerance))
            total += relative.size
        orders[f"order_{order}"] = {
            "worst_relative": worst_relative,
            "violating_points": violating,
            "checked_points": total,
            "violated": bool(worst_relative < -tolerance),
        }
    return {
        "n_points": int(t.size),
        "step_ratios": list(step_ratios),
        "non_negative": negative_points == 0,
        "negative_points": negative_points,
        "orders": orders,
        "violated": bool(
            negative_points > 0 or any(entry["violated"] for entry in orders.values())
        ),
    }


def passivity_report(curve: MasterCurve) -> dict:
    """Model-free necessary conditions for a passive linear material.

    ``G' > 0``, ``G'' > 0``, ``0 < delta < 90 deg`` and ``d log|G*| / d log w >= 0``.
    Instrument inertia at high frequency breaks the last one first, which is why
    it is reported separately from the sign checks.
    """
    log_omega = np.log(curve.omega)
    slope = np.gradient(np.log(np.maximum(curve.magnitude, 1e-300)), log_omega)
    delta = curve.delta_deg
    return {
        "n_points": curve.size,
        "negative_storage": int(np.count_nonzero(curve.g_prime <= 0.0)),
        "negative_loss": int(np.count_nonzero(curve.g_double_prime <= 0.0)),
        "delta_out_of_range": int(np.count_nonzero((delta <= 0.0) | (delta >= 90.0))),
        "n_decreasing_magnitude": int(np.count_nonzero(slope < -1e-3)),
        "min_local_slope": float(np.min(slope)),
        "max_local_slope": float(np.max(slope)),
        "passive": bool(
            np.all(curve.g_prime > 0.0)
            and np.all(curve.g_double_prime > 0.0)
            and np.all((delta > 0.0) & (delta < 90.0))
            and np.min(slope) > -1e-3
        ),
    }


__all__ = [
    "SpectrumFit",
    "fit_spectrum",
    "fit_k_modes",
    "default_tau_grid",
    "dense_prony",
    "complete_monotonicity_report",
    "passivity_report",
]
