"""Springpot estimation in A1-safe coordinates, with profile intervals.

Two parametrisations of the same operator:

* conventional ``(alpha, log V)`` -- ``V`` carries the alpha-dependent unit
  Pa s^alpha and is the modulus extrapolated to ``omega = 1 rad/s``, generally
  far outside the measured band;
* pivot ``(alpha, log|G*|(omega_ref))`` with ``omega_ref`` the geometric centre
  of the band -- both coordinates are measurable, and their estimates are
  essentially uncorrelated.

The exact linear map between them (``log V = log|G*|_ref - alpha log omega_ref``)
means the strong negative correlation reported in the conventional coordinates
is a parametrisation artefact, not a physical degeneracy: the same statement the
manuscript makes for ``(alpha, a*)`` in the trajectory domain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .data import MasterCurve
from .models import LinearViscoelasticModel, Springpot


@dataclass(frozen=True)
class SpringpotFit:
    """Weighted least-squares springpot fit and its uncertainty structure."""

    alpha: float
    log_magnitude_ref: float
    omega_ref: float
    chi_square: float
    n_data: int
    covariance_pivot: np.ndarray
    residuals: np.ndarray
    success: bool

    @property
    def model(self) -> Springpot:
        return Springpot.from_pivot(self.alpha, self.log_magnitude_ref, self.omega_ref)

    @property
    def quasi_modulus(self) -> float:
        """``V`` in Pa s^alpha, i.e. the modulus extrapolated to 1 rad/s."""
        return float(self.model.V)

    @property
    def log_quasi_modulus(self) -> float:
        return self.log_magnitude_ref - self.alpha * math.log(self.omega_ref)

    @property
    def dof(self) -> int:
        return max(self.n_data - 2, 1)

    @property
    def reduced_chi_square(self) -> float:
        return self.chi_square / self.dof

    @property
    def sd_alpha(self) -> float:
        return float(np.sqrt(max(self.covariance_pivot[0, 0], 0.0)))

    @property
    def correlation_pivot(self) -> float:
        """corr(alpha_hat, log|G*|_ref_hat): ~0 by construction of the pivot."""
        return _correlation(self.covariance_pivot)

    @property
    def covariance_conventional(self) -> np.ndarray:
        """Covariance in ``(alpha, log V)``, obtained by the exact linear map."""
        jacobian = np.array([[1.0, 0.0], [-math.log(self.omega_ref), 1.0]])
        return jacobian @ self.covariance_pivot @ jacobian.T

    @property
    def correlation_conventional(self) -> float:
        """corr(alpha_hat, log V_hat): the artefact, large whenever omega_ref != 1."""
        return _correlation(self.covariance_conventional)

    @property
    def decorrelating_omega_ref(self) -> float:
        """Frequency whose amplitude estimate is exactly uncorrelated with alpha.

        ``Cov(alpha, log|G*|(w)) = Cov(alpha, log V) + log w Var(alpha)`` vanishes
        at one frequency, which the data themselves select.  It lands inside the
        measured band; the conventional ``V`` sits at 1 rad/s, usually outside
        it, and that displacement is the whole of the reported correlation.
        """
        conventional = self.covariance_conventional
        variance = float(conventional[0, 0])
        if variance <= 0.0:
            return self.omega_ref
        return float(math.exp(-conventional[0, 1] / variance))

    def at_reference(self, omega_new: float) -> "SpringpotFit":
        """The same fit re-expressed at another pivot frequency (exact, no refit)."""
        shift = math.log(omega_new / self.omega_ref)
        jacobian = np.array([[1.0, 0.0], [shift, 1.0]])
        return SpringpotFit(
            alpha=self.alpha,
            log_magnitude_ref=self.log_magnitude_ref + self.alpha * shift,
            omega_ref=float(omega_new),
            chi_square=self.chi_square,
            n_data=self.n_data,
            covariance_pivot=jacobian @ self.covariance_pivot @ jacobian.T,
            residuals=self.residuals,
            success=self.success,
        )

    def summary(self) -> dict:
        return {
            "alpha": float(self.alpha),
            "sd_alpha": float(self.sd_alpha),
            "delta_predicted_deg": float(90.0 * self.alpha),
            "omega_ref_rad_s": float(self.omega_ref),
            "log_magnitude_ref": float(self.log_magnitude_ref),
            "magnitude_ref_pa": float(math.exp(self.log_magnitude_ref)),
            "quasi_modulus_v_pa_s_alpha": float(self.quasi_modulus),
            "chi_square": float(self.chi_square),
            "reduced_chi_square": float(self.reduced_chi_square),
            "correlation_pivot": float(self.correlation_pivot),
            "correlation_conventional": float(self.correlation_conventional),
            "decorrelating_omega_ref_rad_s": float(self.decorrelating_omega_ref),
            "n_data": int(self.n_data),
            "converged": bool(self.success),
        }


def _correlation(covariance: np.ndarray) -> float:
    denominator = math.sqrt(max(covariance[0, 0], 0.0) * max(covariance[1, 1], 0.0))
    if denominator <= 0.0:
        return 0.0
    return float(covariance[0, 1] / denominator)


def _weights(curve: MasterCurve) -> np.ndarray:
    sigma = np.concatenate([curve.sigma_g_prime, curve.sigma_g_double_prime])
    floor = 1e-6 * float(np.median(curve.magnitude))
    return 1.0 / np.maximum(sigma, floor)


def residual_vector(curve: MasterCurve, model: LinearViscoelasticModel) -> np.ndarray:
    """Weighted residuals of ``[G'; G'']`` -- the statistic every test uses."""
    predicted = model.gstar(curve.omega)
    stacked = np.concatenate([np.real(predicted), np.imag(predicted)])
    observed = np.concatenate([curve.g_prime, curve.g_double_prime])
    return (stacked - observed) * _weights(curve)


def chi_square(curve: MasterCurve, model: LinearViscoelasticModel) -> float:
    residuals = residual_vector(curve, model)
    return float(residuals @ residuals)


def initial_alpha(curve: MasterCurve) -> float:
    """Start value: the mean phase angle, which is exactly alpha for a springpot."""
    return float(np.clip(np.mean(curve.delta_deg) / 90.0, 0.02, 0.98))


def fit_springpot(curve: MasterCurve, omega_ref: float | None = None) -> SpringpotFit:
    """Weighted non-linear least squares in pivot coordinates."""
    omega_ref = float(curve.omega_ref if omega_ref is None else omega_ref)
    weights = _weights(curve)
    observed = np.concatenate([curve.g_prime, curve.g_double_prime])

    def residuals(theta: np.ndarray) -> np.ndarray:
        alpha, log_magnitude = float(theta[0]), float(theta[1])
        v = math.exp(log_magnitude - alpha * math.log(omega_ref))
        predicted = v * (1j * curve.omega) ** alpha
        stacked = np.concatenate([np.real(predicted), np.imag(predicted)])
        return (stacked - observed) * weights

    alpha0 = initial_alpha(curve)
    log_magnitude0 = float(np.interp(np.log(omega_ref), np.log(curve.omega), np.log(curve.magnitude)))
    solution = least_squares(
        residuals,
        x0=np.array([alpha0, log_magnitude0]),
        bounds=(np.array([1e-4, -np.inf]), np.array([1.0 - 1e-4, np.inf])),
        xtol=1e-12,
        ftol=1e-12,
    )
    jacobian = solution.jac
    try:
        covariance = np.linalg.inv(jacobian.T @ jacobian)
    except np.linalg.LinAlgError:  # pragma: no cover - singular only for degenerate input
        covariance = np.full((2, 2), np.nan)
    return SpringpotFit(
        alpha=float(solution.x[0]),
        log_magnitude_ref=float(solution.x[1]),
        omega_ref=omega_ref,
        chi_square=float(2.0 * solution.cost),
        n_data=2 * curve.size,
        covariance_pivot=covariance,
        residuals=solution.fun,
        success=bool(solution.success),
    )


@dataclass(frozen=True)
class MagnitudeFit:
    """Power-law fit of ``|G*|`` alone -- no phase information used."""

    alpha: float
    sd_alpha: float
    log_magnitude_ref: float
    omega_ref: float
    residual_rms_log: float

    def summary(self) -> dict:
        return {
            "alpha": float(self.alpha),
            "sd_alpha": float(self.sd_alpha),
            "omega_ref_rad_s": float(self.omega_ref),
            "magnitude_ref_pa": float(math.exp(self.log_magnitude_ref)),
            "residual_rms_log": float(self.residual_rms_log),
        }


def fit_magnitude_power_law(curve: MasterCurve, omega_ref: float | None = None) -> MagnitudeFit:
    """Weighted log-log regression of ``|G*|`` on ``omega``.

    This is the only fitting step allowed before falsifier 1: the phase angle
    must stay untouched so that predicting it costs zero free parameters.
    """
    omega_ref = float(curve.omega_ref if omega_ref is None else omega_ref)
    x = np.log(curve.omega / omega_ref)
    y = np.log(curve.magnitude)
    weight = 1.0 / np.maximum(curve.rel_sigma, 1e-12) ** 2
    design = np.vstack([x, np.ones_like(x)]).T
    weighted = design * weight[:, None]
    normal = design.T @ weighted
    coefficients = np.linalg.solve(normal, weighted.T @ y)
    residuals = y - design @ coefficients
    dof = max(x.size - 2, 1)
    scale = float(residuals @ (weight * residuals) / dof)
    covariance = np.linalg.inv(normal) * scale
    return MagnitudeFit(
        alpha=float(coefficients[0]),
        sd_alpha=float(np.sqrt(max(covariance[0, 0], 0.0))),
        log_magnitude_ref=float(coefficients[1]),
        omega_ref=omega_ref,
        residual_rms_log=float(np.sqrt(np.mean(residuals**2))),
    )


@dataclass(frozen=True)
class TwoS2P1DFit:
    """Weighted fit of the full 2S2P1D operator (the pavement-standard model)."""

    model: "TwoS2P1D"
    chi_square: float
    n_data: int
    n_parameters: int
    success: bool

    @property
    def dof(self) -> int:
        return max(self.n_data - self.n_parameters, 1)

    @property
    def reduced_chi_square(self) -> float:
        return self.chi_square / self.dof

    def summary(self) -> dict:
        return {
            "g_glassy_pa": float(self.model.g_glassy),
            "k": float(self.model.k),
            "h": float(self.model.h),
            "delta": float(self.model.delta),
            "tau_s": float(self.model.tau),
            "beta": float(self.model.beta),
            "newtonian_viscosity_pa_s": float(self.model.newtonian_viscosity),
            "chi_square": float(self.chi_square),
            "reduced_chi_square": float(self.reduced_chi_square),
            "n_data": int(self.n_data),
            "n_parameters": int(self.n_parameters),
            "converged": bool(self.success),
        }


#: Optimisation coordinates of the 2S2P1D fit.  ``h`` is parametrised as
#: ``k + (1-k) s`` with ``s`` in (0,1), so the model constraint 0 < k < h < 1
#: holds inside a plain box and the objective stays continuous everywhere the
#: optimiser looks.
TWO_S2P1D_COORDINATES = ("log_g_glassy", "k", "s", "log_delta", "log_tau", "log_beta")


def _two_s2p1d_problem(curve: MasterCurve, magnitude_only: bool):
    """Residual function, model builder and box for the 2S2P1D fit."""
    from .models import TwoS2P1D

    log_magnitude = np.log(curve.magnitude)
    weight_magnitude = 1.0 / np.maximum(curve.rel_sigma, 1e-12)
    weights = _weights(curve)
    observed = np.concatenate([curve.g_prime, curve.g_double_prime])

    def build(theta: np.ndarray) -> TwoS2P1D:
        log_g, k, s, log_delta, log_tau, log_beta = theta
        return TwoS2P1D(
            g_glassy=math.exp(log_g),
            k=float(k),
            h=float(k + (1.0 - k) * s),
            delta=math.exp(log_delta),
            tau=math.exp(log_tau),
            beta=math.exp(log_beta),
        )

    def residuals(theta: np.ndarray) -> np.ndarray:
        model = build(theta)
        if magnitude_only:
            return (np.log(model.magnitude(curve.omega)) - log_magnitude) * weight_magnitude
        predicted = model.gstar(curve.omega)
        stacked = np.concatenate([np.real(predicted), np.imag(predicted)])
        return (stacked - observed) * weights

    centre = math.log(1.0 / curve.omega_ref)
    lower = np.array([math.log(1e6), 0.01, 0.01, math.log(1e-2), centre - 12.0, math.log(1.0)])
    upper = np.array([math.log(1e12), 0.95, 0.99, math.log(1e3), centre + 12.0, math.log(1e6)])
    return residuals, build, lower, upper, centre


def _two_s2p1d_starts(centre: float, n_starts: int, rng: np.random.Generator) -> list[np.ndarray]:
    # Conventional binder starting point: k = 0.175, h = 0.55 -> s = 0.455.
    starts = [np.array([math.log(1e9), 0.175, 0.455, math.log(2.0), centre, math.log(200.0)])]
    for _ in range(max(n_starts - 1, 0)):
        starts.append(
            np.array(
                [
                    math.log(rng.uniform(3e8, 3e9)),
                    rng.uniform(0.05, 0.40),
                    rng.uniform(0.15, 0.85),
                    math.log(rng.uniform(0.5, 8.0)),
                    centre + rng.uniform(-3.0, 3.0),
                    math.log(rng.uniform(20.0, 2000.0)),
                ]
            )
        )
    return starts


def fit_two_s2p1d(
    curve: MasterCurve,
    magnitude_only: bool = False,
    n_starts: int = 4,
    rng: np.random.Generator | None = None,
    return_solution: bool = False,
) -> TwoS2P1DFit:
    """Fit ``G_g``, ``k``, ``h``, ``delta``, ``tau``, ``beta`` (equilibrium modulus 0).

    The binder form of 2S2P1D, whose two parabolic elements *are* springpots:
    fitting it beside the single springpot is what turns "the material is
    fractional" from a slogan into a comparison between two fractional operators
    of different order over the same band.

    With ``magnitude_only=True`` only ``|G*|`` enters the objective, which is
    what the phase-angle falsifier requires: the phase must stay unfitted.  That
    variant is badly conditioned -- see :func:`two_s2p1d_conditioning`.
    """
    residuals, build, lower, upper, centre = _two_s2p1d_problem(curve, magnitude_only)
    generator = rng if rng is not None else np.random.default_rng(0)
    best, best_cost = None, float("inf")
    for start in _two_s2p1d_starts(centre, n_starts, generator):
        try:
            solution = least_squares(
                residuals, x0=np.clip(start, lower, upper), bounds=(lower, upper), xtol=1e-12, ftol=1e-12
            )
        except ValueError:  # pragma: no cover - defensive against bad starts
            continue
        if solution.cost < best_cost:
            best_cost, best = float(solution.cost), solution
    if best is None:  # pragma: no cover
        raise RuntimeError("no 2S2P1D start converged")
    fit = TwoS2P1DFit(
        model=build(best.x),
        chi_square=float(2.0 * best.cost),
        n_data=curve.size if magnitude_only else 2 * curve.size,
        n_parameters=6,
        success=bool(best.success),
    )
    return (fit, best) if return_solution else fit


def two_s2p1d_theta(model: "TwoS2P1D") -> np.ndarray:
    """The optimisation coordinates of a 2S2P1D model."""
    return np.array(
        [
            math.log(model.g_glassy),
            model.k,
            (model.h - model.k) / (1.0 - model.k),
            math.log(model.delta),
            math.log(model.tau),
            math.log(model.beta),
        ]
    )


def two_s2p1d_conditioning(
    curve: MasterCurve,
    magnitude_only: bool = False,
    rng: np.random.Generator | None = None,
    at_model=None,
) -> dict:
    """Eigenstructure of the 2S2P1D fit: which parameter combination is flat.

    An optimiser landing repeatedly on the same wrong parameters is evidence of a
    degenerate direction but does not exhibit one.  This does: it eigendecomposes
    ``J^T J`` in the coordinates of :data:`TWO_S2P1D_COORDINATES` and reports the
    condition number with the softest eigenvector, whose large components name
    the parameters that trade against each other.

    Pass ``at_model`` to evaluate the Jacobian at known parameters on a
    noise-free curve.  That is the version to quote: it is a property of the
    experimental design and the operator, with no dependence on which noise
    realisation the optimiser happened to see.  Evaluated instead at a fitted
    optimum (``at_model=None``) the number varies wildly between replicates,
    because a fit that has slid down the valley reports the curvature where it
    stopped.
    """
    if at_model is None:
        fit, solution = fit_two_s2p1d(
            curve, magnitude_only=magnitude_only, rng=rng, return_solution=True
        )
        jacobian = solution.jac
        summary = fit.summary()
    else:
        residuals, _, _, _, _ = _two_s2p1d_problem(curve, magnitude_only)
        theta = two_s2p1d_theta(at_model)
        base = residuals(theta)
        jacobian = np.empty((base.size, theta.size))
        for index in range(theta.size):
            step = 1e-5 * max(abs(theta[index]), 1.0)
            forward, backward = theta.copy(), theta.copy()
            forward[index] += step
            backward[index] -= step
            jacobian[:, index] = (residuals(forward) - residuals(backward)) / (2.0 * step)
        summary = {
            "g_glassy_pa": float(at_model.g_glassy),
            "k": float(at_model.k),
            "h": float(at_model.h),
            "delta": float(at_model.delta),
            "tau_s": float(at_model.tau),
            "beta": float(at_model.beta),
            "evaluated_at": "true parameters",
        }
    hessian = jacobian.T @ jacobian
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    softest = eigenvectors[:, -1]
    # Fix the sign so the largest component is positive, for readability.
    softest = softest * np.sign(softest[int(np.argmax(np.abs(softest)))])
    positive = eigenvalues[eigenvalues > 0]
    return {
        "channel": "magnitude_only" if magnitude_only else "complex_modulus",
        "fit": summary,
        "eigenvalues": [float(value) for value in eigenvalues],
        "condition_number": float(eigenvalues[0] / positive[-1]) if positive.size else float("inf"),
        "softest_direction": {
            name: float(value) for name, value in zip(TWO_S2P1D_COORDINATES, softest)
        },
        "softest_direction_dominant": [
            TWO_S2P1D_COORDINATES[index]
            for index in np.argsort(np.abs(softest))[::-1]
            if abs(softest[int(index)]) > 0.3
        ],
        "stiffest_eigenvalue": float(eigenvalues[0]),
        "softest_eigenvalue": float(eigenvalues[-1]),
    }


def profile_two_s2p1d(
    curve: MasterCurve,
    magnitude_only: bool = False,
    n_nodes: int = 21,
    span: float = 1.5,
    delta_chi_square: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict:
    """Profile chi-square of every 2S2P1D parameter, the other five refitted.

    A flat profile is what non-identifiability looks like from the outside: the
    parameter can be moved a long way and the remaining five absorb it without
    the fit getting worse.  ``span`` is the half-width of the scan, in the
    optimisation coordinates (natural logs for the positive parameters).
    """
    residuals, _, lower, upper, _ = _two_s2p1d_problem(curve, magnitude_only)
    generator = rng if rng is not None else np.random.default_rng(0)
    best = fit_two_s2p1d(curve, magnitude_only=magnitude_only, rng=generator, return_solution=True)[1]
    theta_hat, chi_min = best.x, float(2.0 * best.cost)
    # Marginal standard errors set the scan width per parameter: a fixed width
    # would be far too coarse for the stiff parameters and far too narrow for
    # the soft ones, and the whole point is to tell those two cases apart.
    try:
        marginal = np.sqrt(np.abs(np.diag(np.linalg.inv(best.jac.T @ best.jac))))
    except np.linalg.LinAlgError:  # pragma: no cover - singular in the flat limit
        marginal = np.full(6, span)

    profiles: dict[str, dict] = {}
    for index, name in enumerate(TWO_S2P1D_COORDINATES):
        ceiling = span if name not in ("k", "s") else 0.4
        width = float(np.clip(4.0 * marginal[index], 1e-4, ceiling))
        nodes = np.linspace(
            max(theta_hat[index] - width, lower[index]),
            min(theta_hat[index] + width, upper[index]),
            n_nodes,
        )
        free = [position for position in range(6) if position != index]
        values = []
        for node in nodes:
            def partial(reduced: np.ndarray, node=node, free=free) -> np.ndarray:
                theta = np.empty(6)
                theta[index] = node
                theta[free] = reduced
                return residuals(theta)

            solution = least_squares(
                partial,
                x0=theta_hat[free],
                bounds=(lower[free], upper[free]),
                xtol=1e-10,
                ftol=1e-10,
            )
            values.append(float(2.0 * solution.cost))
        values = np.array(values)
        floor = float(values.min())
        target = floor + delta_chi_square
        centre = int(np.argmin(values))
        lower_edge = _crossing(nodes[: centre + 1][::-1], values[: centre + 1][::-1], target)
        upper_edge = _crossing(nodes[centre:], values[centre:], target)
        closes = lower_edge is not None and upper_edge is not None
        profiles[name] = {
            "nodes": nodes.tolist(),
            "profile": values.tolist(),
            "interval_width": float(upper_edge - lower_edge) if closes else float("inf"),
            "closes_within_scan": bool(closes),
            "closes_below": lower_edge is not None,
            "closes_above": upper_edge is not None,
            # A minimum at the edge of the scan means the valley runs further
            # than the scan in that direction, which is a different failure from
            # a valley that is simply flat everywhere.
            "minimum_at_scan_edge": bool(centre in (0, nodes.size - 1)),
            "scan_half_width": float(width),
            "scan_hits_box": bool(
                nodes[0] <= lower[index] + 1e-12 or nodes[-1] >= upper[index] - 1e-12
            ),
            "chi_square_range": float(values.max() - floor),
            # Positive when profiling found a better optimum than the multi-start
            # fit did: itself a symptom of a valley with no well-defined bottom.
            "improvement_over_global_fit": float(chi_min - floor),
        }
    return {
        "channel": "magnitude_only" if magnitude_only else "complex_modulus",
        "chi_square_min": chi_min,
        "delta_chi_square": delta_chi_square,
        "n_data": curve.size if magnitude_only else 2 * curve.size,
        "profiles": profiles,
    }


def _crossing(nodes: np.ndarray, values: np.ndarray, target: float) -> float | None:
    """First place the profile crosses ``target``, linearly interpolated."""
    for index in range(1, nodes.size):
        if values[index] >= target:
            span = values[index] - values[index - 1]
            if span <= 0:
                return float(nodes[index])
            weight = (target - values[index - 1]) / span
            return float(nodes[index - 1] + weight * (nodes[index] - nodes[index - 1]))
    return None


def profile_alpha(
    curve: MasterCurve,
    alpha_grid: np.ndarray | None = None,
    delta_chi_square: float = 1.0,
) -> dict:
    """Profile chi-square in alpha, amplitude concentrated out at each node.

    Returns the profile, its minimum and the half-width at ``delta_chi_square``
    (1.0 for a one-parameter 68 % interval).  A6 is reported this way rather
    than by a curvature estimate so that a flat, non-parabolic profile -- the
    signature of a genuinely unidentifiable band -- cannot hide.
    """
    base = fit_springpot(curve)
    if alpha_grid is None:
        half_width = max(6.0 * base.sd_alpha, 0.01)
        alpha_grid = np.linspace(
            max(base.alpha - half_width, 1e-4), min(base.alpha + half_width, 1.0 - 1e-4), 121
        )
    omega_ref = base.omega_ref
    weights = _weights(curve)
    observed = np.concatenate([curve.g_prime, curve.g_double_prime])

    def concentrated_chi_square(alpha: float) -> float:
        shape = (1j * curve.omega) ** alpha
        column = np.concatenate([np.real(shape), np.imag(shape)]) * weights
        target = observed * weights
        amplitude = float(column @ target / (column @ column))
        residuals = amplitude * column - target
        return float(residuals @ residuals)

    profile = np.array([concentrated_chi_square(alpha) for alpha in alpha_grid])
    minimum = float(np.min(profile))
    inside = alpha_grid[profile <= minimum + delta_chi_square]
    width = float(inside[-1] - inside[0]) if inside.size >= 2 else float("nan")
    return {
        "alpha_grid": alpha_grid.tolist(),
        "profile": profile.tolist(),
        "alpha_hat": float(alpha_grid[int(np.argmin(profile))]),
        "chi_square_min": minimum,
        "delta_chi_square": delta_chi_square,
        "interval_width": width,
        "half_width": width / 2.0,
        "omega_ref_rad_s": float(omega_ref),
        "sd_alpha_curvature": float(base.sd_alpha),
    }


__all__ = [
    "SpringpotFit",
    "MagnitudeFit",
    "TwoS2P1DFit",
    "fit_springpot",
    "fit_magnitude_power_law",
    "fit_two_s2p1d",
    "two_s2p1d_conditioning",
    "profile_two_s2p1d",
    "TWO_S2P1D_COORDINATES",
    "profile_alpha",
    "residual_vector",
    "chi_square",
    "initial_alpha",
]
