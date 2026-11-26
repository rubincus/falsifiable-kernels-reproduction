"""A catalogue of fractional operators, and one fitter for all of them.

The case study's first question -- can a single springpot be told from a
discrete spectrum -- rejects a model nobody defends.  The question with stakes
in the domain is the next one: the pavement literature competes several
*fractional* operators, and they differ in ways a finite window may or may not
resolve.

    springpot          G* = V (i w)^a                              1 shape parameter
    Havriliak-Negami   G* = G_g - (G_g-G_e)/[1+(i w t)^a]^b        2
    Huet-Sayegh        2S2P1D without the dashpot                  3
    2S2P1D             the pavement standard                       4

They are not arbitrary alternatives.  Huet-Sayegh is 2S2P1D with the dashpot
removed, so the two are nested and differ only in whether the material flows;
Havriliak-Negami is not nested with either, and its relaxation function is a
Prabhakar (three-parameter Mittag-Leffler) function, which is why it is the one
fractional response in this list that is derived rather than posited.  All four
are thermodynamically admissible, so nothing here is settled by A5: the
discrimination is genuine.

Each operator is described by an :class:`OperatorSpec` -- how to build it from a
vector of unconstrained-ish coordinates, where its box is, and where to start --
and :func:`fit_operator` fits any of them the same way, so the discrimination
study is a loop rather than four special cases.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import least_squares

from .data import MasterCurve
from .models import (
    HavriliakNegami,
    HuetSayegh,
    LinearViscoelasticModel,
    Springpot,
    TwoS2P1D,
)


@dataclass(frozen=True)
class OperatorSpec:
    """Everything :func:`fit_operator` needs to fit one operator family."""

    name: str
    coordinates: tuple[str, ...]
    build: Callable[[np.ndarray], LinearViscoelasticModel]
    box: Callable[[MasterCurve], tuple[np.ndarray, np.ndarray]]
    start: Callable[[MasterCurve], np.ndarray]
    jitter: np.ndarray

    @property
    def n_parameters(self) -> int:
        return len(self.coordinates)


@dataclass(frozen=True)
class OperatorFit:
    """One fitted operator and the statistic every test in the package uses."""

    spec: OperatorSpec
    model: LinearViscoelasticModel
    theta: np.ndarray
    chi_square: float
    n_data: int
    success: bool
    residuals: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))

    @property
    def dof(self) -> int:
        return max(self.n_data - self.spec.n_parameters, 1)

    @property
    def reduced_chi_square(self) -> float:
        return self.chi_square / self.dof

    def summary(self) -> dict:
        return {
            "operator": self.spec.name,
            "n_parameters": self.spec.n_parameters,
            "parameters": {
                name: float(value) for name, value in zip(self.spec.coordinates, self.theta)
            },
            "chi_square": float(self.chi_square),
            "reduced_chi_square": float(self.reduced_chi_square),
            "n_data": int(self.n_data),
            "converged": bool(self.success),
        }


def _reference(curve: MasterCurve) -> tuple[float, float]:
    """Log magnitude at the band centre, and the log of the matching time."""
    omega_ref = curve.omega_ref
    log_magnitude = float(
        np.interp(np.log(omega_ref), np.log(curve.omega), np.log(curve.magnitude))
    )
    return log_magnitude, math.log(1.0 / omega_ref)


# -- the catalogue ----------------------------------------------------------
def _springpot_spec() -> OperatorSpec:
    def build(theta: np.ndarray) -> Springpot:
        log_v, alpha = theta
        return Springpot(V=math.exp(log_v), alpha=float(np.clip(alpha, 1e-4, 1 - 1e-4)))

    def box(curve: MasterCurve):
        log_magnitude, _ = _reference(curve)
        return (
            np.array([log_magnitude - 25.0, 1e-3]),
            np.array([log_magnitude + 25.0, 1.0 - 1e-3]),
        )

    def start(curve: MasterCurve) -> np.ndarray:
        log_magnitude, _ = _reference(curve)
        alpha = float(np.clip(np.mean(curve.delta_deg) / 90.0, 0.05, 0.95))
        return np.array([log_magnitude - alpha * math.log(curve.omega_ref), alpha])

    return OperatorSpec(
        name="springpot",
        coordinates=("log_v", "alpha"),
        build=build,
        box=box,
        start=start,
        jitter=np.array([1.0, 0.15]),
    )


def _havriliak_negami_spec() -> OperatorSpec:
    def build(theta: np.ndarray) -> HavriliakNegami:
        log_g, alpha, beta, log_tau = theta
        return HavriliakNegami(
            g_glassy=math.exp(log_g),
            alpha=float(np.clip(alpha, 1e-3, 1.0)),
            beta=float(np.clip(beta, 1e-3, 1.0)),
            tau=math.exp(log_tau),
        )

    def box(curve: MasterCurve):
        log_magnitude, log_tau = _reference(curve)
        return (
            np.array([log_magnitude - 2.0, 1e-3, 1e-3, log_tau - 12.0]),
            np.array([log_magnitude + 20.0, 1.0, 1.0, log_tau + 12.0]),
        )

    def start(curve: MasterCurve) -> np.ndarray:
        log_magnitude, log_tau = _reference(curve)
        return np.array([log_magnitude + 4.0, 0.6, 0.5, log_tau])

    return OperatorSpec(
        name="havriliak_negami",
        coordinates=("log_g_glassy", "alpha", "beta", "log_tau"),
        build=build,
        box=box,
        start=start,
        jitter=np.array([2.0, 0.2, 0.2, 2.0]),
    )


def _parabolic_build(theta: np.ndarray, with_dashpot: bool):
    if with_dashpot:
        log_g, k, s, log_delta, log_tau, log_beta = theta
    else:
        log_g, k, s, log_delta, log_tau = theta
    k = float(np.clip(k, 1e-3, 0.95))
    s = float(np.clip(s, 1e-3, 0.99))
    common = dict(
        g_glassy=math.exp(log_g),
        k=k,
        h=k + (1.0 - k) * s,
        delta=math.exp(log_delta),
        tau=math.exp(log_tau),
    )
    if with_dashpot:
        return TwoS2P1D(beta=math.exp(log_beta), **common)
    return HuetSayegh(**common)


def _parabolic_spec(with_dashpot: bool) -> OperatorSpec:
    coordinates = ("log_g_glassy", "k", "s", "log_delta", "log_tau")
    if with_dashpot:
        coordinates = coordinates + ("log_beta",)

    def box(curve: MasterCurve):
        log_magnitude, log_tau = _reference(curve)
        lower = [log_magnitude - 2.0, 1e-3, 1e-3, math.log(1e-2), log_tau - 12.0]
        upper = [log_magnitude + 20.0, 0.95, 0.99, math.log(1e3), log_tau + 12.0]
        if with_dashpot:
            lower.append(math.log(1e-2))
            upper.append(math.log(1e6))
        return np.array(lower), np.array(upper)

    def start(curve: MasterCurve) -> np.ndarray:
        log_magnitude, log_tau = _reference(curve)
        values = [log_magnitude + 4.0, 0.25, 0.45, math.log(2.0), log_tau]
        if with_dashpot:
            values.append(math.log(50.0))
        return np.array(values)

    jitter = np.array([2.0, 0.12, 0.2, 1.0, 2.0] + ([2.0] if with_dashpot else []))
    return OperatorSpec(
        name="2s2p1d" if with_dashpot else "huet_sayegh",
        coordinates=coordinates,
        build=lambda theta: _parabolic_build(theta, with_dashpot),
        box=box,
        start=start,
        jitter=jitter,
    )


SPRINGPOT = _springpot_spec()
HAVRILIAK_NEGAMI = _havriliak_negami_spec()
HUET_SAYEGH = _parabolic_spec(with_dashpot=False)
TWO_S2P1D = _parabolic_spec(with_dashpot=True)

#: In increasing order of shape parameters, which is the order that matters for
#: the discrimination question: can the extra freedom be seen in the data?
CATALOGUE: tuple[OperatorSpec, ...] = (SPRINGPOT, HAVRILIAK_NEGAMI, HUET_SAYEGH, TWO_S2P1D)
BY_NAME = {spec.name: spec for spec in CATALOGUE}


def fit_operator(
    curve: MasterCurve,
    spec: OperatorSpec,
    n_starts: int = 4,
    rng: np.random.Generator | None = None,
    theta0: np.ndarray | None = None,
) -> OperatorFit:
    """Weighted least squares of one operator on ``(G', G'')``.

    The same weighting as everywhere else in the package -- relative errors,
    floored -- so chi-squares are comparable across operators and against the
    thresholds the degeneracy study calibrates.

    ``theta0`` warm-starts the search from a known good point and skips the
    random restarts.  Replicate loops use it with the noiseless best fit of the
    same cell: for a Monte Carlo study that is both faster and better
    conditioned than restarting blind on every draw, since the replicates differ
    from the noiseless case only by the noise.
    """
    from .fitting import _weights

    weights = _weights(curve)
    observed = np.concatenate([curve.g_prime, curve.g_double_prime])
    lower, upper = spec.box(curve)

    def residuals(theta: np.ndarray) -> np.ndarray:
        predicted = spec.build(theta).gstar(curve.omega)
        stacked = np.concatenate([np.real(predicted), np.imag(predicted)])
        return (stacked - observed) * weights

    generator = rng if rng is not None else np.random.default_rng(0)
    if theta0 is not None:
        starts = [np.clip(np.asarray(theta0, dtype=float), lower, upper)]
    else:
        starts = [np.clip(spec.start(curve), lower, upper)]
        for _ in range(max(n_starts - 1, 0)):
            perturbed = starts[0] + generator.normal(0.0, spec.jitter)
            starts.append(np.clip(perturbed, lower, upper))

    best, best_cost = None, float("inf")
    for theta0 in starts:
        try:
            solution = least_squares(
                residuals, x0=theta0, bounds=(lower, upper), xtol=1e-12, ftol=1e-12
            )
        except ValueError:  # pragma: no cover - defensive
            continue
        if solution.cost < best_cost:
            best_cost, best = float(solution.cost), solution
    if best is None:  # pragma: no cover
        raise RuntimeError(f"no start converged for {spec.name}")
    return OperatorFit(
        spec=spec,
        model=spec.build(best.x),
        theta=best.x,
        chi_square=float(2.0 * best.cost),
        n_data=2 * curve.size,
        success=bool(best.success),
        residuals=best.fun,
    )


__all__ = [
    "OperatorSpec",
    "OperatorFit",
    "fit_operator",
    "CATALOGUE",
    "BY_NAME",
    "SPRINGPOT",
    "HAVRILIAK_NEGAMI",
    "HUET_SAYEGH",
    "TWO_S2P1D",
]
