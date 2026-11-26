"""Exact interconversion between relaxation modulus and creep compliance.

Linear viscoelasticity ties the two step responses by the Volterra identity

    int_0^t G(t-s) J(s) ds = t      for all t >= 0,

the Laplace statement ``G^(s) J^(s) = 1/s^2``.  Nothing is fitted here: given
``G`` the compliance ``J`` is determined, so predicting a creep test from an
oscillatory fit is a genuine zero-parameter, out-of-protocol prediction --
falsifier 2 of the case study.

Two numerical facts shape the implementation.  First, the identity above is a
Volterra equation *of the first kind*; discretising it directly is unstable, so
we differentiate once and solve the second-kind form

    G(0) J(t) + int_0^t G'(t-s) J(s) ds = 1,   J(0) = 1/G(0).

Second, a relaxation spectrum spanning many decades is stiff: the kernel varies
on the scale of the shortest relaxation time while the grid must span the
longest.  Plain quadrature therefore fails.  For a Prony kernel the convolution
with each exponential obeys an exact recursion between grid points, and only the
compliance is approximated (linearly) inside a step.  That scheme is used here:
it is unconditionally stable, costs O(n_steps x n_modes), and reproduces the
closed-form single-Maxwell and springpot compliances to ~1e-6 relative.

Every ``G`` in this package is available as a Prony series -- fitted spectra are
Prony by construction, and analytic models get a validated dense representation
from :func:`mkoif.viscoelastic.spectra.dense_prony` -- so the exact path is the
default one.  For the reverse direction (creep data -> oscillatory prediction)
fit a spectrum to the creep curve instead of inverting numerically.
"""

from __future__ import annotations

import numpy as np


def _log_grid(t_min: float, t_max: float, per_decade: int) -> np.ndarray:
    """Grid ``[0, t_min, ..., t_max]``, log-spaced above zero."""
    if not 0.0 < t_min < t_max:
        raise ValueError(f"need 0 < t_min < t_max, got {t_min}, {t_max}")
    decades = np.log10(t_max / t_min)
    count = max(int(np.ceil(decades * per_decade)) + 1, 2)
    return np.concatenate([[0.0], np.geomspace(t_min, t_max, count)])


_SMALL = 1e-4


def _step_coefficients(step: float, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact per-step convolution weights for ``exp(-t/tau)`` with linear ``J``.

    Returns ``(decay, area, carry)`` where ``area = int_0^h exp(-u/tau) du`` and
    ``carry = (1/h) int_0^h (h-u) exp(-u/tau) du`` is the weight of the value at
    the end of the step.  For ``h << tau`` both expressions are differences of
    nearly equal numbers, so the series expansions are used there (they are the
    stiff-mode limit ``area -> h``, ``carry -> h/2``: the trapezoid rule).
    """
    x = step / tau
    decay = np.exp(-x)
    small = x < _SMALL
    area = np.where(small, step * (1.0 - x / 2.0 + x * x / 6.0), tau * (-np.expm1(-x)))
    carry = np.where(
        small,
        step * (0.5 - x / 6.0 + x * x / 24.0),
        tau * (x * (-np.expm1(-x)) - (1.0 - (1.0 + x) * decay)) / np.where(small, 1.0, x),
    )
    return decay, area, carry


def creep_from_prony(
    g: np.ndarray,
    tau: np.ndarray,
    t: np.ndarray,
    g_equilibrium: float = 0.0,
    per_decade: int = 40,
) -> np.ndarray:
    """Creep compliance of ``G(t) = g_e + sum_i g_i exp(-t/tau_i)``.

    Exact recursive convolution: writing ``I_i(t) = int_0^t exp(-(t-s)/tau_i)
    J(s) ds``, each ``I_i`` advances by ``I_i(t+h) = exp(-h/tau_i) I_i(t) +
    (exact integral of the linear piece of J)``, so the stiff exponentials are
    never discretised.  The second-kind equation is then a scalar solve per
    step.
    """
    g = np.atleast_1d(np.asarray(g, dtype=float))
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    t = np.atleast_1d(np.asarray(t, dtype=float))
    if np.any(t < 0.0):
        raise ValueError("creep compliance is requested at negative times")
    glassy = float(g_equilibrium + np.sum(g))
    if glassy <= 0.0:
        raise ValueError("G(0) must be positive")

    positive = t[t > 0.0]
    if positive.size == 0:
        return np.full_like(t, 1.0 / glassy)
    grid = _log_grid(min(positive.min(), positive.max() / 1e8), positive.max(), per_decade)

    rate = g / tau  # weights of -G'(t) = sum_i (g_i/tau_i) exp(-t/tau_i)
    accumulated = np.zeros_like(g)
    values = np.empty(grid.size, dtype=float)
    values[0] = 1.0 / glassy
    for index in range(1, grid.size):
        step = grid[index] - grid[index - 1]
        decay, area, carry = _step_coefficients(step, tau)
        # G(0) J_next + [G'(*) convolution] = 1, with the convolution split into
        # the part known at the previous node and the part proportional to J_next.
        known = float(np.sum(rate * (decay * accumulated + values[index - 1] * (area - carry))))
        diagonal = glassy - float(np.sum(rate * carry))
        values[index] = (1.0 + known) / diagonal
        accumulated = (
            decay * accumulated
            + values[index - 1] * (area - carry)
            + values[index] * carry
        )
    out = np.empty_like(t)
    mask = t > 0.0
    out[mask] = np.exp(
        np.interp(np.log(t[mask]), np.log(grid[1:]), np.log(np.maximum(values[1:], 1e-300)))
    )
    out[~mask] = 1.0 / glassy
    return out


def creep_from_relaxation(model, t: np.ndarray, per_decade: int = 40) -> np.ndarray:
    """Creep compliance implied by a Prony-series relaxation modulus.

    ``model`` is any object exposing ``g``, ``tau`` and ``g_equilibrium``
    (:class:`mkoif.viscoelastic.models.PronySeries` and anything built from it).
    """
    return creep_from_prony(
        model.g,
        model.tau,
        np.asarray(t, dtype=float),
        g_equilibrium=float(getattr(model, "g_equilibrium", 0.0)),
        per_decade=per_decade,
    )


def volterra_identity_residual(model, t: np.ndarray, n_quadrature: int = 20001) -> np.ndarray:
    """Relative error of ``int_0^t G(t-s) J(s) ds = t`` at the requested times.

    A direct, independent check of the solver: the integral is evaluated by
    dense trapezoid quadrature using the solved ``J``, and compared with ``t``.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    errors = np.empty_like(t)
    for index, upper in enumerate(t):
        nodes = np.linspace(0.0, float(upper), n_quadrature)[1:]
        compliance = creep_from_relaxation(model, nodes)
        integral = float(np.trapezoid(model.relaxation(upper - nodes) * compliance, nodes))
        errors[index] = integral / float(upper) - 1.0
    return errors


__all__ = ["creep_from_prony", "creep_from_relaxation", "volterra_identity_residual"]
