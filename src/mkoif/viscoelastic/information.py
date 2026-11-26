"""Closed-form Fisher information of a springpot frequency sweep (Lemma 1).

A springpot in pivot coordinates, ``G*(w) = A (w / w_ref)^a exp(i a pi / 2)``,
observed through ``G'`` and ``G''`` with independent multiplicative log-normal
errors of relative standard deviation ``sigma`` -- the error model of
:meth:`mkoif.viscoelastic.data.MasterCurve.with_noise`.  In logarithms both
channels are linear in ``(a, ln A)`` with regressor ``x = ln(w / w_ref)`` and
offsets ``ln cos(a pi/2)`` and ``ln sin(a pi/2)``, so the Fisher information
has a closed form, and three consequences follow:

* the Cramer--Rao bound on ``a``, which does not depend on ``w_ref``;
* the unique reference frequency at which ``a`` and ``ln A`` decorrelate,
  ``ln w* = mean(ln w) + (pi/2) cot(a pi)``;
* the condition for ``w*`` to fall inside a centred band of ``B`` decades,
  ``B >= (pi / ln 10) |cot(a pi)|``.

The phase channel is what moves ``w*`` away from the log-centre of the grid;
with the magnitude channel alone (as for a time-averaged MSD fit) the
decorrelating point is the mean of the regressor and always lies inside.
"""

from __future__ import annotations

import math

import numpy as np


def _offsets(alpha: float) -> tuple[float, float]:
    theta = 0.5 * math.pi * alpha
    return 0.5 * math.pi * math.tan(theta), 0.5 * math.pi / math.tan(theta)


def fisher_information(
    alpha: float, omega: np.ndarray, rel_sigma: float, omega_ref: float
) -> np.ndarray:
    """2 x 2 Fisher information for ``(alpha, ln A)``."""
    x = np.log(np.asarray(omega, dtype=float) / omega_ref)
    t, c = _offsets(alpha)
    u, v = x - t, x + c
    off = float(np.sum(u + v))
    return np.array([[float(np.sum(u * u + v * v)), off], [off, 2.0 * x.size]]) / rel_sigma**2


def alpha_variance_bound(alpha: float, omega: np.ndarray, rel_sigma: float) -> float:
    """Cramer--Rao bound on Var(alpha_hat): 2 sigma^2 / (n [4 s^2 + pi^2 / sin^2(alpha pi)])."""
    log_omega = np.log(np.asarray(omega, dtype=float))
    spread = float(np.var(log_omega))
    phase = math.pi**2 / math.sin(math.pi * alpha) ** 2
    return 2.0 * rel_sigma**2 / (log_omega.size * (4.0 * spread + phase))


def decorrelating_frequency(alpha: float, omega: np.ndarray) -> float:
    """The unique ``w_ref`` at which alpha_hat and ln A_hat are uncorrelated."""
    log_omega = np.log(np.asarray(omega, dtype=float))
    return float(math.exp(log_omega.mean() + 0.5 * math.pi / math.tan(math.pi * alpha)))


def minimum_band_for_inside(alpha: float) -> float:
    """Smallest centred bandwidth, in decades, that contains the decorrelating frequency."""
    return math.pi * abs(1.0 / math.tan(math.pi * alpha)) / math.log(10.0)


def information_crossover_band(alpha: float) -> float:
    """Bandwidth, in decades, at which the magnitude channel's information equals the phase's.

    For a log-uniform grid ``Var(ln w) ~ (B ln 10)^2 / 12``; below this
    bandwidth the phase channel dominates and sd(alpha) falls as B^(-1/2),
    above it the magnitude channel dominates and sd(alpha) falls as B^(-3/2).
    """
    return math.sqrt(3.0) * math.pi / (math.log(10.0) * math.sin(math.pi * alpha))


__all__ = [
    "fisher_information",
    "alpha_variance_bound",
    "decorrelating_frequency",
    "minimum_band_for_inside",
    "information_crossover_band",
]
