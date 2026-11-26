"""Gaussianity of the diffusing-diffusivity displacement as a function of lag.

The diffusing-diffusivity (DD) family of the study draws its diffusivity as
``D = Y^2`` with ``Y`` a stationary Ornstein--Uhlenbeck process of unit
variance and correlation time ``tau`` (``tau = 200`` steps in
:func:`mkoif.trajectories.generators.diffusing_diffusivity_paths`).  Over a lag
``lag`` the displacement is, conditionally on the diffusivity path, Gaussian
with variance ``2 S`` where ``S`` is the integral of ``D`` over the lag, so its
kurtosis is ``3 E[S^2] / E[S]^2`` and its excess kurtosis is
``3 Var(S) / E[S]^2``.  Isserlis' theorem gives
``Cov(D(t), D(t')) = 2 exp(-2 |t - t'| / tau)`` and ``E[S] = lag``, hence

    excess(lag) = (3 / lag^2) [2 lag tau (1 - e^{-2 lag/tau})
                               - tau^2 (1 - e^{-2 lag/tau} (1 + 2 lag/tau))],

which falls from 6 as ``lag -> 0`` to ``6 tau / lag`` for ``lag >> tau``.

Gaussianity of DD is therefore a *limit* in the lag, not a property of the
record length: a long record still contains short lags, at which the
displacement is strongly non-Gaussian.  With finite data it is a decision at a
tolerance, and :func:`simulated_excess_kurtosis` measures the estimator's
spread so the tolerance can be stated.
"""

from __future__ import annotations

import math

import numpy as np


def dd_excess_kurtosis(lag: float | np.ndarray, tau: float = 200.0) -> np.ndarray:
    """Closed-form excess kurtosis of the DD displacement over ``lag``."""
    lag = np.asarray(lag, dtype=float)
    if np.any(lag <= 0.0) or tau <= 0.0:
        raise ValueError("lag and tau must be positive")
    ratio = 2.0 * lag / tau
    decay = np.exp(-ratio)
    variance = 2.0 * lag * tau * (1.0 - decay) - tau * tau * (1.0 - decay * (1.0 + ratio))
    return 3.0 * variance / (lag * lag)


def simulated_displacements(
    lags: tuple[int, ...],
    count: int,
    rng: np.random.Generator,
    tau: float = 200.0,
    substeps: int = 4,
    with_integral: bool = False,
):
    """Displacements over each lag from a stationary start, without storing paths.

    The OU process is advanced exactly on a grid of ``1/substeps`` and its square
    integrated over each unit step, as in the study's generator with resolved
    diffusivity; one Gaussian is then drawn per unit step.  With
    ``with_integral`` the integrated diffusivity ``S`` over each lag is returned
    as well: ``3 Var(S) / E[S]^2`` is the excess kurtosis without the heavy-tail
    bias of the sample kurtosis, so it checks the closed form directly.
    """
    if substeps < 1:
        raise ValueError("substeps must be at least 1")
    horizon = max(lags)
    wanted = set(lags)
    dt = 1.0 / substeps
    phi = math.exp(-dt / tau)
    innovation = math.sqrt(1.0 - phi * phi)
    y = rng.normal(size=count)
    position = np.zeros(count)
    accumulated = np.zeros(count)
    out: dict[int, np.ndarray] = {}
    integrals: dict[int, np.ndarray] = {}
    for step in range(1, horizon + 1):
        integrated = np.zeros(count)
        for _ in range(substeps):
            y = phi * y + innovation * rng.normal(size=count)
            integrated += y * y * dt
        accumulated += integrated
        position = position + np.sqrt(2.0 * integrated) * rng.normal(size=count)
        if step in wanted:
            out[step] = position.copy()
            integrals[step] = accumulated.copy()
    return (out, integrals) if with_integral else out


def excess_kurtosis(sample: np.ndarray) -> float:
    centered = sample - sample.mean()
    second = np.mean(centered**2)
    return float(np.mean(centered**4) / second**2 - 3.0)


def simulated_excess_kurtosis(
    lags: tuple[int, ...],
    count: int,
    batches: int,
    rng: np.random.Generator,
    tau: float = 200.0,
    substeps: int = 4,
) -> dict[int, dict[str, float]]:
    """Excess kurtosis per lag over ``batches`` independent batches of ``count``.

    Returns, per lag, the mean over batches, its Monte Carlo standard error and
    the standard deviation of a single batch's estimate -- the tolerance an
    experiment with ``count`` trajectories works at.
    """
    displacements, integrals = simulated_displacements(
        lags, count * batches, rng, tau, substeps, with_integral=True
    )
    out = {}
    for lag in lags:
        values = np.array(
            [excess_kurtosis(chunk) for chunk in np.split(displacements[lag], batches)]
        )
        conditional = np.array(
            [3.0 * chunk.var(ddof=1) / chunk.mean() ** 2 for chunk in np.split(integrals[lag], batches)]
        )
        out[lag] = {
            "mean": float(values.mean()),
            "mcse": float(values.std(ddof=1) / math.sqrt(batches)),
            "sd_single": float(values.std(ddof=1)),
            "from_integral": float(conditional.mean()),
            "from_integral_mcse": float(conditional.std(ddof=1) / math.sqrt(batches)),
            "closed_form": float(dd_excess_kurtosis(lag, tau)),
        }
    return out


__all__ = [
    "dd_excess_kurtosis",
    "simulated_displacements",
    "excess_kurtosis",
    "simulated_excess_kurtosis",
]
