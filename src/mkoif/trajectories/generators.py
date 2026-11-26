"""Trajectory generators and the two scale-invariant observables.

Verbatim from the Version 5 package (``src/reproduce.py``): the Davies--Harte
circulant embedding for fractional Gaussian noise, the CTRW/SBM/diffusing-
diffusivity simulators, the log-log slope estimator and the time-averaged MSD.
Splitting the file did not touch the numerics -- the study results are bitwise
identical, which is checked by ``scripts/verify_refactor.py``.
"""

from __future__ import annotations

import math

import numpy as np

from .config import ALPHA


def fgn_batch(n: int, hurst: float, count: int, rng: np.random.Generator) -> np.ndarray:
    """Davies-Harte/circulant embedding of fractional Gaussian noise."""
    k = np.arange(n, dtype=float)
    gamma = 0.5 * (
        np.abs(k + 1.0) ** (2.0 * hurst)
        - 2.0 * np.abs(k) ** (2.0 * hurst)
        + np.abs(k - 1.0) ** (2.0 * hurst)
    )
    row = np.concatenate([gamma, [0.0], gamma[1:][::-1]])
    eigen = np.fft.fft(row).real
    if eigen.min() < -1e-10:
        raise RuntimeError(f"negative circulant eigenvalue: {eigen.min()}")
    eigen = np.maximum(eigen, 0.0)
    out = np.empty((count, n), dtype=float)
    batch = 100
    for start in range(0, count, batch):
        stop = min(count, start + batch)
        white = rng.normal(size=(stop - start, 2 * n))
        transformed = np.fft.ifft(
            np.fft.fft(white, axis=1) * np.sqrt(eigen)[None, :], axis=1
        ).real
        out[start:stop] = transformed[:, :n]
    return out


def fbm_paths(n: int, count: int, rng: np.random.Generator, alpha: float = ALPHA) -> np.ndarray:
    increments = fgn_batch(n, alpha / 2.0, count, rng)
    return np.column_stack([np.zeros(count), np.cumsum(increments, axis=1)])


def ctrw_paths(n: int, count: int, rng: np.random.Generator, alpha: float = ALPHA) -> np.ndarray:
    grid = np.arange(n + 1, dtype=float)
    paths = np.zeros((count, n + 1), dtype=float)
    for index in range(count):
        waits: list[np.ndarray] = []
        total = 0.0
        while total <= n:
            block = 1.0 + rng.pareto(alpha, size=512)
            waits.append(block)
            total += float(block.sum())
        event_times = np.cumsum(np.concatenate(waits))
        valid = event_times <= n
        event_times = event_times[valid]
        jumps = rng.normal(size=event_times.size)
        positions = np.concatenate([[0.0], np.cumsum(jumps)])
        event_index = np.searchsorted(event_times, grid, side="right")
        paths[index] = positions[event_index]
    return paths


def sbm_paths(n: int, count: int, rng: np.random.Generator, alpha: float = ALPHA) -> np.ndarray:
    time = np.arange(n + 1, dtype=float)
    variance = np.diff(time**alpha)
    increments = rng.normal(size=(count, n)) * np.sqrt(variance)[None, :]
    return np.column_stack([np.zeros(count), np.cumsum(increments, axis=1)])


def diffusing_diffusivity_paths(
    n: int, count: int, rng: np.random.Generator, substeps: int = 1
) -> np.ndarray:
    """Diffusing-diffusivity paths with a resolved diffusivity path.

    The diffusivity is ``Y^2`` for an Ornstein-Uhlenbeck ``Y``; over one unit
    step the displacement is Gaussian with variance ``2 * integral of Y^2``.
    With ``substeps=1`` that integral is approximated by a single sample of
    ``Y^2``, which is what the Version 5 generator did and what the archived
    results reproduce; the refinement study showed that approximation moves the
    kurtosis materially, so the central experiment now resolves it.

    ``substeps=m`` advances the OU process exactly on a grid of ``1/m`` and
    accumulates the integrated variance before drawing one displacement per unit
    step.  Drawing one Gaussian per unit step, rather than ``m`` of them, is not
    a shortcut: conditionally on the ``Y`` path the two are the same
    distribution, and the integrated form makes the cost of refinement linear in
    the OU updates alone.
    """
    if substeps < 1:
        raise ValueError(f"substeps must be at least 1, got {substeps}")
    tau = 200.0
    dt = 1.0 / substeps
    phi = math.exp(-dt / tau)
    innovation = math.sqrt(1.0 - phi * phi)
    y = rng.normal(size=count)
    paths = np.zeros((count, n + 1), dtype=float)
    for step in range(1, n + 1):
        integrated = np.zeros(count)
        for _ in range(substeps):
            y = phi * y + innovation * rng.normal(size=count)
            integrated += y * y * dt
        dx = np.sqrt(2.0 * integrated) * rng.normal(size=count)
        paths[:, step] = paths[:, step - 1] + dx
    return paths


def slope(x: np.ndarray, y: np.ndarray) -> float:
    mask = (x > 0) & (y > 0) & np.isfinite(y)
    if np.count_nonzero(mask) < 2:
        return float("nan")
    return float(np.polyfit(np.log(x[mask]), np.log(y[mask]), 1)[0])


def tamsd(paths: np.ndarray, lags: np.ndarray) -> np.ndarray:
    values = np.empty((paths.shape[0], len(lags)), dtype=float)
    for index, lag in enumerate(lags):
        delta = paths[:, lag:] - paths[:, :-lag]
        values[:, index] = np.mean(delta * delta, axis=1)
    return values
