"""Lemma 1 (springpot Fisher information) against a numerical Jacobian.

The closed forms in :mod:`mkoif.viscoelastic.information` carry two statements
of the manuscript: the Cramer--Rao bound that explains how sd(alpha) falls with
bandwidth, and the reference frequency at which the exponent and the amplitude
decorrelate, with the condition for it to lie inside the measured band.  They
are checked here against the information matrix built from finite-difference
derivatives of the log-scale model, for exponents across (0, 1) and for
uneven grids, so that an algebra slip cannot hide behind the simulations.

Run:  python tests/test_springpot_information.py   (or pytest)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.viscoelastic.information import (  # noqa: E402
    alpha_variance_bound,
    decorrelating_frequency,
    fisher_information,
    minimum_band_for_inside,
)


def _numerical_information(alpha: float, omega: np.ndarray, sigma: float, omega_ref: float) -> np.ndarray:
    """J^T J / sigma^2 with J the derivative of (ln G', ln G'') wrt (alpha, ln A)."""

    def mean(params: np.ndarray) -> np.ndarray:
        a, log_amplitude = params
        x = np.log(omega / omega_ref)
        base = log_amplitude + a * x
        return np.concatenate([base + math.log(math.cos(a * math.pi / 2)), base + math.log(math.sin(a * math.pi / 2))])

    point = np.array([alpha, 0.3])
    step = 1e-6
    jacobian = np.column_stack(
        [(mean(point + step * e) - mean(point - step * e)) / (2 * step) for e in np.eye(2)]
    )
    return jacobian.T @ jacobian / sigma**2


def test_closed_form_matches_numerical_information() -> None:
    rng = np.random.default_rng(7)
    for alpha in (0.1, 0.3, 0.5, 0.6, 0.8, 0.95):
        omega = np.sort(10 ** rng.uniform(-2, 3, size=23))  # deliberately uneven grid
        for omega_ref in (1.0, 10.0, float(np.exp(np.log(omega).mean()))):
            closed = fisher_information(alpha, omega, 0.02, omega_ref)
            numeric = _numerical_information(alpha, omega, 0.02, omega_ref)
            scale = float(np.abs(numeric).max())
            assert np.allclose(closed, numeric, rtol=1e-6, atol=1e-8 * scale), (alpha, omega_ref, closed, numeric)
    print("closed-form information matrix        OK")


def test_bound_is_the_inverse_information_and_pivot_free() -> None:
    rng = np.random.default_rng(11)
    for alpha in (0.2, 0.5, 0.7, 0.9):
        omega = np.sort(10 ** rng.uniform(-1, 2, size=17))
        bound = alpha_variance_bound(alpha, omega, 0.03)
        for omega_ref in (0.1, 1.0, 100.0):
            inverse = np.linalg.inv(fisher_information(alpha, omega, 0.03, omega_ref))
            assert math.isclose(inverse[0, 0], bound, rel_tol=1e-9), (alpha, omega_ref)
    print("Cramer-Rao bound, pivot-independent   OK")


def test_decorrelating_frequency_and_inside_condition() -> None:
    for alpha in (0.15, 0.3, 0.5, 0.6, 0.8, 0.9):
        omega = np.geomspace(1.0, 1e3, 31)
        star = decorrelating_frequency(alpha, omega)
        information = fisher_information(alpha, omega, 0.02, star)
        assert abs(information[0, 1]) < 1e-8 * information[0, 0], (alpha, information)
        need = minimum_band_for_inside(alpha)
        for band, inside in ((need * 1.01 + 1e-9, True), (need * 0.99, False)):
            if band <= 0.0:
                continue
            centre = 10.0
            grid = np.geomspace(centre * 10 ** (-band / 2), centre * 10 ** (band / 2), 41)
            star_band = decorrelating_frequency(alpha, grid)
            assert bool(grid[0] <= star_band <= grid[-1]) == inside, (alpha, band, star_band)
    print("decorrelating frequency and condition OK")


if __name__ == "__main__":
    test_closed_form_matches_numerical_information()
    test_bound_is_the_inverse_information_and_pivot_free()
    test_decorrelating_frequency_and_inside_condition()
    print("all springpot-information tests passed")
