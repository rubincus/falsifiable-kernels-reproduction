"""The exact-likelihood machinery, against dense linear algebra.

The estimator battery evaluates Toeplitz determinants by Durbin--Levinson
recursion and quadratic forms through the Gohberg--Semencul inverse, because
forming and factoring the covariance directly is out of reach at the record
lengths used.  Those are the two places where a silent numerical error would
change a headline number -- ``the exact likelihood restores coverage'' rests on
them -- and neither is visible in the study's output.  So they are checked here
against a dense Cholesky at sizes where the dense route is still affordable,
which is what the review asked for: a test in the repository rather than a note
in a validation report.

Run:  python tests/test_toeplitz.py   (or pytest)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.trajectories.battery import (  # noqa: E402
    _quadratic_forms_from_first_inverse_column,
    fgn_covariance,
    toeplitz_logdet,
)
from mkoif.trajectories.generators import fgn_batch  # noqa: E402

SIZES = (16, 64, 256)
HURSTS = (0.15, 0.35, 0.50, 0.70, 0.90)


def _dense(n: int, hurst: float, sigma_loc: float) -> np.ndarray:
    from scipy.linalg import toeplitz

    return toeplitz(fgn_covariance(n, hurst, sigma_loc))


def test_covariance_is_positive_definite() -> None:
    """A covariance that is not positive definite would make every later test vacuous."""
    for n in SIZES:
        for hurst in HURSTS:
            for sigma in (0.0, 0.2):
                eigenvalues = np.linalg.eigvalsh(_dense(n, hurst, sigma))
                assert eigenvalues.min() > 0.0, (n, hurst, sigma, eigenvalues.min())
    print("fGn covariance positive definite      OK")


def test_durbin_levinson_logdet_matches_cholesky() -> None:
    worst = 0.0
    for n in SIZES:
        for hurst in HURSTS:
            for sigma in (0.0, 0.2):
                first_row = fgn_covariance(n, hurst, sigma)
                recursive = toeplitz_logdet(first_row)
                # Cholesky: log|C| = 2 sum log diag(L), stable where it is affordable.
                cholesky = np.linalg.cholesky(_dense(n, hurst, sigma))
                dense = 2.0 * float(np.sum(np.log(np.diag(cholesky))))
                relative = abs(recursive - dense) / max(abs(dense), 1.0)
                worst = max(worst, relative)
                assert relative < 1e-9, (n, hurst, sigma, recursive, dense)
    print(f"Durbin--Levinson log-determinant      OK (worst relative {worst:.1e})")


def _fast_quadratic(first_row: np.ndarray, increments: np.ndarray) -> np.ndarray:
    """Call the battery's FFT path with the framing it expects."""
    from scipy.fft import next_fast_len
    from scipy.linalg import solve_toeplitz

    n = first_row.size
    nfft = next_fast_len(2 * n)
    reversed_fft = np.fft.rfft(increments[:, ::-1], n=nfft, axis=1)
    unit = np.zeros(n)
    unit[0] = 1.0
    first_inverse = solve_toeplitz((first_row, first_row), unit, check_finite=False)
    return _quadratic_forms_from_first_inverse_column(reversed_fft, first_inverse, n, nfft)


def test_gohberg_semencul_quadratic_forms_match_dense_solve() -> None:
    rng = np.random.default_rng(20260814)
    worst = 0.0
    for n in SIZES:
        for hurst in HURSTS:
            for sigma in (0.0, 0.2):
                first_row = fgn_covariance(n, hurst, sigma)
                increments = rng.normal(size=(7, n))
                fast = _fast_quadratic(first_row, increments)
                dense_matrix = _dense(n, hurst, sigma)
                slow = np.array(
                    [row @ np.linalg.solve(dense_matrix, row) for row in increments]
                )
                relative = float(np.max(np.abs(fast - slow) / np.abs(slow)))
                worst = max(worst, relative)
                assert relative < 1e-6, (n, hurst, sigma, relative)
    print(f"Gohberg--Semencul quadratic forms     OK (worst relative {worst:.1e})")


def test_likelihood_is_maximised_at_the_true_hurst() -> None:
    """End to end: the two routines together must locate the generating exponent.

    A sign error or a transposed index can leave both components accurate in
    isolation and still put the optimum in the wrong place, so the assembled
    objective is checked as well.
    """
    n = 256
    for truth in (0.35, 0.70):
        rng = np.random.default_rng(np.random.SeedSequence([7, int(100 * truth)]))
        increments = fgn_batch(n, truth, 400, rng)
        grid = np.linspace(0.1, 0.95, 35)
        objective = []
        for hurst in grid:
            first_row = fgn_covariance(n, hurst, 0.0)
            logdet = toeplitz_logdet(first_row)
            quadratic = _fast_quadratic(first_row, increments)
            # Profile the scale analytically, as the battery does.
            objective.append(np.mean(logdet + n * np.log(quadratic / n)))
        best = float(grid[int(np.argmin(objective))])
        assert abs(best - truth) < 0.05, (truth, best)
    print("likelihood peaks at the true H        OK")


def test_localisation_noise_enters_only_the_diagonal() -> None:
    """sigma_loc adds an independent measurement error, so its signature is exact."""
    n = 32
    for hurst in (0.3, 0.7):
        clean = _dense(n, hurst, 0.0)
        noisy = _dense(n, hurst, 0.25)
        difference = noisy - clean
        # Differencing an independent noise gives 2 sigma^2 on the diagonal and
        # -sigma^2 on the first off-diagonals; nothing anywhere else.
        expected = np.zeros_like(difference)
        np.fill_diagonal(expected, 2.0 * 0.25**2)
        np.fill_diagonal(expected[1:], -(0.25**2))
        np.fill_diagonal(expected[:, 1:], -(0.25**2))
        assert np.allclose(difference, expected, atol=1e-12), np.abs(difference - expected).max()
    print("localisation noise signature exact    OK")


if __name__ == "__main__":
    test_covariance_is_positive_definite()
    test_durbin_levinson_logdet_matches_cholesky()
    test_gohberg_semencul_quadratic_forms_match_dense_solve()
    test_likelihood_is_maximised_at_the_true_hurst()
    test_localisation_noise_enters_only_the_diagonal()
    print("all Toeplitz tests passed")
