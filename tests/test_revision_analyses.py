"""The two analyses added in revision, against dense algebra and closed forms.

``scripts/joint_noise_mle.py`` runs the Durbin--Levinson recursion on many
covariances at once and reads the first column of each inverse from its last
prediction coefficients; ``scripts/ctrw_finite_time.py`` counts renewals on the
integer grid and evaluates the asymptotic series of the counting function.  A
silent error in any of these would move a number of the manuscript without
showing in the output, so each is checked here where an independent answer is
cheap: dense Cholesky and solves, an exactly quadratic objective, constant
waiting times, and the closed-form coefficients quoted in the text.

Run:  python tests/test_revision_analyses.py   (or pytest)
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.trajectories.battery import fgn_covariance  # noqa: E402
from mkoif.trajectories.generators import ctrw_paths, fbm_paths  # noqa: E402


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


joint = _script("joint_noise_mle")
ctrw = _script("ctrw_finite_time")


def _noise_rows(n: int, hurst: float, ratios: tuple[float, ...]) -> np.ndarray:
    rows = np.tile(fgn_covariance(n, hurst, 0.0), (len(ratios), 1))
    for i, ratio in enumerate(ratios):
        rows[i, 0] += 2.0 * ratio
        if n > 1:
            rows[i, 1] -= ratio
    return rows


def test_vectorised_durbin_levinson_matches_dense() -> None:
    from scipy.linalg import toeplitz

    ratios = (0.0, 1e-3, 0.04, 1.0)
    worst_logdet = worst_column = 0.0
    for n in (2, 16, 64, 256):
        for hurst in (0.05, 0.35, 0.50, 0.70, 0.95):
            rows = _noise_rows(n, hurst, ratios)
            logdet, first = joint.durbin_levinson(rows)
            for i in range(len(ratios)):
                dense = toeplitz(rows[i])
                cholesky = np.linalg.cholesky(dense)
                reference = 2.0 * float(np.sum(np.log(np.diag(cholesky))))
                unit = np.zeros(n)
                unit[0] = 1.0
                column = np.linalg.solve(dense, unit)
                worst_logdet = max(worst_logdet, abs(logdet[i] - reference) / max(abs(reference), 1.0))
                worst_column = max(worst_column, float(np.max(np.abs(first[i] - column)) / np.max(np.abs(column))))
    assert worst_logdet < 1e-9, worst_logdet
    assert worst_column < 1e-7, worst_column
    print(f"batched Durbin--Levinson             OK (log det {worst_logdet:.1e}, inverse column {worst_column:.1e})")


def test_profile_over_noise_ratio_matches_dense_likelihood() -> None:
    """Joint profile and oracle objective at one H, against dense solves."""
    from scipy.linalg import toeplitz

    n, hurst, sigma = 48, 0.35, 0.2
    rng = np.random.default_rng(20261209)
    paths = fbm_paths(n, 6, rng, 0.7) + sigma * rng.normal(size=(6, n + 1))
    increments = np.diff(paths, axis=1)
    out = joint._profile_hurst_values((increments, sigma, np.array([hurst])))
    unit_fgn = toeplitz(fgn_covariance(n, hurst, 0.0))
    second_difference = toeplitz(np.r_[2.0, -1.0, np.zeros(n - 2)])

    def objective(row: np.ndarray, ratio: float) -> float:
        matrix = unit_fgn + ratio * second_difference
        _, logdet = np.linalg.slogdet(matrix)
        quadratic = float(row @ np.linalg.solve(matrix, row))
        return logdet + n * math.log(quadratic / n)

    fine = np.concatenate(([0.0], np.geomspace(1e-5, 1.0, 2001)))
    for i, row in enumerate(increments):
        on_grid = min(objective(row, r) for r in joint.RATIOS)
        finest = min(objective(row, r) for r in fine)
        profile = out["joint"][i, 0]
        # Refinement may only improve on the grid, and only by interpolation error.
        assert profile <= on_grid + 1e-9, (i, profile, on_grid)
        assert abs(profile - finest) < 0.02, (i, profile, finest)
        oracle_matrix = toeplitz(fgn_covariance(n, hurst, sigma))
        _, logdet = np.linalg.slogdet(oracle_matrix)
        dense_oracle = logdet + float(row @ np.linalg.solve(oracle_matrix, row))
        assert abs(out["oracle"][i, 0] - dense_oracle) < 1e-8, (i, out["oracle"][i, 0], dense_oracle)
    print("joint profile and oracle, dense      OK")


def test_minimisation_over_ratio_is_exact_for_a_parabola() -> None:
    """An objective exactly quadratic in log r is minimised exactly, and r = 0 is kept."""
    log_r = np.log(joint.RATIOS[1:])
    centre = log_r[17] + 0.3 * (log_r[1] - log_r[0])
    objective = np.empty((2, joint.RATIOS.size))
    objective[0, 1:] = 5.0 + (log_r - centre) ** 2
    objective[0, 0] = 1e3  # r = 0 far worse
    objective[1, 1:] = 5.0 + (log_r - centre) ** 2
    objective[1, 0] = 0.0  # r = 0 best: the boundary estimate
    quadratic = np.exp(np.tile(np.r_[0.0, 0.1 * log_r], (2, 1)))  # log q linear in log r
    best = joint.minimise_over_ratio(objective, quadratic, n=10)
    assert abs(best["value"][0] - 5.0) < 1e-12, best["value"][0]
    assert abs(math.log(best["ratio"][0]) - centre) < 1e-12, (best["ratio"][0], math.exp(centre))
    assert abs(math.log(best["amplitude"][0] * 10) - 0.1 * centre) < 1e-12
    assert best["ratio"][1] == 0.0 and best["value"][1] == 0.0
    print("minimum over r, parabola and boundary OK")


class _ConstantWaits:
    """Stands in for a Generator whose Pareto draws are all equal to ``value``."""

    def __init__(self, value: float) -> None:
        self.value = value

    def pareto(self, alpha: float, size: tuple[int, int]) -> np.ndarray:
        return np.full(size, self.value)


def test_renewal_counts_on_constant_waits() -> None:
    for excess in (0.0, 0.5, 1.5, 2.25):
        wait = 1.0 + excess
        sums = ctrw.renewal_count_sums(200, 7, _ConstantWaits(excess), 0.7, block=8)
        expected = 7 * np.floor(np.arange(201) / wait + 1e-12)
        assert np.array_equal(sums, expected.astype(np.int64)), (excess, sums[:12], expected[:12])
    print("renewal counts, constant waits       OK")


def test_renewal_counts_agree_with_the_generator() -> None:
    """Same waiting law as ``ctrw_paths``: E[n(t)] equals its ensemble MSD (unit jumps)."""
    n, count, alpha = 64, 4000, 0.7
    counts = ctrw.renewal_count_sums(n, count, np.random.default_rng(1), alpha)[n] / count
    msd = float(np.mean(ctrw_paths(n, count, np.random.default_rng(2), alpha)[:, n] ** 2))
    assert abs(counts - msd) / counts < 0.1, (counts, msd)
    print(f"renewal counts vs generator          OK ({counts:.2f} against {msd:.2f})")


def test_series_coefficients_quoted_in_the_text() -> None:
    for alpha in (0.5, 0.7, 0.85):
        terms = ctrw.series_terms(alpha)
        leading = 1.0 / (math.gamma(1.0 - alpha) * math.gamma(1.0 + alpha))
        assert terms[0]["exponent"] == alpha and abs(terms[0]["coefficient"] - leading) < 1e-14
    # alpha = 1/2: the second term is the constant 1/pi; three terms at 0.70; six at 0.85.
    half = ctrw.series_terms(0.5)
    assert len(half) == 2 and half[1]["exponent"] == 0.0
    assert abs(half[1]["coefficient"] - 1.0 / math.pi) < 1e-14
    assert len(ctrw.series_terms(0.7)) == 3
    assert len(ctrw.series_terms(0.85)) == 6
    print("series coefficients                  OK")


known = _script("joint_noise_known_sigma")


def test_known_noise_profile_matches_dense_minimisation() -> None:
    """Known sigma_loc, amplitude profiled: grid and parabola against a dense 1-D minimisation."""
    from scipy.linalg import toeplitz
    from scipy.optimize import minimize_scalar

    n, hurst = 48, 0.35
    for sigma in (0.0, 0.2):
        rng = np.random.default_rng(20261213)
        paths = fbm_paths(n, 6, rng, 0.7) + sigma * rng.normal(size=(6, n + 1))
        increments = np.diff(paths, axis=1)
        out = known.known_noise_objective(increments, sigma, np.array([hurst]))
        unit_fgn = toeplitz(fgn_covariance(n, hurst, 0.0))
        second_difference = toeplitz(np.r_[2.0, -1.0, np.zeros(n - 2)])
        for i, row in enumerate(increments):

            def neg2loglik(log_s2: float, row: np.ndarray = row) -> float:
                matrix = math.exp(log_s2) * unit_fgn + sigma ** 2 * second_difference
                _, logdet = np.linalg.slogdet(matrix)
                return logdet + float(row @ np.linalg.solve(matrix, row))

            best = minimize_scalar(neg2loglik, bounds=(math.log(0.05), math.log(20.0)),
                                   method="bounded", options={"xatol": 1e-10})
            # With sigma_loc = 0 the profile is analytic, s^2 = q / T, and is written,
            # like the joint profile of joint_noise_mle.py, without the constant T.
            profile = out["known"][i, 0] + (n if sigma == 0.0 else 0.0)
            tolerance = 1e-8 if sigma == 0.0 else 0.02
            assert abs(profile - best.fun) < tolerance, (sigma, i, profile, best.fun)
            if sigma == 0.0:
                continue
            # The profile minimum must lie inside the amplitude grid for this design.
            assert out["edge"][i, 0] == 0.0, (i, math.exp(best.x))
    print("known-noise profile, dense           OK")


def test_ageing_ratio_marks_immobile_windows() -> None:
    """The exclusion rule of Sec. S4.2: an immobile later window gives a zero ratio,
    an immobile initial window a finite ratio of order 1e300."""
    from mkoif.trajectories.select import diagnostics

    n = 256
    base = np.cumsum(np.random.default_rng(7).normal(size=n + 1))[None, :]
    later = base.copy()
    later[:, n // 4: 3 * n // 8 + 1] = later[:, n // 4]
    initial = base.copy()
    initial[:, : n // 8 + 1] = initial[:, 0]
    assert diagnostics(later)["ageing"] == 0.0
    assert diagnostics(initial)["ageing"] > 1e200
    assert 0.0 < diagnostics(base)["ageing"] < 1e200
    print("ageing ratio and immobile windows    OK")


if __name__ == "__main__":
    test_vectorised_durbin_levinson_matches_dense()
    test_profile_over_noise_ratio_matches_dense_likelihood()
    test_minimisation_over_ratio_is_exact_for_a_parabola()
    test_renewal_counts_on_constant_waits()
    test_renewal_counts_agree_with_the_generator()
    test_series_coefficients_quoted_in_the_text()
    test_known_noise_profile_matches_dense_minimisation()
    test_ageing_ratio_marks_immobile_windows()
    print("all revision-analysis tests passed")
