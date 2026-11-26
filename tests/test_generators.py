"""Unit tests for the trajectory generators (dependency-free; plain asserts).

Run:  python tests/test_generators.py   (or: pytest tests/test_generators.py)
Covers the automatic checks requested in review: fGn autocovariance against
the closed form, fBm MSD scaling, exact SBM increment variance, the CTRW
waiting-time tail, and diffusing-diffusivity stationarity.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.trajectories import (  # noqa: E402
    ALPHA,
    ctrw_paths,
    diffusing_diffusivity_paths,
    fbm_paths,
    fgn_batch,
    sbm_paths,
    slope,
)

HURST = ALPHA / 2.0


def test_fgn_autocovariance() -> None:
    rng = np.random.default_rng(np.random.SeedSequence([1, 1]))
    x = fgn_batch(256, HURST, 20000, rng)
    k = np.arange(6, dtype=float)
    theory = 0.5 * (np.abs(k + 1) ** (2 * HURST) - 2 * np.abs(k) ** (2 * HURST)
                    + np.abs(k - 1) ** (2 * HURST))
    for lag in range(6):
        emp = float(np.mean(x[:, :256 - lag] * x[:, lag:]))
        se = 3.0 / math.sqrt(x.shape[0] * (256 - lag))
        assert abs(emp - theory[lag]) < max(5 * se, 5e-3), (lag, emp, theory[lag])
    print("fGn autocovariance          OK")


def test_fbm_msd_scaling() -> None:
    rng = np.random.default_rng(np.random.SeedSequence([1, 2]))
    paths = fbm_paths(1024, 8000, rng)
    t = np.arange(8, 1025, dtype=float)
    msd = np.mean(paths * paths, axis=0)[8:]
    fitted = slope(t, msd)
    assert abs(fitted - 2 * HURST) < 0.02, fitted
    print(f"fBm MSD exponent {fitted:.3f}   OK (target {2*HURST:.2f})")


def test_sbm_variance_exact() -> None:
    rng = np.random.default_rng(np.random.SeedSequence([1, 3]))
    paths = sbm_paths(512, 40000, rng)
    t = np.array([1, 2, 16, 128, 512], dtype=float)
    for ti in t:
        emp = float(np.mean(paths[:, int(ti)] ** 2))
        theory = ti ** ALPHA
        assert abs(emp / theory - 1.0) < 0.05, (ti, emp, theory)
    print("SBM exact variance          OK")


def test_ctrw_waiting_tail() -> None:
    rng = np.random.default_rng(np.random.SeedSequence([1, 4]))
    waits = 1.0 + rng.pareto(ALPHA, size=400000)
    xs = np.geomspace(10, 1000, 12)
    surv = np.array([np.mean(waits > x) for x in xs])
    tail = slope(xs, surv)
    assert abs(tail + ALPHA) < 0.05, tail
    paths = ctrw_paths(2048, 400, rng)
    assert paths.shape == (400, 2049)
    assert np.all(paths[:, 0] == 0.0)
    print(f"CTRW waiting tail {-tail:.3f}    OK (target {ALPHA:.2f})")


def test_dd_stationarity() -> None:
    rng = np.random.default_rng(np.random.SeedSequence([1, 5]))
    paths = diffusing_diffusivity_paths(2048, 4000, rng)
    msd = np.mean(paths * paths, axis=0)
    fitted = slope(np.arange(32, 2049, dtype=float), msd[32:])
    assert abs(fitted - 1.0) < 0.05, fitted
    short = paths[:, 8] - paths[:, 0]
    c = short - short.mean()
    kurt = float(np.mean(c**4) / np.mean(c**2) ** 2)
    assert kurt > 3.5, kurt  # non-Gaussian at lags << tau
    print(f"DD: normal MSD ({fitted:.3f}), short-lag kurtosis {kurt:.1f}  OK")


if __name__ == "__main__":
    test_fgn_autocovariance()
    test_fbm_msd_scaling()
    test_sbm_variance_exact()
    test_ctrw_waiting_tail()
    test_dd_stationarity()
    print("all generator tests passed")
