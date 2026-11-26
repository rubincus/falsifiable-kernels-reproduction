"""Finite-lag and finite-record behaviour of the CTRW ergodicity-breaking parameter.

    python scripts/run_ctrw_eb_convergence.py

The degeneracy study evaluates EB at lag T/32 and finds a value well above the
Mittag-Leffler limit 2 Gamma(1+a)^2 / Gamma(1+2a) - 1, which holds for
lag/T -> 0 and T -> infinity.  This measures the approach to that limit with
the package's own CTRW generator and an independent seed: EB at lag T/32 and at
unit lag, for record lengths 4096 (the study's) to 65536.  About five seconds.
Writes ``results/ctrw_eb_convergence.json`` and
``paper/sections/numbers_ctrw_eb.tex``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, save_json, write_macros  # noqa: E402
from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.trajectories.config import ALPHA, N_STEP, N_TRAJ  # noqa: E402
from mkoif.trajectories.generators import ctrw_paths, tamsd  # noqa: E402

SEED = 20261123
LENGTHS = (N_STEP, 4 * N_STEP, 16 * N_STEP)
LONG_COUNT = 1000  # trajectories at the longest record, to bound memory and time
BOOTSTRAP = 200


def eb_at_lags(n_steps: int, count: int, rng: np.random.Generator, chunk: int = 250) -> dict:
    lags = np.array([1, n_steps // 32])
    values = []
    for start in range(0, count, chunk):
        paths = ctrw_paths(n_steps, min(chunk, count - start), rng, alpha=ALPHA)
        values.append(tamsd(paths, lags))
    ta = np.vstack(values)
    eb = ta.var(axis=0) / ta.mean(axis=0) ** 2
    boot = np.empty((BOOTSTRAP, lags.size))
    for index in range(BOOTSTRAP):
        sample = ta[rng.integers(0, ta.shape[0], ta.shape[0])]
        boot[index] = sample.var(axis=0) / sample.mean(axis=0) ** 2
    se = boot.std(axis=0)
    return {
        "n_steps": n_steps,
        "n_trajectories": count,
        "unit_lag": {"eb": float(eb[0]), "bootstrap_se": float(se[0])},
        "lag_t_over_32": {"lag": int(lags[1]), "eb": float(eb[1]), "bootstrap_se": float(se[1])},
    }


def main() -> int:
    ensure_output_dirs()
    rng = np.random.default_rng(SEED)
    limit = 2.0 * math.gamma(1 + ALPHA) ** 2 / math.gamma(1 + 2 * ALPHA) - 1.0
    rows = [
        eb_at_lags(n_steps, N_TRAJ if n_steps < LENGTHS[-1] else LONG_COUNT, rng)
        for n_steps in LENGTHS
    ]
    result = {
        "alpha": ALPHA,
        "mittag_leffler_limit": limit,
        "rows": rows,
        "environment": environment_record(seed=SEED),
    }
    save_json("ctrw_eb_convergence.json", result)
    first, last = rows[0], rows[-1]
    macros = {
        "DegEbConvSeed": str(SEED),
        "DegEbConvNTraj": str(first["n_trajectories"]),
        "DegEbConvNTrajLong": str(last["n_trajectories"]),
        "DegEbConvLongT": str(last["n_steps"]),
        "DegEbConvCentral": f"{first['lag_t_over_32']['eb']:.3f}",
        "DegEbConvCentralSe": f"{first['lag_t_over_32']['bootstrap_se']:.3f}",
        "DegEbConvUnitLag": f"{first['unit_lag']['eb']:.3f}",
        "DegEbConvLongCentral": f"{last['lag_t_over_32']['eb']:.3f}",
        "DegEbConvLongUnitLag": f"{last['unit_lag']['eb']:.3f}",
        "DegEbConvLongUnitLagSe": f"{last['unit_lag']['bootstrap_se']:.3f}",
    }
    path = write_macros("numbers_ctrw_eb.tex", macros, "scripts/run_ctrw_eb_convergence.py")
    for row in rows:
        print(
            f"T={row['n_steps']:6d} N={row['n_trajectories']}: EB(1) = {row['unit_lag']['eb']:.3f}, "
            f"EB(T/32) = {row['lag_t_over_32']['eb']:.3f}  (limit {limit:.3f})"
        )
    print(f"wrote results/ctrw_eb_convergence.json and {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
