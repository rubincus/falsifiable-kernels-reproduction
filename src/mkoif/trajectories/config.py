"""Fixed experimental constants of the trajectory-domain studies.

These values define the published numerical protocol (see
``docs/NUMERICAL_PROTOCOL.md``); changing one invalidates every stored result
that quotes it, which is why they live in one place.
"""

from __future__ import annotations

import numpy as np

SEED = 20260807
ALPHA = 0.70
HURST = ALPHA / 2.0
N_TRAJ = 2000
N_STEP = 4096
N_BATCH = 10
SWEEP_ALPHAS = (0.50, 0.70, 0.85)
SWEEP_SEEDS = tuple(20260807 + k for k in range(24))
N_SWEEP_TRAJ = 600
N_SWEEP_STEP = 2048
FIXED_LAGS = np.unique(np.geomspace(1, 51, 20).astype(int))
DD_SUBSTEPS = (1, 2, 4, 8)

__all__ = [
    "SEED",
    "ALPHA",
    "HURST",
    "N_TRAJ",
    "N_STEP",
    "N_BATCH",
    "SWEEP_ALPHAS",
    "SWEEP_SEEDS",
    "N_SWEEP_TRAJ",
    "N_SWEEP_STEP",
    "FIXED_LAGS",
    "DD_SUBSTEPS",
]
