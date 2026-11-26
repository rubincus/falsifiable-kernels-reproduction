"""MKOIF-Select discrimination, screening grid and out-of-catalogue stress test.

    python scripts/run_select_study.py

Writes ``results/select_study.json``, ``results/select_grid.json`` and the
generated macros and tables in ``paper/sections/``.  Run after
``scripts/run_trajectory_study.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.trajectories.select import main as run_select  # noqa: E402

if __name__ == "__main__":
    ensure_output_dirs()
    run_select()
