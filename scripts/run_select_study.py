"""MKOIF-Select discrimination, screening grid and out-of-catalogue stress test.

    python scripts/run_select_study.py
    python scripts/run_select_study.py --macros   # from the stored results

Writes ``results/select_study.json``, ``results/select_grid.json`` and the
generated macros and tables in ``paper/sections/``.  Run after
``scripts/run_trajectory_study.py``.  With ``--macros`` nothing is simulated:
the macros and tables are rewritten from the two stored result files.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import load_json  # noqa: E402
from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.trajectories.select import main as run_select  # noqa: E402
from mkoif.trajectories.select import write_tex  # noqa: E402

if __name__ == "__main__":
    ensure_output_dirs()
    if "--macros" in sys.argv[1:]:
        write_tex(load_json("select_study.json"), load_json("select_grid.json"))
        print("wrote numbers_select.tex and the selection tables from the stored results")
    else:
        run_select()
