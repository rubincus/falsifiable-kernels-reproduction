"""OLS / oracle-GLS / exact-likelihood estimator battery (manuscript Sec. 7).

    python scripts/run_estimator_battery.py
    python scripts/run_estimator_battery.py --tables   # from the stored results

Writes ``results/estimator_battery.json`` and the generated macros and table in
``paper/sections/``.  Run after ``scripts/run_trajectory_study.py``.  With
``--tables`` nothing is simulated: the macros and tables are rewritten from the
stored ``results/estimator_battery.json``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import load_json  # noqa: E402
from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.trajectories.battery import main as run_battery  # noqa: E402
from mkoif.trajectories.battery import write_tex  # noqa: E402

if __name__ == "__main__":
    ensure_output_dirs()
    if "--tables" in sys.argv[1:]:
        write_tex(load_json("estimator_battery.json"))
        print("wrote numbers_battery.tex and the battery tables from the stored results")
    else:
        run_battery()
