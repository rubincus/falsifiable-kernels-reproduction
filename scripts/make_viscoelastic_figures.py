"""Draw the two case-study figures from the stored results.

    python scripts/make_viscoelastic_figures.py

Requires ``results/viscoelastic_degeneracy.json``,
``results/viscoelastic_identifiability.json``,
``results/viscoelastic_pipeline.json`` and the synthetic dataset.  Figures are
written to ``paper/figures/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import load_json  # noqa: E402
from mkoif.paths import SYNTHETIC_DATA, ensure_output_dirs  # noqa: E402
from mkoif.viscoelastic.data import CreepCurve, IsothermSet, MasterCurve  # noqa: E402
from mkoif.viscoelastic.figures import (  # noqa: E402
    figure_falsifiers,
    figure_identifiability,
    figure_operators,
)


def main() -> int:
    ensure_output_dirs()
    curve = MasterCurve.from_csv(SYNTHETIC_DATA / "binder_master_curve.csv")
    first = figure_identifiability(
        load_json("viscoelastic_degeneracy.json"),
        load_json("viscoelastic_identifiability.json"),
        curve,
    )
    second = figure_falsifiers(
        load_json("viscoelastic_pipeline.json"),
        curve,
        CreepCurve.from_csv(SYNTHETIC_DATA / "binder_creep.csv"),
        IsothermSet.from_directory(SYNTHETIC_DATA / "binder_isotherms"),
        IsothermSet.from_directory(SYNTHETIC_DATA / "modified_isotherms"),
        MasterCurve.from_csv(SYNTHETIC_DATA / "springpot_master_curve.csv"),
    )
    figures = [first, second]
    try:
        figures.append(
            figure_operators(
                load_json("viscoelastic_discrimination.json"),
                load_json("viscoelastic_robustness.json"),
            )
        )
    except FileNotFoundError as error:
        print(f"skipping the operator figure: {error}")
    for path in figures:
        print(f"wrote {Path(path).name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
