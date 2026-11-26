"""Redraw the trajectory-domain figures from the stored results.

    python scripts/make_trajectory_figures.py

Reads ``results/degeneracy.json`` and ``results/identifiability.json`` -- the
payloads that ``scripts/run_trajectory_study.py`` passes to the plotting
functions -- and rewrites ``paper/figures/fig03_degeneracy.pdf`` and
``paper/figures/fig05_identifiability.pdf``.  It also redraws the four
schematic figures, which need no data: the MKOIF chain (fig01), the operator
taxonomy (fig02), the signature matrix (fig04, which also rewrites
``results/signature_matrix.json``, the machine-readable form of the same
matrix) and the protocol (fig06).  Nothing is simulated and no number
changes: use it after a change of figure layout or wording, and
``run_trajectory_study.py`` after a change of numerics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.style import setup_style  # noqa: E402
from mkoif.trajectories.figures import (  # noqa: E402
    figure_degeneracy,
    figure_identifiability,
    figure_mkoif,
    figure_protocol,
    figure_signature_matrix,
    figure_taxonomy,
)


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def main() -> int:
    ensure_output_dirs()
    setup_style()
    figure_mkoif()
    figure_taxonomy()
    figure_degeneracy(load("degeneracy.json"))
    figure_signature_matrix()
    figure_identifiability(load("identifiability.json"))
    figure_protocol()
    print(
        "Redrew fig01_mkoif, fig02_taxonomy, fig03_degeneracy, fig04_discriminant, "
        "fig05_identifiability and fig06_protocol"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
