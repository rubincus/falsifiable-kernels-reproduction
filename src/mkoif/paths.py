"""Canonical locations of the repository artefacts.

Every study writes machine-readable output to ``results/``, vector figures to
``paper/figures/`` and generated LaTeX macros to ``paper/sections/``.  Set
``MKOIF_ROOT`` to redirect all of them (useful when the package is installed
outside its checkout, or when a CI job writes to a scratch directory).
"""

from __future__ import annotations

import os
from pathlib import Path

_ENV_ROOT = os.environ.get("MKOIF_ROOT")

ROOT = Path(_ENV_ROOT).resolve() if _ENV_ROOT else Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
SECTIONS = PAPER / "sections"
FIGURES = PAPER / "figures"
RESULTS = ROOT / "results"
DATA = ROOT / "data"
SYNTHETIC_DATA = DATA / "synthetic"


def ensure_output_dirs() -> None:
    """Create the output directories a study writes into."""
    for path in (RESULTS, FIGURES, SECTIONS, SYNTHETIC_DATA):
        path.mkdir(parents=True, exist_ok=True)


__all__ = [
    "ROOT",
    "PAPER",
    "SECTIONS",
    "FIGURES",
    "RESULTS",
    "DATA",
    "SYNTHETIC_DATA",
    "ensure_output_dirs",
]
