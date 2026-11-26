"""Reproduce the trajectory-domain results and the six manuscript figures.

    python scripts/run_trajectory_study.py

Writes ``results/degeneracy.json``, ``results/identifiability.json``,
``results/robustness_sweep.json``, ``results/dd_refinement.json``,
``results/environment.json``, the six figures in ``paper/figures/`` and the
generated macros in ``paper/sections/numbers.tex``.

The numerical experiments are methodological illustrations; they are not
measurements of a physical system.  This is the Version 5 ``src/reproduce.py``
with its ``main()`` lifted out of the module -- the numerics are unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, save_json  # noqa: E402
from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.style import setup_style  # noqa: E402
from mkoif.trajectories.config import SEED  # noqa: E402
from mkoif.trajectories.figures import (  # noqa: E402
    figure_degeneracy,
    figure_identifiability,
    figure_mkoif,
    figure_protocol,
    figure_signature_matrix,
    figure_taxonomy,
)
from mkoif.trajectories.studies import (  # noqa: E402
    dd_central_convergence,
    dd_refinement_study,
    degeneracy_study,
    identifiability_study,
    robustness_sweep,
    write_numbers,
)


def macros_from_stored_results() -> int:
    """Rewrite numbers.tex from the stored JSON results, without simulating.

    Used when only a quantity read at macro time has changed -- the reference
    audit, for instance -- so the 15-minute study need not be repeated.
    """
    from mkoif.io import load_json

    write_numbers(
        load_json("degeneracy.json"),
        load_json("identifiability.json"),
        load_json("robustness_sweep.json"),
        load_json("dd_refinement.json"),
        load_json("dd_central_convergence.json"),
    )
    print("wrote paper/sections/numbers.tex from the stored results")
    return 0


def main() -> int:
    if "--macros" in sys.argv[1:]:
        return macros_from_stored_results()
    ensure_output_dirs()
    setup_style()
    # Independent, reproducible streams per experiment (SeedSequence spawning
    # replaces the former single shared stream).
    root_ss = np.random.SeedSequence(SEED)
    ss_deg, ss_ident = root_ss.spawn(2)
    deg = degeneracy_study(np.random.default_rng(ss_deg))
    ident = identifiability_study(np.random.default_rng(ss_ident))
    sweep = robustness_sweep()
    ddref = dd_refinement_study()
    ddcentral = dd_central_convergence()
    figure_mkoif()
    figure_taxonomy()
    figure_degeneracy(deg)
    figure_signature_matrix()
    figure_identifiability(ident)
    figure_protocol()
    write_numbers(deg, ident, sweep, ddref, ddcentral)
    save_json("environment.json", environment_record(seed=SEED))
    print("Reproduced results, figures and paper/sections/numbers.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
