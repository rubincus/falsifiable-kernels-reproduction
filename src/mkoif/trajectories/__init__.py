"""Single-particle-tracking domain: generators, observables, studies, figures.

The manuscript's Sections 5--8 in code form, unchanged from Version 5 of the
package apart from being split into modules:

``config``      the fixed constants of the published numerical protocol
``generators``  fGn/fBm, CTRW, SBM and diffusing-diffusivity path simulators
``studies``     degeneracy, robustness sweep, identifiability, dt refinement
``select``      the MKOIF-Select discrimination, screening grid and OOD test
``battery``     OLS / oracle-GLS / exact-likelihood estimator comparison
``figures``     the six manuscript figures
"""

from __future__ import annotations

from .config import ALPHA, HURST, N_STEP, N_TRAJ, SEED
from .generators import (
    ctrw_paths,
    diffusing_diffusivity_paths,
    fbm_paths,
    fgn_batch,
    sbm_paths,
    slope,
    tamsd,
)

__all__ = [
    "ALPHA",
    "HURST",
    "SEED",
    "N_TRAJ",
    "N_STEP",
    "fgn_batch",
    "fbm_paths",
    "ctrw_paths",
    "sbm_paths",
    "diffusing_diffusivity_paths",
    "slope",
    "tamsd",
]
