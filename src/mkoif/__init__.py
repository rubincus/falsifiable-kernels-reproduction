"""MKOIF: mechanism -> kernel -> operator -> identifiable observable -> falsifier.

Two application domains share one admissibility and identifiability protocol:

* :mod:`mkoif.trajectories` -- single-particle-tracking observables (TAMSD,
  ergodicity breaking, ageing, kurtosis) and the MKOIF-Select discrimination
  study.  This is the code base of the manuscript's Sections 5--8.
* :mod:`mkoif.viscoelastic` -- fractional viscoelasticity of bituminous
  binders: springpot / fractional Maxwell / 2S2P1D models, non-negative
  relaxation spectra (A5), bandwidth-resolved identifiability (A6) and three
  out-of-sample falsifiers.

Nothing here measures a physical system on its own; the synthetic studies are
methodological instruments, and the real-data entry points are explicit about
which file was analysed.
"""

from __future__ import annotations

__version__ = "6.0.0.dev0"

__all__ = ["__version__"]
