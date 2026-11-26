"""Fractional viscoelasticity of bituminous binders: the deep case study.

The MKOIF chain instantiated:

    mechanism   broad relaxation spectrum from chemical polydispersity (SARA)
    kernel      G(t) measurable, power law over decades
    operator    Scott-Blair sigma = V d^a eps / dt^a; fractional Maxwell; 2S2P1D
    observable  G'(w), G''(w) and delta(w) over B decades
    falsifier   Kramers-Kronig/Booij-Thoone, creep interconversion, TTS collapse

Modules
-------
``models``           complex-modulus operators (springpot, 2S2P1D, Prony, ...)
``data``             master curves, creep curves, isotherm sets and their CSV I/O
``spectra``          non-negative spectrum fits and A5 admissibility diagnostics
``fitting``          springpot estimation in pivot coordinates, profile intervals
``interconversion``  exact G(t) <-> J(t) Volterra solver
``falsifiers``       the three out-of-sample tests plus the ageing direction test
``synthetic``        reproducible synthetic materials and instrument artefacts
``degeneracy``       Q1: bandwidth needed to reject a k-mode discrete spectrum
``identifiability``  Q2: sd(alpha) versus bandwidth, in pivot coordinates
``pipeline``         the end-to-end analysis of one real (or synthetic) material
"""

from __future__ import annotations

from .data import CreepCurve, IsothermSet, MasterCurve, master_curve_from_model
from .fitting import fit_magnitude_power_law, fit_springpot, profile_alpha
from .models import FractionalMaxwell, PronySeries, Springpot, TwoS2P1D

__all__ = [
    "MasterCurve",
    "CreepCurve",
    "IsothermSet",
    "master_curve_from_model",
    "Springpot",
    "FractionalMaxwell",
    "TwoS2P1D",
    "PronySeries",
    "fit_springpot",
    "fit_magnitude_power_law",
    "profile_alpha",
]
