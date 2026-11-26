"""The G(t) -> J(t) solver, against the two closed forms and its own identity.

Falsifier 2 stands on this solver: if the interconversion were only approximate,
a failed creep prediction would be the numerics, not the material.  So it is
checked three ways -- the exact single-Maxwell compliance, the exact springpot
compliance through a dense Prony representation, and the defining Volterra
identity evaluated by independent quadrature.

Run:  python tests/test_interconversion.py   (or pytest)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.viscoelastic.interconversion import (  # noqa: E402
    creep_from_prony,
    volterra_identity_residual,
)
from mkoif.viscoelastic.models import PronySeries, Springpot  # noqa: E402
from mkoif.viscoelastic.spectra import dense_prony  # noqa: E402


def test_single_maxwell_exact() -> None:
    """G(t) = g exp(-t/tau)  =>  J(t) = 1/g + t/(g tau), exactly."""
    g, tau = 1e6, 1.0
    t = np.geomspace(1e-3, 1e2, 25)
    numerical = creep_from_prony(np.array([g]), np.array([tau]), t)
    exact = 1.0 / g + t / (g * tau)
    worst = float(np.max(np.abs(numerical / exact - 1.0)))
    assert worst < 5e-4, worst
    assert abs(creep_from_prony(np.array([g]), np.array([tau]), np.array([0.0]))[0] - 1.0 / g) < 1e-15
    print(f"single Maxwell J(t)        OK (max relative error {worst:.1e})")


def test_springpot_via_dense_prony() -> None:
    """A validated dense spectrum must reproduce J(t) = t^a / (V Gamma(1+a))."""
    model = Springpot(V=1e5, alpha=0.6)
    prony, magnitude_error = dense_prony(model, 1e-2, 1e2, modes_per_decade=6.0, pad_decades=5.0)
    assert magnitude_error < 1e-3, magnitude_error
    t = np.geomspace(1e-2, 1e1, 20)
    worst = float(np.max(np.abs(prony.creep(t) / model.creep(t) - 1.0)))
    assert worst < 5e-3, worst
    print(f"springpot J(t)             OK (max relative error {worst:.1e})")


def test_volterra_identity() -> None:
    """int_0^t G(t-s) J(s) ds = t, checked by independent dense quadrature."""
    prony = PronySeries(
        g=np.array([1e6, 3e5, 2e5]), tau=np.array([1e-2, 1.0, 30.0]), g_equilibrium=1e3
    )
    residual = volterra_identity_residual(prony, np.array([1e-2, 1.0, 100.0]))
    assert np.all(np.abs(residual) < 1e-3), residual
    print(f"Volterra identity          OK (max residual {np.max(np.abs(residual)):.1e})")


def test_stiff_spectrum_is_stable() -> None:
    """Ten decades of relaxation times must not destabilise the recursion."""
    tau = np.geomspace(1e-6, 1e4, 41)
    g = 1e5 * tau ** (-0.4)
    t = np.geomspace(1e-5, 1e3, 30)
    compliance = creep_from_prony(g, tau, t)
    assert np.all(np.isfinite(compliance))
    assert np.all(compliance > 0.0)
    assert np.all(np.diff(compliance) > 0.0), "creep compliance must increase"
    print("stiff spectrum             OK")


if __name__ == "__main__":
    test_single_maxwell_exact()
    test_springpot_via_dense_prony()
    test_volterra_identity()
    test_stiff_spectrum_is_stable()
    print("all interconversion tests passed")
