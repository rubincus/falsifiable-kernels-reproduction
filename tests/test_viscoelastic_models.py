"""Closed-form identities of the viscoelastic operators.

Every assertion here has an analytic right-hand side: the springpot's three
representations must agree, its relaxation spectrum must Laplace-transform back
to the power law, 2S2P1D must reach its declared limits, and a Prony series must
be self-consistent between the frequency and time domains.

Run:  python tests/test_viscoelastic_models.py   (or pytest)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.viscoelastic.models import (  # noqa: E402
    FractionalMaxwell,
    ParallelSum,
    PronySeries,
    Springpot,
    TwoS2P1D,
    design_matrix,
)

OMEGA = np.geomspace(1e-3, 1e3, 25)


def test_springpot_phase_and_slope() -> None:
    for alpha in (0.2, 0.5, 0.85):
        model = Springpot(V=1e5, alpha=alpha)
        assert np.allclose(model.phase_deg(OMEGA), 90.0 * alpha, atol=1e-9)
        assert np.allclose(model.local_slope(OMEGA), alpha, atol=1e-6)
        assert abs(model.magnitude_at(7.0) - 1e5 * 7.0**alpha) < 1e-6
    print("springpot phase and slope        OK")


def test_springpot_time_domain() -> None:
    model = Springpot(V=1e5, alpha=0.6)
    t = np.geomspace(1e-3, 1e2, 20)
    # G(t) J(t) = sin(pi a)/(pi a (1-a) ... ) -- use the defining Gamma identity
    assert np.allclose(model.relaxation(t), 1e5 * t**-0.6 / math.gamma(0.4), rtol=1e-12)
    assert np.allclose(model.creep(t), t**0.6 / (1e5 * math.gamma(1.6)), rtol=1e-12)
    # The Volterra identity in closed form: G(t) * J(t) = 1 / Gamma(1+a)Gamma(1-a)
    product = model.relaxation(t) * model.creep(t)
    assert np.allclose(product, 1.0 / (math.gamma(1.6) * math.gamma(0.4)), rtol=1e-12)
    print("springpot G(t), J(t)             OK")


def test_springpot_spectrum_transforms_back() -> None:
    """int rho(l) exp(-l t) dl must reproduce G(t) = V t^-a / Gamma(1-a)."""
    model = Springpot(V=1e5, alpha=0.6)
    for t in (1e-2, 1.0, 10.0):
        lam = np.geomspace(1e-8 / t, 1e8 / t, 400001)
        integral = float(np.trapezoid(model.spectrum(lam) * np.exp(-lam * t), lam))
        assert abs(integral / model.relaxation(np.array([t]))[0] - 1.0) < 2e-3, t
    print("springpot relaxation spectrum    OK")


def test_springpot_pivot_roundtrip() -> None:
    model = Springpot(V=3.3e4, alpha=0.42)
    omega_ref = 12.0
    rebuilt = Springpot.from_pivot(model.alpha, math.log(model.magnitude_at(omega_ref)), omega_ref)
    assert abs(rebuilt.V / model.V - 1.0) < 1e-12
    shifted = model.shifted(1.5)
    assert np.allclose(shifted.gstar(OMEGA), model.gstar(OMEGA * 10.0**1.5), rtol=1e-12)
    print("springpot pivot and TTS shift    OK")


def test_two_s2p1d_limits() -> None:
    model = TwoS2P1D(g_glassy=1e9, k=0.175, h=0.55, delta=2.0, tau=1e-3, beta=200.0)
    # The glassy plateau is approached as (w tau)^-k, i.e. very slowly for a
    # binder-like k = 0.175: at w tau = 1e9 the model is still 5 % below G_g.
    approach = np.abs(model.gstar(np.array([1e12, 1e15, 1e18])))
    assert np.all(np.diff(approach) > 0.0), approach
    assert abs(approach[-1] / 1e9 - 1.0) < 1e-2, approach[-1]
    assert abs(approach[0] / 1e9 - 1.0) < 6e-2, approach[0]
    low = model.gstar(np.array([1e-10]))[0]
    # Newtonian limit: G* -> i w eta with eta = G_g beta tau
    assert abs(low.imag / (1e-10 * model.newtonian_viscosity) - 1.0) < 1e-3, low
    assert abs(low.real) < abs(low.imag)
    assert np.all(model.local_slope(OMEGA) > 0.0)
    assert np.all((model.phase_deg(OMEGA) > 0.0) & (model.phase_deg(OMEGA) < 90.0))
    shifted = model.shifted(-2.0)
    assert np.allclose(shifted.gstar(OMEGA), model.gstar(OMEGA * 10.0**-2.0), rtol=1e-12)
    print("2S2P1D limits and TTS shift      OK")


def test_prony_consistency() -> None:
    prony = PronySeries(g=np.array([1e6, 3e5]), tau=np.array([1e-2, 3.0]), g_equilibrium=1e3)
    assert prony.is_admissible
    assert prony.negative_weight_fraction == 0.0
    # G(0) equals the sum of the weights, G(inf) the equilibrium modulus.
    assert abs(float(prony.relaxation(np.array([0.0]))[0]) - (1e3 + 1.3e6)) < 1e-6
    assert abs(float(prony.relaxation(np.array([1e6]))[0]) - 1e3) < 1e-6
    # High-frequency limit of G* is the same glassy modulus.
    assert abs(prony.gstar(np.array([1e9]))[0].real / (1e3 + 1.3e6) - 1.0) < 1e-6
    # Analytic derivative against a central difference.
    t = np.geomspace(1e-3, 10.0, 15)
    numeric = (prony.relaxation(t * 1.0001) - prony.relaxation(t * 0.9999)) / (0.0002 * t)
    assert np.allclose(prony.relaxation_derivative(t), numeric, rtol=1e-4)
    bad = PronySeries(g=np.array([1e6, -3e5]), tau=np.array([1e-2, 3.0]))
    assert not bad.is_admissible
    assert abs(bad.negative_weight_fraction - 3e5 / 1.3e6) < 1e-12
    print("Prony series consistency         OK")


def test_design_matrix_matches_gstar() -> None:
    tau = np.array([1e-2, 1.0, 50.0])
    weights = np.array([2e5, 7e4, 1e4])
    matrix = design_matrix(OMEGA, tau)
    stacked = matrix @ weights
    exact = PronySeries(g=weights, tau=tau).gstar(OMEGA)
    assert np.allclose(stacked[: OMEGA.size], exact.real, rtol=1e-12)
    assert np.allclose(stacked[OMEGA.size :], exact.imag, rtol=1e-12)
    print("design matrix vs G*              OK")


def test_fractional_maxwell_and_parallel_sum() -> None:
    model = FractionalMaxwell(V1=1e6, alpha=0.9, V2=1e5, beta=0.3)
    # Series combination: the softer element dominates at low frequency.
    assert model.local_slope(np.array([1e-6]))[0] > model.local_slope(np.array([1e6]))[0]
    total = ParallelSum((Springpot(V=1e5, alpha=0.6), Springpot(V=2e5, alpha=0.2)))
    expected = Springpot(V=1e5, alpha=0.6).gstar(OMEGA) + Springpot(V=2e5, alpha=0.2).gstar(OMEGA)
    assert np.allclose(total.gstar(OMEGA), expected, rtol=1e-12)
    print("fractional Maxwell, parallel sum OK")


if __name__ == "__main__":
    test_springpot_phase_and_slope()
    test_springpot_time_domain()
    test_springpot_spectrum_transforms_back()
    test_springpot_pivot_roundtrip()
    test_two_s2p1d_limits()
    test_prony_consistency()
    test_design_matrix_matches_gstar()
    test_fractional_maxwell_and_parallel_sum()
    print("all viscoelastic model tests passed")
