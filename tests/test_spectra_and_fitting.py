"""A5 admissibility diagnostics and the springpot estimator.

Run:  python tests/test_spectra_and_fitting.py   (or pytest)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.viscoelastic import synthetic as syn  # noqa: E402
from mkoif.viscoelastic.data import log_spaced_omega, master_curve_from_model  # noqa: E402
from mkoif.viscoelastic.fitting import (  # noqa: E402
    fit_magnitude_power_law,
    fit_springpot,
    fit_two_s2p1d,
    profile_alpha,
)
from mkoif.viscoelastic.models import PronySeries, Springpot  # noqa: E402
from mkoif.viscoelastic.spectra import (  # noqa: E402
    complete_monotonicity_report,
    default_tau_grid,
    fit_k_modes,
    fit_spectrum,
    passivity_report,
)


def _curve(model, decades=4.0, per_decade=10, centre=10.0, seed=None):
    omega = log_spaced_omega(decades, per_decade, centre)
    curve = master_curve_from_model(model, omega, rel_sigma=0.02)
    return curve if seed is None else curve.with_noise(np.random.default_rng(seed))


def test_nnls_is_non_negative_and_fits() -> None:
    curve = _curve(syn.REFERENCE_BINDER)
    fit = fit_spectrum(curve, default_tau_grid(curve), constrained=True)
    assert fit.prony.is_admissible
    assert np.all(fit.prony.g >= 0.0)
    relative = np.abs(fit.prony.gstar(curve.omega) / curve.magnitude) - 1.0
    assert np.max(np.abs(relative)) < 0.05, np.max(np.abs(relative))
    print("NNLS spectrum non-negative       OK")


def test_more_modes_never_fit_worse() -> None:
    curve = _curve(syn.REFERENCE_SPRINGPOT, seed=1)
    previous = math.inf
    for k in (2, 3, 4, 5):
        fit = fit_k_modes(curve, k, free_tau=True, rng=np.random.default_rng(k))
        assert fit.chi_square <= previous * 1.05, (k, fit.chi_square, previous)
        previous = fit.chi_square
    fixed = fit_k_modes(curve, 5, free_tau=False)
    free = fit_k_modes(curve, 5, free_tau=True, rng=np.random.default_rng(0))
    assert free.chi_square <= fixed.chi_square, (free.chi_square, fixed.chi_square)
    assert free.n_parameters > fixed.n_parameters
    print("free tau beats fixed tau         OK")


def test_complete_monotonicity_detects_negative_weight() -> None:
    t = np.geomspace(1e-3, 1e2, 60)
    good = PronySeries(g=np.array([1e6, 3e5, 2e5]), tau=np.array([1e-2, 1.0, 30.0]))
    bad = PronySeries(g=np.array([1e6, -3e5, 2e5]), tau=np.array([1e-2, 1.0, 30.0]))
    assert not complete_monotonicity_report(good.relaxation, t)["violated"]
    assert complete_monotonicity_report(bad.relaxation, t)["violated"]
    print("complete monotonicity check      OK")


def test_instrument_inertia_breaks_admissibility() -> None:
    clean = _curve(syn.REFERENCE_BINDER, decades=3.0, centre=100.0)
    assert passivity_report(clean)["passive"]
    assert fit_spectrum(clean, default_tau_grid(clean), constrained=False).prony.is_admissible
    contaminated = syn.with_instrument_inertia(clean, fraction_at_max=0.4)
    unconstrained = fit_spectrum(contaminated, default_tau_grid(contaminated), constrained=False)
    assert not unconstrained.prony.is_admissible
    assert unconstrained.prony.negative_weight_fraction > 0.05
    assert not passivity_report(contaminated)["passive"]
    print("A5 violation is detectable       OK")


def test_springpot_recovery_and_pivot() -> None:
    truth = Springpot(V=1e5, alpha=0.6)
    exact = _curve(truth)
    fit = fit_springpot(exact)
    assert abs(fit.alpha - 0.6) < 1e-6, fit.alpha
    assert abs(math.exp(fit.log_magnitude_ref) / truth.magnitude_at(fit.omega_ref) - 1.0) < 1e-6
    assert abs(fit.log_quasi_modulus - math.log(truth.V)) < 1e-6
    # The pivot frequency that decorrelates lies inside the measured band, and
    # re-expressing the fit there really does zero the correlation.
    pivot = fit.decorrelating_omega_ref
    assert exact.omega[0] < pivot < exact.omega[-1], pivot
    assert abs(fit.at_reference(pivot).correlation_pivot) < 1e-9
    assert abs(fit.correlation_conventional) > 0.3
    print(f"springpot recovery and pivot     OK (w* = {pivot:.2f} rad/s)")


def test_reported_uncertainty_matches_spread() -> None:
    truth = Springpot(V=1e5, alpha=0.6)
    exact = _curve(truth)
    rng = np.random.default_rng(4)
    estimates = np.array([fit_springpot(exact.with_noise(rng)).alpha for _ in range(200)])
    reported = fit_springpot(exact.with_noise(np.random.default_rng(9))).sd_alpha
    empirical = float(np.std(estimates, ddof=1))
    assert abs(float(np.mean(estimates)) - 0.6) < 4 * empirical / math.sqrt(200)
    assert 0.75 < reported / empirical < 1.35, (reported, empirical)
    print(f"uncertainty honesty              OK (reported/empirical {reported/empirical:.2f})")


def test_profile_matches_curvature() -> None:
    curve = _curve(Springpot(V=1e5, alpha=0.6), seed=11)
    fit = fit_springpot(curve)
    profile = profile_alpha(curve)
    assert abs(profile["alpha_hat"] - fit.alpha) < 5e-4
    assert 0.7 < profile["half_width"] / fit.sd_alpha < 1.4, profile["half_width"] / fit.sd_alpha
    print("profile vs curvature interval    OK")


def test_magnitude_only_fit_ignores_phase() -> None:
    curve = _curve(Springpot(V=1e5, alpha=0.6))
    assert abs(fit_magnitude_power_law(curve).alpha - 0.6) < 1e-6
    print("magnitude-only exponent          OK")


def test_two_s2p1d_round_trip() -> None:
    truth = syn.REFERENCE_BINDER
    curve = _curve(truth, decades=6.0)
    fit = fit_two_s2p1d(curve, rng=np.random.default_rng(0))
    assert fit.reduced_chi_square < 1e-6, fit.reduced_chi_square
    for name, recovered, expected in (
        ("k", fit.model.k, truth.k),
        ("h", fit.model.h, truth.h),
        ("delta", fit.model.delta, truth.delta),
        ("tau", fit.model.tau, truth.tau),
        ("beta", fit.model.beta, truth.beta),
    ):
        assert abs(recovered / expected - 1.0) < 0.05, (name, recovered, expected)
    print("2S2P1D noiseless round trip      OK")


if __name__ == "__main__":
    test_nnls_is_non_negative_and_fits()
    test_more_modes_never_fit_worse()
    test_complete_monotonicity_detects_negative_weight()
    test_instrument_inertia_breaks_admissibility()
    test_springpot_recovery_and_pivot()
    test_reported_uncertainty_matches_spread()
    test_profile_matches_curvature()
    test_magnitude_only_fit_ignores_phase()
    test_two_s2p1d_round_trip()
    print("all spectrum and fitting tests passed")
