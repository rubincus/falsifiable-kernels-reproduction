"""The reference material: published shape, declared scales, and why that is enough.

The dimensionless parameters of :data:`REFERENCE_BINDER` are taken from a
published fit to a real bitumen; its modulus and time scales are not.  That
split is only legitimate if nothing the case study reports depends on the
scales, which is what the first test here checks -- directly, on the quantities
the studies actually compute.

Run:  python tests/test_synthetic_reference.py   (or pytest)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.viscoelastic import synthetic as syn  # noqa: E402
from mkoif.viscoelastic.data import log_spaced_omega, master_curve_from_model  # noqa: E402
from mkoif.viscoelastic.fitting import chi_square, fit_springpot  # noqa: E402
from mkoif.viscoelastic.models import TwoS2P1D  # noqa: E402
from mkoif.viscoelastic.spectra import fit_k_modes  # noqa: E402

SHAPE = dict(
    k=syn.REFERENCE_BINDER.k,
    h=syn.REFERENCE_BINDER.h,
    delta=syn.REFERENCE_BINDER.delta,
    beta=syn.REFERENCE_BINDER.beta,
)


def _observables(model: TwoS2P1D) -> tuple[float, float, float]:
    """The three quantities the case study reports, on a band tied to the model."""
    omega = log_spaced_omega(3.0, 10, 1.0 / model.tau)
    exact = master_curve_from_model(model, omega, rel_sigma=0.02)
    springpot = fit_springpot(exact)
    k_mode = fit_k_modes(exact, 4, free_tau=True, rng=np.random.default_rng(0), n_starts=3)
    return (
        chi_square(exact, springpot.model) / (2 * exact.size),
        float(np.sqrt(k_mode.chi_square / (2 * exact.size))),
        float(springpot.alpha),
    )


def test_results_are_invariant_to_the_declared_scales() -> None:
    reference = _observables(TwoS2P1D(g_glassy=1.0e9, tau=1.0e-3, **SHAPE))
    for g_glassy, tau in ((2.4e9, 1.0e-3), (1.0e9, 1.0e-1), (5.0e8, 1.0e-5)):
        other = _observables(TwoS2P1D(g_glassy=g_glassy, tau=tau, **SHAPE))
        for left, right in zip(reference, other):
            assert abs(left - right) < 1e-9 * max(abs(left), 1.0), (g_glassy, tau, left, right)
    print("conclusions invariant to modulus and time scale   OK")


def test_published_shape_is_in_range_and_ordered() -> None:
    binder = syn.REFERENCE_BINDER
    assert 0.0 < binder.k < binder.h < 1.0
    # Published binder fits put k in roughly 0.15-0.35 and h in 0.45-0.65; a
    # value outside that would mean the extraction picked up the wrong column.
    assert 0.15 <= binder.k <= 0.35, binder.k
    assert 0.45 <= binder.h <= 0.65, binder.h
    assert binder.delta > 0 and binder.beta > 0
    assert binder.g_equilibrium == 0.0  # binder, not mixture: no static modulus
    print(f"published shape k={binder.k}, h={binder.h}, delta={binder.delta}, beta={binder.beta}  OK")


def test_binder_is_a_confounder_not_a_power_law() -> None:
    """The reference material must still be locally power-law and globally not."""
    omega = log_spaced_omega(6.0, 10, 1.0 / syn.REFERENCE_BINDER.tau)
    slope = syn.REFERENCE_BINDER.local_slope(omega)
    assert slope.max() - slope.min() > 0.3, slope
    assert np.all(np.diff(slope) < 0.0), "local slope must fall monotonically with frequency"
    phase = syn.REFERENCE_BINDER.phase_deg(omega)
    assert np.all((phase > 0.0) & (phase < 90.0))
    print(f"binder local slope runs {slope.max():.2f} -> {slope.min():.2f}   OK")


def test_ageing_moves_the_exponents_down() -> None:
    fresh, aged = syn.REFERENCE_BINDER, syn.AGED_BINDER
    assert aged.k < fresh.k and aged.h < fresh.h
    assert aged.tau > fresh.tau
    print("ageing state is more elastic and slower           OK")


if __name__ == "__main__":
    test_results_are_invariant_to_the_declared_scales()
    test_published_shape_is_in_range_and_ordered()
    test_binder_is_a_confounder_not_a_power_law()
    test_ageing_moves_the_exponents_down()
    print("all synthetic-reference tests passed")
