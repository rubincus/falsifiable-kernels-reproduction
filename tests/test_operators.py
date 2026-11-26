"""The operator catalogue: limits, nesting, admissibility and self-recovery.

The discrimination study is only meaningful if each operator is what it claims
to be, if the fitter can recover each one from its own noiseless data, and if
none of them is excluded on admissibility grounds before the comparison starts.
All three are checked here.

Run:  python tests/test_operators.py   (or pytest)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.viscoelastic import synthetic as syn  # noqa: E402
from mkoif.viscoelastic.data import log_spaced_omega, master_curve_from_model  # noqa: E402
from mkoif.viscoelastic.models import HavriliakNegami, HuetSayegh, TwoS2P1D  # noqa: E402
from mkoif.viscoelastic.operators import CATALOGUE, BY_NAME, fit_operator  # noqa: E402
from mkoif.viscoelastic.spectra import (  # noqa: E402
    complete_monotonicity_report,
    dense_prony,
    passivity_report,
)

BINDER = syn.REFERENCE_BINDER
TRUTHS = {
    "springpot": syn.REFERENCE_SPRINGPOT,
    "havriliak_negami": HavriliakNegami(g_glassy=1e9, alpha=0.60, beta=0.45, tau=1e-3),
    "huet_sayegh": HuetSayegh(
        g_glassy=BINDER.g_glassy, k=BINDER.k, h=BINDER.h, delta=BINDER.delta, tau=BINDER.tau
    ),
    "2s2p1d": BINDER,
}
OMEGA = log_spaced_omega(6.0, 10, 1e3)


def test_huet_sayegh_is_2s2p1d_without_flow() -> None:
    """Nesting: 2S2P1D with a huge beta must converge to Huet-Sayegh."""
    hs = TRUTHS["huet_sayegh"]
    for beta in (1e4, 1e6, 1e8):
        nearly = TwoS2P1D(
            g_glassy=hs.g_glassy, k=hs.k, h=hs.h, delta=hs.delta, tau=hs.tau, beta=beta
        )
        relative = np.abs(nearly.gstar(OMEGA) / hs.gstar(OMEGA) - 1.0)
        assert relative.max() < 300.0 / beta, (beta, relative.max())
    # And they differ where the flow lives: the low-frequency end.
    low, high = np.array([1e-2]), np.array([1e6])
    assert abs(np.abs(BINDER.gstar(low) / hs.gstar(low))[0] - 1.0) > 0.5
    assert abs(np.abs(BINDER.gstar(high) / hs.gstar(high))[0] - 1.0) < 1e-3
    print("Huet-Sayegh nests inside 2S2P1D        OK")


def test_terminal_behaviour_separates_the_operators() -> None:
    """What actually distinguishes them: the zero-shear viscosity.

    With no equilibrium modulus all three moduli vanish as the frequency does,
    so the difference is not solid-versus-liquid but the *rate*.  Only 2S2P1D
    approaches the Newtonian slope of 1, giving a finite ``eta_0 = G_g beta
    tau``; Huet-Sayegh falls as ``omega^h`` and Havriliak-Negami as
    ``omega^alpha``, so for both the zero-shear viscosity diverges.  A finite
    zero-shear viscosity is a specified binder property, which is what makes
    this a question about the material and not about curve shape.
    """
    low = np.geomspace(1e-12, 1e-8, 5)
    assert np.allclose(BINDER.local_slope(low), 1.0, atol=1e-3)
    assert np.allclose(TRUTHS["huet_sayegh"].local_slope(low), BINDER.h, atol=1e-3)
    assert np.allclose(TRUTHS["havriliak_negami"].local_slope(low), 0.60, atol=1e-3)

    def zero_shear(model) -> np.ndarray:
        return np.imag(model.gstar(low)) / low

    newtonian = zero_shear(BINDER)
    assert np.allclose(newtonian / BINDER.newtonian_viscosity, 1.0, rtol=1e-3)
    # The others diverge, and at the rate their terminal exponent dictates:
    # eta ~ omega^(exponent - 1).
    for name, exponent in (("huet_sayegh", BINDER.h), ("havriliak_negami", 0.60)):
        divergence = np.polyfit(np.log10(low), np.log10(zero_shear(TRUTHS[name])), 1)[0]
        assert abs(divergence - (exponent - 1.0)) < 1e-3, (name, divergence, exponent - 1.0)

    # All three reach the same glassy plateau at high frequency.
    huge = np.array([1e16])
    for name in ("2s2p1d", "huet_sayegh", "havriliak_negami"):
        assert abs(abs(TRUTHS[name].gstar(huge)[0]) / 1e9 - 1.0) < 0.05, name
    print("terminal behaviour separates operators OK")


def test_every_operator_is_admissible() -> None:
    """Nothing in the catalogue is excluded by A5 before the comparison starts."""
    times = np.geomspace(1e-2 / OMEGA[-1], 1e2 / OMEGA[0], 60)
    for name, model in TRUTHS.items():
        curve = master_curve_from_model(model, OMEGA, rel_sigma=0.02)
        assert passivity_report(curve)["passive"], name
        prony, error = dense_prony(model, OMEGA[0], OMEGA[-1], modes_per_decade=6.0, pad_decades=5.0)
        assert error < 1e-3, (name, error)
        assert not complete_monotonicity_report(prony.relaxation, times)["violated"], name
    print("all four operators are admissible      OK")


def test_each_operator_recovers_its_own_truth() -> None:
    for name, model in TRUTHS.items():
        exact = master_curve_from_model(model, OMEGA, rel_sigma=0.02)
        fit = fit_operator(exact, BY_NAME[name], n_starts=6, rng=np.random.default_rng(0))
        assert fit.reduced_chi_square < 1e-12, (name, fit.reduced_chi_square)
    print("self-recovery on noiseless data        OK")


def test_richer_operators_absorb_a_springpot() -> None:
    """A power law is inside the reach of the parabolic models, and that matters.

    It is why the springpot cannot be *confirmed* by a wide band: the richer
    operators fit it too.  Rejection only ever runs the other way.
    """
    exact = master_curve_from_model(syn.REFERENCE_SPRINGPOT, OMEGA, rel_sigma=0.02)
    for name in ("huet_sayegh", "2s2p1d"):
        fit = fit_operator(exact, BY_NAME[name], n_starts=6, rng=np.random.default_rng(1))
        assert fit.reduced_chi_square < 1e-3, (name, fit.reduced_chi_square)
    print("parabolic operators absorb a power law OK")


def test_warm_start_matches_cold_start() -> None:
    exact = master_curve_from_model(BINDER, OMEGA, rel_sigma=0.02)
    curve = exact.with_noise(np.random.default_rng(3))
    cold = fit_operator(curve, BY_NAME["2s2p1d"], n_starts=6, rng=np.random.default_rng(0))
    warm = fit_operator(curve, BY_NAME["2s2p1d"], theta0=cold.theta)
    assert abs(warm.chi_square / cold.chi_square - 1.0) < 1e-6
    print("warm start reproduces the cold optimum OK")


def test_catalogue_is_ordered_by_flexibility() -> None:
    counts = [spec.n_parameters for spec in CATALOGUE]
    assert counts == sorted(counts), counts
    assert [spec.name for spec in CATALOGUE][0] == "springpot"
    print(f"catalogue ordered by parameters {counts}  OK")


if __name__ == "__main__":
    test_huet_sayegh_is_2s2p1d_without_flow()
    test_terminal_behaviour_separates_the_operators()
    test_every_operator_is_admissible()
    test_each_operator_recovers_its_own_truth()
    test_richer_operators_absorb_a_springpot()
    test_warm_start_matches_cold_start()
    test_catalogue_is_ordered_by_flexibility()
    print("all operator catalogue tests passed")
