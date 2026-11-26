"""The falsifiers must fire on the right materials and only on those.

Each test is a paired control: a material the test is supposed to pass and one
it is supposed to reject.  A falsifier that never rejects is decoration, and one
that rejects everything is noise; these tests pin both ends.

Run:  python tests/test_falsifiers.py   (or pytest)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.viscoelastic import synthetic as syn  # noqa: E402
from mkoif.viscoelastic.data import log_spaced_omega  # noqa: E402
from mkoif.viscoelastic.falsifiers import (  # noqa: E402
    ageing_direction_test,
    creep_interconversion_test,
    estimate_shift_factors,
    kramers_kronig_test,
    local_log_slope,
    phase_uncertainty_deg,
    tts_shift_consistency,
    van_gurp_palmen_test,
)

WIDE = log_spaced_omega(4.0, 10, 10.0)


def test_phase_uncertainty_propagation() -> None:
    """sd(delta) = 0.5 |sin 2delta| sqrt(2) s, checked against a simulation."""
    curve = syn.oscillatory_measurement(syn.REFERENCE_SPRINGPOT, WIDE, rng=None)
    rng = np.random.default_rng(0)
    samples = np.array([curve.with_noise(rng).delta_deg for _ in range(4000)])
    empirical = samples.std(axis=0, ddof=1)
    predicted = phase_uncertainty_deg(curve)
    assert np.all(np.abs(empirical / predicted - 1.0) < 0.08), np.max(np.abs(empirical / predicted - 1))
    print("phase uncertainty propagation    OK")


def test_local_slope_of_a_power_law() -> None:
    curve = syn.oscillatory_measurement(syn.REFERENCE_SPRINGPOT, WIDE, rng=None)
    assert np.allclose(local_log_slope(curve), syn.REFERENCE_SPRINGPOT.alpha, atol=1e-9)
    print("Booij-Thoone local slope         OK")


def test_kramers_kronig_passes_springpot_rejects_binder() -> None:
    springpot = syn.oscillatory_measurement(
        syn.REFERENCE_SPRINGPOT, WIDE, rng=np.random.default_rng(1)
    )
    passed = kramers_kronig_test(springpot)
    assert passed.passed is True, passed.summary()
    assert passed.detail["delta_rms_deviation_deg"] < 1.5

    binder = syn.oscillatory_measurement(syn.REFERENCE_BINDER, WIDE, rng=np.random.default_rng(1))
    rejected = kramers_kronig_test(binder)
    assert rejected.passed is False, rejected.summary()
    assert rejected.detail["delta_rms_deviation_deg"] > 5.0
    print(
        f"falsifier 1 (phase from |G*|)    OK "
        f"({passed.detail['delta_rms_deviation_deg']:.2f} vs "
        f"{rejected.detail['delta_rms_deviation_deg']:.1f} deg)"
    )


def test_creep_interconversion_separates_operators() -> None:
    t = np.geomspace(1e-2, 1e2, 20)
    springpot_curve = syn.oscillatory_measurement(
        syn.REFERENCE_SPRINGPOT, WIDE, rng=np.random.default_rng(2)
    )
    springpot_creep, _ = syn.creep_measurement(
        syn.REFERENCE_SPRINGPOT, t, (WIDE[0], WIDE[-1]), rng=np.random.default_rng(3)
    )
    good = creep_interconversion_test(springpot_curve, springpot_creep)
    assert good.passed is True, good.summary()

    binder_curve = syn.oscillatory_measurement(
        syn.REFERENCE_BINDER, WIDE, rng=np.random.default_rng(2)
    )
    binder_creep, error = syn.creep_measurement(
        syn.REFERENCE_BINDER, t, (WIDE[0], WIDE[-1]), rng=np.random.default_rng(3)
    )
    assert error < 1e-3, error  # the reference J(t) is not the thing under test
    bad = creep_interconversion_test(binder_curve, binder_creep, operator="springpot")
    assert bad.passed is False, bad.summary()
    recovered = creep_interconversion_test(binder_curve, binder_creep, operator="2s2p1d")
    assert recovered.passed is True, recovered.summary()
    print(
        f"falsifier 2 (creep prediction)   OK "
        f"(springpot {100 * bad.detail['rms_relative_deviation']:.0f} %, "
        f"2S2P1D {100 * recovered.detail['rms_relative_deviation']:.1f} %)"
    )


def test_shift_factors_are_recovered() -> None:
    omega = log_spaced_omega(3.0, 8, 10.0)
    isotherms = syn.isotherm_set(
        syn.REFERENCE_BINDER, syn.TTS_TEMPERATURES_C, omega, rng=np.random.default_rng(4)
    )
    estimate = estimate_shift_factors(isotherms)
    truth = np.array([syn.wlf_log_shift(t) for t in syn.TTS_TEMPERATURES_C])
    truth = truth - truth[estimate.reference_index]
    assert np.max(np.abs(estimate.log_a_t - truth)) < 0.1, (estimate.log_a_t, truth)
    consistency = tts_shift_consistency(isotherms)
    assert abs(consistency["wlf_c1"] - syn.WLF_C1) < 0.2 * syn.WLF_C1
    assert consistency["master_curve_span_decades"] > 5.0
    print(
        f"shift factors recovered          OK "
        f"(max error {np.max(np.abs(estimate.log_a_t - truth)):.3f} decades)"
    )


def test_van_gurp_palmen_detects_complexity() -> None:
    omega = log_spaced_omega(3.0, 8, 10.0)
    simple = syn.isotherm_set(
        syn.REFERENCE_BINDER, syn.TTS_TEMPERATURES_C, omega, rng=np.random.default_rng(5)
    )
    complex_material = syn.isotherm_set(
        syn.MODIFIED_BINDER,
        syn.TTS_TEMPERATURES_C,
        omega,
        rng=np.random.default_rng(5),
        complex_branch=True,
    )
    simple_result = van_gurp_palmen_test(simple)
    complex_result = van_gurp_palmen_test(complex_material)
    assert simple_result.passed is True, simple_result.summary()
    assert complex_result.passed is False, complex_result.summary()
    assert complex_result.statistic > 10 * simple_result.statistic
    # Same material, common shift factors: the test must NOT fire.
    superposable = syn.isotherm_set(
        syn.MODIFIED_BINDER,
        syn.TTS_TEMPERATURES_C,
        omega,
        rng=np.random.default_rng(5),
        complex_branch=False,
    )
    assert van_gurp_palmen_test(superposable).passed is True
    print(
        f"falsifier 3 (superposition)      OK "
        f"(chi2/dof {simple_result.statistic:.2f} vs {complex_result.statistic:.0f})"
    )


def test_ageing_direction() -> None:
    fresh = syn.oscillatory_measurement(syn.REFERENCE_BINDER, WIDE, rng=np.random.default_rng(6))
    aged = syn.oscillatory_measurement(syn.AGED_BINDER, WIDE, rng=np.random.default_rng(7))
    confirmed = ageing_direction_test(fresh, aged)
    assert confirmed.passed is True, confirmed.summary()
    assert confirmed.detail["direction_as_predicted"]
    # Swapping the roles claims the material got softer with age: must not pass.
    refuted = ageing_direction_test(aged, fresh)
    assert refuted.passed is False
    print(f"falsifier 4 (ageing direction)   OK (z = {confirmed.statistic:.0f})")


if __name__ == "__main__":
    test_phase_uncertainty_propagation()
    test_local_slope_of_a_power_law()
    test_kramers_kronig_passes_springpot_rejects_binder()
    test_creep_interconversion_separates_operators()
    test_shift_factors_are_recovered()
    test_van_gurp_palmen_detects_complexity()
    test_ageing_direction()
    print("all falsifier tests passed")
