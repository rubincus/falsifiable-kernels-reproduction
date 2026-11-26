"""The 2S2P1D soft direction, and what each measurement channel does to it.

The claim under test is not "the optimiser sometimes lands far from the truth"
-- that is a statement about one noise draw -- but that the *design* leaves a
near-degenerate direction which the phase channel stiffens.  Both halves are
checked here: the eigenstructure at the true parameters, which no noise
realisation can move, and the spread of the recovered parameters over
replicates, which is the sampling consequence.

Run:  python tests/test_operator_identifiability.py   (or pytest)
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
    TWO_S2P1D_COORDINATES,
    fit_two_s2p1d,
    profile_two_s2p1d,
    two_s2p1d_conditioning,
    two_s2p1d_theta,
)


def _exact():
    omega = log_spaced_omega(6.0, 10, 10.0)
    return master_curve_from_model(syn.REFERENCE_BINDER, omega, rel_sigma=0.02)


def test_theta_round_trip() -> None:
    theta = two_s2p1d_theta(syn.REFERENCE_BINDER)
    assert len(theta) == len(TWO_S2P1D_COORDINATES)
    assert abs(math.exp(theta[0]) / syn.REFERENCE_BINDER.g_glassy - 1.0) < 1e-12
    assert abs(theta[1] - syn.REFERENCE_BINDER.k) < 1e-12
    # s = (h - k) / (1 - k) must reconstruct h exactly.
    assert abs(theta[1] + (1.0 - theta[1]) * theta[2] - syn.REFERENCE_BINDER.h) < 1e-12
    print("optimisation coordinates round trip   OK")


def test_conditioning_at_truth_is_realisation_free() -> None:
    """The quoted conditioning must not depend on which noise draw is passed."""
    exact = _exact()
    reference = two_s2p1d_conditioning(exact, magnitude_only=True, at_model=syn.REFERENCE_BINDER)
    for seed in (1, 2, 3):
        noisy = exact.with_noise(np.random.default_rng(seed))
        other = two_s2p1d_conditioning(noisy, magnitude_only=True, at_model=syn.REFERENCE_BINDER)
        ratio = other["condition_number"] / reference["condition_number"]
        assert 0.9 < ratio < 1.1, (seed, ratio)
    print("conditioning at the truth is stable   OK")


def test_phase_channel_stiffens_the_soft_direction() -> None:
    exact = _exact()
    magnitude = two_s2p1d_conditioning(exact, magnitude_only=True, at_model=syn.REFERENCE_BINDER)
    complex_channel = two_s2p1d_conditioning(exact, magnitude_only=False, at_model=syn.REFERENCE_BINDER)
    assert complex_channel["softest_eigenvalue"] > 5.0 * magnitude["softest_eigenvalue"]
    assert complex_channel["condition_number"] < magnitude["condition_number"]
    # The soft direction is a property of the parametrisation: same eigenvector.
    left = np.array([magnitude["softest_direction"][name] for name in TWO_S2P1D_COORDINATES])
    right = np.array([complex_channel["softest_direction"][name] for name in TWO_S2P1D_COORDINATES])
    assert abs(float(left @ right)) > 0.98, float(left @ right)
    # tau against the other scales, with tau the dominant component.
    assert magnitude["softest_direction_dominant"][0] == "log_tau"
    print(
        f"phase stiffens the soft direction     OK "
        f"({magnitude['softest_eigenvalue']:.2f} -> {complex_channel['softest_eigenvalue']:.2f})"
    )


def test_magnitude_channel_loses_tau() -> None:
    """The sampling consequence: tau spreads over decades without the phase."""
    exact = _exact()
    spreads = {}
    for magnitude_only in (True, False):
        rng = np.random.default_rng(11)
        values = [
            math.log10(fit_two_s2p1d(exact.with_noise(rng), magnitude_only=magnitude_only, rng=rng).model.tau)
            for _ in range(30)
        ]
        spreads[magnitude_only] = float(np.std(values, ddof=1))
        # Unbiased in both channels: this is variance, not bias.
        assert abs(float(np.median(values)) - math.log10(syn.REFERENCE_BINDER.tau)) < 0.5
    assert spreads[True] > 2.0 * spreads[False], spreads
    print(
        f"magnitude-only loses tau              OK "
        f"(sd {spreads[True]:.2f} vs {spreads[False]:.2f} decades)"
    )


def test_profiles_distinguish_stiff_from_soft() -> None:
    exact = _exact()
    noisy = exact.with_noise(np.random.default_rng(5))
    profiles = profile_two_s2p1d(noisy, magnitude_only=True, rng=np.random.default_rng(0))["profiles"]
    # h is the best-determined parameter of the model and must close; tau is the
    # soft one and must not, on the same replicate and the same criterion.
    assert profiles["s"]["closes_within_scan"], profiles["s"]
    assert not profiles["log_tau"]["closes_within_scan"], profiles["log_tau"]
    print("profiles separate stiff from soft     OK")


if __name__ == "__main__":
    test_theta_round_trip()
    test_conditioning_at_truth_is_realisation_free()
    test_phase_channel_stiffens_the_soft_direction()
    test_magnitude_channel_loses_tau()
    test_profiles_distinguish_stiff_from_soft()
    print("all operator identifiability tests passed")
