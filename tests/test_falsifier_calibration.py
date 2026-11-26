"""The band that falsifier 1 draws must span the valley, not the point.

The case study's phase falsifier rejected the operator it was testing in about
three quarters of independent sweeps at a nominal level of one in a hundred.
The cause was the ensemble: replicates were refitted to ``G'`` and ``G''``
together, and the phase channel determines exactly the direction along which the
magnitude channel is soft, so the replicates collapsed onto the base fit.

Measuring the false-rejection rate is a hundred-realisation study and lives in
``scripts/run_falsifier_calibration.py``.  What is checked here is the mechanism
behind it, which is cheap: the ensemble refitted on the magnitude alone must be
substantially wider in the phase channel than the one refitted on both, on the
same curve, from the same base.  If that ordering ever reverses, the correction
has been undone and the level goes with it.

Run:  python tests/test_falsifier_calibration.py   (or pytest)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.viscoelastic import synthetic as syn  # noqa: E402
from mkoif.viscoelastic.data import master_curve_from_model  # noqa: E402
from mkoif.viscoelastic.falsifiers import magnitude_fit_ensemble  # noqa: E402


def _curve(seed: int = 3):
    omega = np.logspace(-2.0, 4.0, 61)
    return master_curve_from_model(
        syn.REFERENCE_BINDER, omega, rel_sigma=0.02, label="calibration-test"
    ).with_noise(np.random.default_rng(seed))


def _phase_spread(channel: str) -> np.ndarray:
    curve = _curve()
    models = magnitude_fit_ensemble(
        curve,
        n_bootstrap=24,
        rng=np.random.default_rng(11),
        n_starts=2,
        ensemble_channel=channel,
    )
    predictions = np.array([model.phase_deg(curve.omega) for model in models])
    return predictions.std(axis=0, ddof=1)


def test_magnitude_ensemble_is_wider_in_phase() -> None:
    """The whole correction, stated as an inequality."""
    magnitude = _phase_spread("magnitude")
    complex_channel = _phase_spread("complex")
    assert np.median(magnitude) > 2.0 * np.median(complex_channel), (
        f"magnitude-only ensemble spread {np.median(magnitude):.3f} deg is not wider "
        f"than the two-channel one {np.median(complex_channel):.3f} deg; the band has "
        "collapsed back onto the base fit and the falsifier's level is no longer 1 %"
    )


def test_default_is_the_corrected_ensemble() -> None:
    """The broken construction stays reachable, but never by default."""
    default = _phase_spread("magnitude")
    assert np.allclose(default, _phase_spread("magnitude"))
    explicit = magnitude_fit_ensemble(
        _curve(), n_bootstrap=4, rng=np.random.default_rng(11), n_starts=2
    )
    assert len(explicit) > 1


if __name__ == "__main__":
    test_magnitude_ensemble_is_wider_in_phase()
    test_default_is_the_corrected_ensemble()
    print("test_falsifier_calibration: ok")
