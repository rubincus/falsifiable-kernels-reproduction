"""Master-curve containers and their CSV round trip.

The data layer is where a real laboratory file enters the project, so its
failure modes are checked explicitly: wrong units, inconsistent columns, and
silently accepting a curve too narrow to say anything about.

Run:  python tests/test_data_io.py   (or pytest)
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.viscoelastic import synthetic as syn  # noqa: E402
from mkoif.viscoelastic.data import (  # noqa: E402
    CreepCurve,
    IsothermSet,
    MasterCurve,
    log_spaced_omega,
    master_curve_from_model,
)


def _curve() -> MasterCurve:
    omega = log_spaced_omega(4.0, 10, 10.0)
    return master_curve_from_model(syn.REFERENCE_BINDER, omega, label="test", source="synthetic")


def test_derived_quantities() -> None:
    curve = _curve()
    assert curve.size == 41
    assert abs(curve.bandwidth_decades - 4.0) < 1e-9
    assert abs(curve.points_per_decade - 10.25) < 1e-6
    assert abs(curve.omega_ref - 10.0) < 1e-9
    assert np.allclose(curve.magnitude, np.hypot(curve.g_prime, curve.g_double_prime))
    assert np.all((curve.delta_deg > 0) & (curve.delta_deg < 90))
    assert np.allclose(curve.sigma_g_prime, 0.02 * curve.g_prime)
    print("derived quantities               OK")


def test_band_trimming() -> None:
    curve = _curve()
    trimmed = curve.centred_band(2.0)
    assert abs(trimmed.bandwidth_decades - 2.0) < 0.11
    assert abs(math.log10(trimmed.omega_ref / curve.omega_ref)) < 0.06
    assert curve.centred_band(99.0).size == curve.size  # wider than the data: no-op
    try:
        curve.band(1e9, 1e10)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("an empty band must raise")
    print("band trimming                    OK")


def test_csv_round_trip() -> None:
    curve = _curve()
    with tempfile.TemporaryDirectory() as directory:
        path = curve.to_csv(Path(directory) / "curve.csv")
        loaded = MasterCurve.from_csv(path)
        assert np.allclose(loaded.omega, curve.omega, rtol=1e-7)
        assert np.allclose(loaded.g_prime, curve.g_prime, rtol=1e-7)
        assert np.allclose(loaded.g_double_prime, curve.g_double_prime, rtol=1e-7)
        assert loaded.label == curve.label
        assert loaded.summary()["n_points"] == curve.size
    print("master curve CSV round trip      OK")


def test_hz_and_polar_columns() -> None:
    curve = _curve()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "polar.csv"
        lines = ["# label: polar", "# source: test", "freq_hz,g_star_pa,delta_deg"]
        for frequency, magnitude, delta in zip(
            curve.omega / (2 * math.pi), curve.magnitude, curve.delta_deg
        ):
            lines.append(f"{frequency:.8e},{magnitude:.8e},{delta:.8e}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        loaded = MasterCurve.from_csv(path)
        assert np.allclose(loaded.omega, curve.omega, rtol=1e-7)
        assert np.allclose(loaded.magnitude, curve.magnitude, rtol=1e-7)
        assert np.allclose(loaded.delta_deg, curve.delta_deg, atol=1e-6)
    print("Hz and polar input columns       OK")


def test_rejects_inconsistent_input() -> None:
    for bad in (
        dict(omega=[1.0, 2.0, 3.0], g_prime=[1.0, 2.0], g_double_prime=[1.0, 2.0, 3.0]),
        dict(omega=[1.0, 2.0], g_prime=[1.0, 2.0], g_double_prime=[1.0, 2.0]),
        dict(omega=[0.0, 1.0, 2.0], g_prime=[1.0, 2.0, 3.0], g_double_prime=[1.0, 2.0, 3.0]),
    ):
        try:
            MasterCurve(rel_sigma=0.02, **bad)
        except ValueError:
            continue
        raise AssertionError(f"should have been rejected: {bad}")  # pragma: no cover
    print("invalid input rejected           OK")


def test_noise_is_multiplicative_and_unbiased() -> None:
    curve = _curve()
    rng = np.random.default_rng(0)
    ratios = np.array([curve.with_noise(rng).g_prime / curve.g_prime for _ in range(4000)])
    assert abs(float(ratios.mean()) - 1.0) < 5e-3
    assert abs(float(ratios.std(ddof=1)) - 0.02) < 2e-3
    print("multiplicative noise             OK")


def test_creep_and_isotherm_io() -> None:
    t = np.geomspace(1e-2, 1e2, 12)
    creep, _ = syn.creep_measurement(syn.REFERENCE_SPRINGPOT, t, (1e-2, 1e2))
    isotherms = syn.isotherm_set(
        syn.REFERENCE_BINDER, (25.0, 35.0, 45.0), log_spaced_omega(3.0, 8, 10.0)
    )
    with tempfile.TemporaryDirectory() as directory:
        path = creep.to_csv(Path(directory) / "creep.csv")
        loaded = CreepCurve.from_csv(path)
        assert np.allclose(loaded.compliance, creep.compliance, rtol=1e-7)
        folder = isotherms.to_directory(Path(directory) / "isotherms")
        reloaded = IsothermSet.from_directory(folder)
        assert reloaded.temperatures_c == isotherms.temperatures_c
        assert len(reloaded.curves) == 3
    print("creep and isotherm CSV I/O       OK")


if __name__ == "__main__":
    test_derived_quantities()
    test_band_trimming()
    test_csv_round_trip()
    test_hz_and_polar_columns()
    test_rejects_inconsistent_input()
    test_noise_is_multiplicative_and_unbiased()
    test_creep_and_isotherm_io()
    print("all data I/O tests passed")
