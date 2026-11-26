"""Equation (ddkurt): excess kurtosis of the diffusing-diffusivity displacement.

Proposition 2 splits on whether the DD displacement counts as Gaussian, and
the manuscript decides that through the closed form

    kappa(lag) = (3/lag^2) [2 lag tau (1 - e^{-2 lag/tau})
                            - tau^2 (1 - e^{-2 lag/tau}(1 + 2 lag/tau))].

Checked here: its two limits, its positivity at every finite lag, and its
agreement with simulation through the integrated diffusivity, which carries
none of the heavy-tail bias of the sample kurtosis.

Run:  python tests/test_dd_kurtosis.py   (or pytest)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.trajectories.dd_gaussianity import (  # noqa: E402
    dd_excess_kurtosis,
    simulated_excess_kurtosis,
)

TAU = 200.0


def test_short_lag_limit_is_six() -> None:
    assert abs(float(dd_excess_kurtosis(1e-3 * TAU, TAU)) - 6.0) < 1e-2


def test_long_lag_limit_is_six_tau_over_lag() -> None:
    for ratio in (50.0, 200.0, 1000.0):
        lag = ratio * TAU
        value = float(dd_excess_kurtosis(lag, TAU))
        assert abs(value / (6.0 * TAU / lag) - 1.0) < 1.0 / ratio + 1e-9


def test_positive_and_decreasing() -> None:
    lags = np.geomspace(1e-2 * TAU, 1e3 * TAU, 200)
    values = dd_excess_kurtosis(lags, TAU)
    assert np.all(values > 0.0)
    assert np.all(np.diff(values) < 0.0)


def test_study_lag_value() -> None:
    # Delta = T/2 = 2048 at the central configuration of Figure 3.
    assert abs(float(dd_excess_kurtosis(2048.0, TAU)) - 0.5573) < 5e-4


def test_closed_form_against_simulation() -> None:
    rng = np.random.default_rng(20261123)
    check = simulated_excess_kurtosis((20, 100, 400), 2000, 10, rng, tau=TAU, substeps=4)
    for lag, entry in check.items():
        deviation = abs(entry["from_integral"] - entry["closed_form"])
        assert deviation < 4.0 * entry["from_integral_mcse"] + 0.02, (lag, entry)


if __name__ == "__main__":
    for name, func in list(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
            print(f"ok  {name}")
