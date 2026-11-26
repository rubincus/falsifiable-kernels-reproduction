"""The Monte Carlo test must be able to reject at the level it declares.

The defect this module was written to fix was arithmetic, not statistical: a
Monte Carlo p-value cannot go below ``1/(B+1)``, so a test declared at 1 % with
B = 25 could never reject.  These tests pin the arithmetic, because a future
change to the budget could reintroduce it silently -- the study would still run,
still print a rate, and the rate would again be a property of the replicate
count rather than of the falsifier.

Run:  python tests/test_sequential_mc.py   (or pytest)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.viscoelastic.sequential_mc import (  # noqa: E402
    ALPHA,
    B_MAX,
    H_STOP,
    design_summary,
    level_profile,
    wilson,
)


def test_budget_can_reach_the_declared_level() -> None:
    """The condition the previous calibration failed."""
    smallest = 1.0 / (B_MAX + 1)
    assert smallest <= ALPHA, (
        f"smallest attainable p-value {smallest:.4f} exceeds the declared level "
        f"{ALPHA}; the test cannot reject at its own level"
    )


def test_budget_makes_the_level_exact() -> None:
    """(B + 1) * alpha integer is what makes the test exact rather than conservative."""
    product = (B_MAX + 1) * ALPHA
    assert abs(product - round(product)) < 1e-9, (
        f"(B+1)*alpha = {product} is not an integer; the Monte Carlo test is "
        "conservative rather than exact at this budget"
    )
    assert round(product) >= 1


def test_stopping_rule_leaves_room_below_alpha() -> None:
    """Stopping at H_STOP exceedances must not truncate the rejection region.

    A realisation rejects when at most ``(B+1)*alpha - 1`` exceedances appear in
    the full budget.  If H_STOP were at or below that, a rejectable realisation
    could stop early and be scored as a pass.
    """
    assert H_STOP > (B_MAX + 1) * ALPHA - 1


def test_wilson_brackets_the_estimate() -> None:
    for successes, total in ((0, 20), (4, 500), (5, 500), (200, 200)):
        low, high = wilson(successes, total)
        assert 0.0 <= low <= successes / total <= high <= 1.0


def test_wilson_reproduces_the_interval_that_started_this() -> None:
    """0/20 reaches 16 %, which is why twenty realisations proved nothing."""
    low, high = wilson(0, 20)
    assert low == 0.0
    assert 0.15 < high < 0.17


def _records(p_values) -> list[dict]:
    return [
        {"p_value": float(p), "stopped_on_exceedances": bool(p > 0.01)} for p in p_values
    ]


def test_level_profile_counts_what_it_says() -> None:
    p_values = np.linspace(0.001, 0.999, 1000)
    profile = level_profile(_records(p_values))
    for row in profile["rows"]:
        assert abs(row["observed"] - row["level"]) < 0.02
    assert profile["all_inside"]


def test_design_summary_pools_and_flags() -> None:
    cells = [
        {
            "label": f"cell {index}",
            "decades": 2.0 if index < 2 else 6.0,
            "n_realisations": 100,
            "rejections": count,
            "wilson95": list(wilson(count, 100)),
        }
        for index, count in enumerate((5, 4, 1, 0))
    ]
    summary = design_summary(cells)
    assert summary["n_realisations_total"] == 400
    assert abs(summary["pooled_rate"] - 10 / 400) < 1e-12
    assert summary["by_bandwidth"]["2"]["rejections"] == 9
    assert summary["by_bandwidth"]["6"]["rejections"] == 1
    # The narrow band is plainly miscalibrated here, the wide one is not.
    assert not summary["by_bandwidth"]["2"]["covers_alpha"]
    assert summary["by_bandwidth"]["6"]["covers_alpha"]
    # Expected chance misses are exact, not 5 % per cell: at n = 100 and
    # alpha = 0.01 the Wilson interval excludes alpha only from 3 rejections
    # upward, which an exact level produces with probability 0.0794.
    p_miss = 1.0 - sum(binom.pmf(k, 100, 0.01) for k in range(3))
    assert abs(summary["cells_missing_alpha_expected"] - 4 * p_miss) < 1e-12
    # Both missing cells (5 and 4 of 100) are the two at two decades; two misses
    # scattered at random over four cells land on that pair with probability 1/6.
    assert summary["cells_missing_alpha"] == 2
    assert abs(summary["cells_missing_alpha_same_band_probability"] - 1 / 6) < 1e-12


if __name__ == "__main__":
    test_budget_can_reach_the_declared_level()
    test_budget_makes_the_level_exact()
    test_stopping_rule_leaves_room_below_alpha()
    test_wilson_brackets_the_estimate()
    test_wilson_reproduces_the_interval_that_started_this()
    test_level_profile_counts_what_it_says()
    test_design_summary_pools_and_flags()
    print("test_sequential_mc: ok")
