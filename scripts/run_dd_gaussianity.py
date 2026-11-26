"""Gaussianity of the diffusing-diffusivity displacement: limit and decision.

    python scripts/run_dd_gaussianity.py      # ~1 min; results/dd_gaussianity.json + macros

Table 2 of the manuscript lists "Gaussian displacement" for DD as a signature,
and Proposition 2 splits on it.  That entry is a limit in the lag, not in the
record length, and with finite data it is a decision at a tolerance.  This
script makes both explicit:

* the closed-form excess kurtosis of the DD displacement at the lag the
  discrimination study uses (``T/2``) for each record length of its grid;
* a direct Monte Carlo check of that closed form over several lags;
* the spread of a single experiment's kurtosis estimate at the trajectory
  counts the study uses, which is the tolerance at which "Gaussian" is
  decided there;
* the central measurement (``T = 4096``, ``N = 2000``) of
  ``results/degeneracy.json`` beside the closed form.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, write_macros  # noqa: E402
from mkoif.paths import RESULTS, ensure_output_dirs  # noqa: E402
from mkoif.trajectories.dd_gaussianity import (  # noqa: E402
    dd_excess_kurtosis,
    simulated_excess_kurtosis,
)
from mkoif.trajectories.select import GRID_N_TRAJ, GRID_STEPS  # noqa: E402

TAU = 200.0
SEED = 20261123
CHECK_LAGS = (25, 100, 200, 512, 2048)
CHECK_COUNT = 2000
CHECK_BATCHES = 20
SMALL_COUNTS = tuple(sorted(set(GRID_N_TRAJ)))


def main() -> int:
    ensure_output_dirs()
    rng = np.random.default_rng(SEED)

    grid = []
    for steps in GRID_STEPS:
        lag = steps // 2
        grid.append(
            {
                "record_length": steps,
                "lag": lag,
                "lag_over_tau": lag / TAU,
                "closed_form": float(dd_excess_kurtosis(lag, TAU)),
            }
        )

    check = simulated_excess_kurtosis(CHECK_LAGS, CHECK_COUNT, CHECK_BATCHES, rng, TAU)
    # The closed form is checked through the integrated diffusivity, which carries
    # no heavy-tail bias; the sample kurtosis is what an experiment measures.
    deviations = [
        abs(v["from_integral"] - v["closed_form"]) / v["from_integral_mcse"] for v in check.values()
    ]

    # Tolerance of one grid experiment: spread of its kurtosis estimate at each
    # grid lag and trajectory count, and whether the closed form clears twice it.
    grid_lags = tuple(sorted({steps // 2 for steps in GRID_STEPS}))
    tolerance = {}
    for count in SMALL_COUNTS:
        batches = max(40, 40000 // count)
        spread = simulated_excess_kurtosis(grid_lags, count, batches, rng, TAU)
        tolerance[count] = {
            lag: {
                "sd_single": spread[lag]["sd_single"],
                "mean_estimate": spread[lag]["mean"],
                "resolved_at_two_sd": bool(spread[lag]["closed_form"] >= 2.0 * spread[lag]["sd_single"]),
            }
            for lag in grid_lags
        }
    longest = max(grid_lags)

    degeneracy = json.loads((RESULTS / "degeneracy.json").read_text(encoding="utf-8"))
    dd = degeneracy["processes"]["DD"]
    central_lag = degeneracy["n_steps"] // 2
    central = {
        "lag": central_lag,
        "lag_over_tau": central_lag / TAU,
        "n_trajectories": degeneracy["n_trajectories"],
        "measured_excess": dd["kurtosis"] - 3.0,
        "mcse": dd["mcse"]["kurtosis"],
        "closed_form": float(dd_excess_kurtosis(central_lag, TAU)),
    }

    record = {
        "tau": TAU,
        "grid": grid,
        "check": {str(k): v for k, v in check.items()},
        "check_count": CHECK_COUNT,
        "check_batches": CHECK_BATCHES,
        "check_max_deviation_mcse": max(deviations),
        "single_experiment": {str(k): {str(lag): v for lag, v in per.items()} for k, per in tolerance.items()},
        "longest_lag": longest,
        "central": central,
        "at_tau": float(dd_excess_kurtosis(TAU, TAU)),
        "environment": environment_record(seed=SEED),
    }
    (RESULTS / "dd_gaussianity.json").write_text(json.dumps(record, indent=1), encoding="utf-8")

    by_length = {g["record_length"]: g for g in grid}
    words = {256: "Short", 1024: "Mid", 4096: "Long"}
    macros = {
        "DdGaussTau": f"{TAU:.0f}",
        "DdGaussAtTau": f"{record['at_tau']:.1f}",
        "DdGaussCentralRatio": f"{central['lag_over_tau']:.1f}",
        "DdGaussCentralTheory": f"{central['closed_form']:.2f}",
        "DdGaussCentralMeasured": f"{central['measured_excess']:.2f}",
        "DdGaussCentralMcse": f"{central['mcse']:.2f}",
        "DdGaussCheckMaxDev": f"{record['check_max_deviation_mcse']:.1f}",
        "DdGaussCheckLagMin": str(min(CHECK_LAGS)),
        "DdGaussCheckLagMax": str(max(CHECK_LAGS)),
    }
    # What an experiment measures is the sample kurtosis of the displacement,
    # which is biased low at short lags; the text says so and where it agrees.
    shortest = check[min(CHECK_LAGS)]
    macros["DdGaussSampleLag"] = str(min(CHECK_LAGS))
    macros["DdGaussSampleMean"] = f"{shortest['mean']:.2f}"
    macros["DdGaussSampleMcse"] = f"{shortest['mcse']:.2f}"
    macros["DdGaussSampleTheory"] = f"{shortest['closed_form']:.2f}"
    agreeing = [
        lag
        for lag in sorted(CHECK_LAGS)
        if all(
            abs(check[later]["mean"] - check[later]["closed_form"]) <= 2.0 * check[later]["mcse"]
            for later in CHECK_LAGS
            if later >= lag
        )
    ]
    if agreeing:
        macros["DdGaussSampleAgreeFrom"] = str(agreeing[0])
    for steps, word in words.items():
        if steps in by_length:
            macros[f"DdGaussRatio{word}"] = f"{by_length[steps]['lag_over_tau']:.2f}"
            macros[f"DdGaussTheory{word}"] = f"{by_length[steps]['closed_form']:.2f}"
    count_words = {50: "Fifty", 100: "Hundred", 200: "TwoHundred"}
    lag_words = {steps // 2: word for steps, word in words.items()}
    for count, per in tolerance.items():
        for lag, entry in per.items():
            tag = f"{count_words.get(count, str(count))}{lag_words.get(lag, str(lag))}"
            macros[f"DdGaussSd{tag}"] = f"{entry['sd_single']:.2f}"
    unresolved = sorted(
        {lag for per in tolerance.values() for lag, e in per.items() if not e["resolved_at_two_sd"]}
    )
    macros["DdGaussUnresolvedRatio"] = f"{min(unresolved) / TAU:.1f}" if unresolved else "none"
    path = write_macros("numbers_dd_gaussianity.tex", macros, "scripts/run_dd_gaussianity.py")

    for g in grid:
        print(f"  T={g['record_length']:5d}: lag {g['lag']:5d} = {g['lag_over_tau']:.2f} tau, excess {g['closed_form']:.3f}")
    for lag, v in check.items():
        print(
            f"  check lag {lag:5d}: closed form {v['closed_form']:.3f}; via integral "
            f"{v['from_integral']:.3f} +/- {v['from_integral_mcse']:.3f}; "
            f"sample kurtosis {v['mean']:.3f} +/- {v['mcse']:.3f}"
        )
    for count, per in tolerance.items():
        print(f"  N={count}: " + ", ".join(
            f"lag {lag}: sd {e['sd_single']:.2f} (estimate {e['mean_estimate']:.2f}, "
            f"resolved {e['resolved_at_two_sd']})"
            for lag, e in per.items()))
    print(f"  central: measured {central['measured_excess']:.3f} +/- {central['mcse']:.3f}, closed form {central['closed_form']:.3f}")
    print(f"wrote results/dd_gaussianity.json and {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
