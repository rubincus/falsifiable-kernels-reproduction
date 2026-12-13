"""Type I and power of falsifier 1, with a Monte Carlo test that can reach 1 %.

    python scripts/run_sequential_mc.py --pilot          # time one realisation
    python scripts/run_sequential_mc.py --arm a          # type I, independent error
    python scripts/run_sequential_mc.py --arm b          # type I, correlated error
    python scripts/run_sequential_mc.py --arm c          # power against inertia
    python scripts/run_sequential_mc.py --arm d          # design sensitivity
    python scripts/run_sequential_mc.py                  # all four, in that order

Writes one ``results/sequential_mc_<arm>.json`` per arm, each carrying every
realisation's seed, statistic, replicate count, exceedances, p-value and
decision, so the supplement can be built from the file rather than from a
summary.  ``--macros`` then folds the finished arms into
``paper/sections/numbers_sequential_mc.tex``.

The previous calibration reported "0 % false rejections at the 1 % level" from
25 null replicates.  With 25 replicates the smallest attainable Monte Carlo
p-value is 1/26, so that test could not reject at any level below 3.8 %: the
result was a property of the replicate count.  Twenty external realisations
could not have caught it either -- 0/20 is consistent with a true rate of 5 %
more than a third of the time.

The arms differ only in what generates the data.  (a) and (b) draw from the
operator under test, so every rejection is false and the rate is the level.  (c)
draws from a sweep contaminated by instrument inertia, which no relaxation
operator can produce, so the rate is power -- reported beside the level because a
test that reaches nominal level by never rejecting has been disabled rather than
repaired.  (d) repeats (a) across the measurement designs of the A6 sweep, since
a level that holds only at one bandwidth is not a level.

Budgets differ by arm for a reason worth stating.  (a) and (b) use B = 999
because (B+1)*alpha = 10 is an integer, the condition for exactness.  (c) and (d)
use B = 499, which is exact on the same criterion ((B+1)*alpha = 5) and half the
cost: their statistics are extreme, so sequential stopping rarely helps and the
budget is actually spent.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, write_macros  # noqa: E402
from mkoif.paths import RESULTS, ensure_output_dirs  # noqa: E402
from mkoif.viscoelastic import synthetic as syn  # noqa: E402
from mkoif.viscoelastic.data import log_spaced_omega  # noqa: E402
from mkoif.viscoelastic.sequential_mc import (  # noqa: E402
    ALPHA,
    chance_misses,
    design_summary,
    pilot,
    reference_grid,
    run_arm,
    wilson,
)

#: Measurement designs for arm (d): the A6 bandwidth axis crossed with sampling
#: density.  Declared here, before running.
DESIGN_DECADES = (2.0, 3.0, 4.0, 5.0, 6.0)
DESIGN_PER_DECADE = (5, 10, 20)

ARMS = ("a", "b", "c", "d")


def _path(arm: str) -> Path:
    return RESULTS / f"sequential_mc_{arm}.json"


def run_type_one(arm: str, error_model: str, n_realisations: int, seed: int) -> dict:
    return run_arm(
        f"({arm}) type I, {error_model}",
        syn.REFERENCE_BINDER,
        error_model,
        n_realisations,
        master_seed=seed,
        b_max=999,
        h_stop=10,
    )


def run_power(n_realisations: int, seed: int) -> dict:
    return run_arm(
        "(c) power vs inertia",
        syn.REFERENCE_BINDER,
        "independent",
        n_realisations,
        master_seed=seed,
        inertia_fraction=0.25,
        b_max=499,
        h_stop=5,
    )


def run_design(n_realisations: int, seed: int, progress: bool = True) -> dict:
    """Arm (d): the same level measurement across measurement designs."""
    started = time.perf_counter()
    _, rel_sigma = reference_grid()
    centre = float(np.sqrt(reference_grid()[0][0] * reference_grid()[0][-1]))
    cells = []
    for decades in DESIGN_DECADES:
        for per_decade in DESIGN_PER_DECADE:
            omega = log_spaced_omega(decades, per_decade, centre)
            outcome = run_arm(
                f"(d) {decades:.0f} dec x {per_decade}/dec",
                syn.REFERENCE_BINDER,
                "independent",
                n_realisations,
                master_seed=seed + int(10 * decades) + per_decade,
                omega=omega,
                rel_sigma=rel_sigma,
                b_max=499,
                h_stop=5,
                progress=False,
            )
            outcome["decades"] = decades
            outcome["points_per_decade"] = per_decade
            outcome["n_points"] = int(omega.size)
            cells.append(outcome)
            if progress:
                print(
                    f"  (d) {decades:.0f} dec x {per_decade:2d}/dec ({omega.size:3d} pts): "
                    f"{100 * outcome['rate']:5.1f} % "
                    f"[{100 * outcome['wilson95'][0]:.1f}, {100 * outcome['wilson95'][1]:.1f}]",
                    flush=True,
                )
    rates = np.array([cell["rate"] for cell in cells])
    return {
        "label": "(d) design sensitivity",
        "cells": cells,
        "summary": design_summary(cells),
        "alpha": ALPHA,
        "n_realisations_per_cell": n_realisations,
        "rate_min": float(rates.min()),
        "rate_max": float(rates.max()),
        "cells_covering_alpha": int(
            sum(cell["wilson95"][0] <= ALPHA <= cell["wilson95"][1] for cell in cells)
        ),
        "n_cells": len(cells),
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }


def macros() -> dict[str, str]:
    out: dict[str, str] = {"VeMcAlpha": f"{100 * ALPHA:g}"}
    for arm, prefix in (("a", "Indep"), ("b", "Corr"), ("c", "Power")):
        path = _path(arm)
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        out[f"VeMc{prefix}N"] = str(data["n_realisations"])
        out[f"VeMc{prefix}B"] = str(data["b_max"])
        out[f"VeMc{prefix}Stop"] = str(data["h_stop"])
        out[f"VeMc{prefix}Rate"] = f"{100 * data['rate']:.1f}"
        out[f"VeMc{prefix}Lo"] = f"{100 * data['wilson95'][0]:.1f}"
        out[f"VeMc{prefix}Hi"] = f"{100 * data['wilson95'][1]:.1f}"
        out[f"VeMc{prefix}Reps"] = f"{data['replicates_mean']:.0f}"
        out[f"VeMc{prefix}RepsMedian"] = f"{data['replicates_median']:.0f}"
    path = _path("a")
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        covers = data["wilson95"][0] <= ALPHA <= data["wilson95"][1]
        out["VeMcCalibrated"] = "yes" if covers else "no"
        out["VeMcSaved"] = f"{data['n_realisations'] * data['b_max'] / max(data['replicates_total'], 1):.0f}"
    path = _path("d")
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        out["VeMcDesignCells"] = str(data["n_cells"])
        out["VeMcDesignPerCell"] = str(data["n_realisations_per_cell"])
        out["VeMcDesignMin"] = f"{100 * data['rate_min']:.1f}"
        out["VeMcDesignMax"] = f"{100 * data['rate_max']:.1f}"
        out["VeMcDesignCovering"] = str(data["cells_covering_alpha"])
        # The pooled rate below mixes the two-decade cells with the rest; the
        # text quotes the designs of three decades and more apart from two.
        for tag, keep in (("Two", lambda d: d < 2.5), ("AboveTwo", lambda d: d >= 2.5)):
            group = [cell for cell in data["cells"] if keep(cell["decades"])]
            rejections = sum(cell["rejections"] for cell in group)
            total = sum(cell["n_realisations"] for cell in group)
            low, high = wilson(rejections, total)
            out[f"VeMcDesign{tag}Rej"] = str(rejections)
            out[f"VeMcDesign{tag}N"] = str(total)
            out[f"VeMcDesign{tag}Rate"] = f"{100 * rejections / total:.2f}"
            out[f"VeMcDesign{tag}Lo"] = f"{100 * low:.2f}"
            out[f"VeMcDesign{tag}Hi"] = f"{100 * high:.2f}"
            # Observed rate over the declared level, as the text quotes it.
            out[f"VeMcDesign{tag}Ratio"] = f"{rejections / total / ALPHA:.1f}"
        summary = data.get("summary")
        if summary:
            # The aggregate is the number the text may quote; a single cell is
            # not, because one cell in fifteen misses by chance.
            out["VeMcDesignPooled"] = f"{100 * summary['pooled_rate']:.1f}"
            out["VeMcDesignPooledLo"] = f"{100 * summary['pooled_wilson95'][0]:.1f}"
            out["VeMcDesignPooledHi"] = f"{100 * summary['pooled_wilson95'][1]:.1f}"
            out["VeMcDesignPooledCovers"] = "yes" if summary["pooled_covers_alpha"] else "no"
            out["VeMcDesignMissed"] = str(summary["cells_missing_alpha"])
            # Recomputed from the cells rather than read from the stored summary,
            # which predates the exact (discrete Wilson) expectation.
            missed = [
                cell
                for cell in data["cells"]
                if not (cell["wilson95"][0] <= ALPHA <= cell["wilson95"][1])
            ]
            expected, same_band = chance_misses(data["cells"], ALPHA, missed)
            out["VeMcDesignMissedExpected"] = f"{expected:.1f}"
            out["VeMcDesignMissProb"] = f"{expected / len(data['cells']):.2f}"
            # Smallest count whose Wilson interval excludes the level, for the
            # cell size of the sweep.
            n_cell = int(data["n_realisations_per_cell"])
            out["VeMcDesignMissCount"] = str(
                next(k for k in range(n_cell + 1) if wilson(k, n_cell)[0] > ALPHA)
            )
            if same_band is not None:
                out["VeMcDesignMissedSameBand"] = f"{same_band:.2f}"
            words = {"2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six"}
            for key, entry in summary["by_bandwidth"].items():
                tag = words.get(key, key)
                # Two decimals, as for the grouped rates quoted beside them.
                out[f"VeMcDesignBand{tag}"] = f"{100 * entry['rate']:.2f}"
                out[f"VeMcDesignBand{tag}Lo"] = f"{100 * entry['wilson95'][0]:.2f}"
                out[f"VeMcDesignBand{tag}Hi"] = f"{100 * entry['wilson95'][1]:.2f}"
                out[f"VeMcDesignBand{tag}Rej"] = str(entry["rejections"])
        # The design sweep runs with a smaller budget than the level arms.
        out["VeMcDesignB"] = str(data["cells"][0]["b_max"])
        out["VeMcDesignStop"] = str(data["cells"][0]["h_stop"])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--arm", choices=ARMS, action="append")
    parser.add_argument("--macros", action="store_true")
    parser.add_argument("--realisations", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260824)
    args = parser.parse_args()
    ensure_output_dirs()

    if args.pilot:
        record = pilot()
        print(json.dumps(record, indent=1))
        print(
            f"\n  {record['seconds_per_replicate']:.3f} s per replicate; "
            f"500 realisations at ~80 replicates each is about "
            f"{500 * 80 * record['seconds_per_replicate'] / 60:.0f} minutes"
        )
        return 0

    if args.macros:
        path = write_macros("numbers_sequential_mc.tex", macros(), "scripts/run_sequential_mc.py")
        print(f"wrote {path.name}")
        return 0

    sizes = {"a": 500, "b": 200, "c": 200, "d": 100}
    for arm in args.arm or ARMS:
        count = args.realisations or sizes[arm]
        print(f"=== arm ({arm}) ===", flush=True)
        if arm == "a":
            outcome = run_type_one("a", "independent", count, args.seed)
        elif arm == "b":
            outcome = run_type_one("b", "correlated", count, args.seed + 1)
        elif arm == "c":
            outcome = run_power(count, args.seed + 2)
        else:
            outcome = run_design(count, args.seed + 3)
        outcome["environment"] = environment_record(seed=args.seed)
        _path(arm).write_text(json.dumps(outcome, indent=1, sort_keys=True), encoding="utf-8")
        if arm != "d":
            low, high = outcome["wilson95"]
            print(
                f"  -> {100 * outcome['rate']:.1f} % [{100 * low:.1f}, {100 * high:.1f}] "
                f"of {outcome['n_realisations']}, "
                f"{outcome['replicates_mean']:.0f} replicates per realisation, "
                f"{outcome['wall_clock_seconds'] / 60:.0f} min",
                flush=True,
            )
        print(f"wrote results/sequential_mc_{arm}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
