"""Lemma 1 against the Q2 simulations: Cramer--Rao bound and decorrelating frequency.

    python scripts/run_viscoelastic_theory.py

Reads ``results/viscoelastic_identifiability.json`` (written by
``scripts/run_viscoelastic_synthetic.py``) and compares, cell by cell, the
simulated spread of the springpot exponent with the closed-form Cramer--Rao
bound of :mod:`mkoif.viscoelastic.information`, and the decorrelating reference
frequency the fits report with its closed form.  The only simulation is a
recheck of the cell whose simulated spread falls furthest below the bound,
repeated with ten times the replicates on an independent stream (about half a
minute).  Writes ``results/viscoelastic_theory.json`` and the macros in
``paper/sections/numbers_viscoelastic_theory.tex``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import load_json, save_json, write_macros  # noqa: E402
from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.viscoelastic.data import log_spaced_omega  # noqa: E402
from mkoif.viscoelastic.information import (  # noqa: E402
    alpha_variance_bound,
    decorrelating_frequency,
    information_crossover_band,
    minimum_band_for_inside,
)

LABELS = ("Low", "Mid", "High")
RECHECK_SEED = 20261124
RECHECK_FACTOR = 10


def recheck_lowest_cell(result: dict, n_replicates_production: int) -> dict:
    """Repeat the cell with the lowest simulated/bound ratio with more replicates.

    A ratio below one is a sampling fluctuation of the simulated spread, not a
    violation of the bound, if the same production estimator run on many more
    replicates returns to one; this measures it instead of arguing it.
    """
    from mkoif.viscoelastic.identifiability import OMEGA_REF, replicate_fits
    from mkoif.viscoelastic.models import Springpot
    from mkoif.viscoelastic.synthetic import REFERENCE_SPRINGPOT

    lowest = min(result["cells"], key=lambda row: row["ratio"])
    alpha = float(lowest["alpha"])
    band = float(lowest["bandwidth_decades"])
    truth = Springpot(
        V=REFERENCE_SPRINGPOT.magnitude_at(OMEGA_REF) / OMEGA_REF**alpha, alpha=alpha
    )
    n_replicates = RECHECK_FACTOR * n_replicates_production
    rng = np.random.default_rng(np.random.SeedSequence(RECHECK_SEED))
    cell = replicate_fits(truth, band, rng, n_replicates)
    ratio = cell["alpha_sd"] / lowest["alpha_sd_bound"]
    return {
        "alpha": alpha,
        "bandwidth_decades": band,
        "production_ratio": float(lowest["ratio"]),
        "n_replicates": n_replicates,
        "seed": RECHECK_SEED,
        "alpha_sd": float(cell["alpha_sd"]),
        "alpha_sd_bound": float(lowest["alpha_sd_bound"]),
        "ratio": float(ratio),
        "monte_carlo_relative_se": 1.0 / math.sqrt(2.0 * (n_replicates - 1)),
    }


def binder_local_slope(band_decades: float) -> dict:
    """Range of d log|G*| / d log w of the reference binder over a centred band."""
    from mkoif.viscoelastic.identifiability import OMEGA_REF
    from mkoif.viscoelastic.synthetic import REFERENCE_BINDER

    omega = log_spaced_omega(band_decades, 50, OMEGA_REF)
    slope = REFERENCE_BINDER.local_slope(omega)
    return {
        "band_decades": band_decades,
        "slope_max": float(slope.max()),
        "slope_min": float(slope.min()),
        "factor": float(slope.max() / slope.min()),
    }


def compare(identifiability: dict) -> dict:
    protocol = identifiability["protocol"]
    sigma = float(protocol["rel_sigma"])
    per_decade = int(protocol["points_per_decade"])
    rows = []
    by_alpha = {}
    for key, block in sorted(identifiability["by_alpha"].items(), key=lambda item: float(item[0])):
        alpha = float(key)
        bands, simulated, bounds = [], [], []
        for cell in block["cells"]:
            band = float(cell["bandwidth_decades"])
            centre = math.sqrt(cell["omega_min_rad_s"] * cell["omega_max_rad_s"])
            omega = log_spaced_omega(band, per_decade, centre)
            bound = math.sqrt(alpha_variance_bound(alpha, omega, sigma))
            star = decorrelating_frequency(alpha, omega)
            stored = float(cell["decorrelating_omega_ref_rad_s"])
            rows.append(
                {
                    "alpha": alpha,
                    "bandwidth_decades": band,
                    "n_points": int(omega.size),
                    "alpha_sd_simulated": float(cell["alpha_sd"]),
                    "alpha_sd_bound": bound,
                    "ratio": float(cell["alpha_sd"]) / bound,
                    "omega_star_formula": star,
                    "omega_star_fits": stored,
                    "omega_star_relative_difference": stored / star - 1.0,
                    "omega_star_inside": bool(cell["omega_min_rad_s"] <= star <= cell["omega_max_rad_s"]),
                }
            )
            bands.append(band)
            simulated.append(float(cell["alpha_sd"]))
            bounds.append(bound)
        by_alpha[key] = {
            "simulated_slope": float(np.polyfit(np.log(bands), np.log(simulated), 1)[0]),
            "bound_slope": float(np.polyfit(np.log(bands), np.log(bounds), 1)[0]),
            "crossover_band_decades": information_crossover_band(alpha),
            "minimum_band_for_inside_decades": minimum_band_for_inside(alpha),
            "omega_star_shift_decades": 0.5 * math.pi / math.tan(math.pi * alpha) / math.log(10.0),
        }
    ratios = np.array([row["ratio"] for row in rows])
    return {
        "protocol": {
            "source": "results/viscoelastic_identifiability.json",
            "rel_sigma": sigma,
            "points_per_decade": per_decade,
            "error_model": "independent multiplicative log-normal error on G' and G''",
        },
        "cells": rows,
        "by_alpha": by_alpha,
        "summary": {
            "n_cells": int(ratios.size),
            "ratio_min": float(ratios.min()),
            "ratio_max": float(ratios.max()),
            "cells_within_five_percent": int(np.sum(np.abs(ratios - 1.0) <= 0.05)),
            "omega_star_max_relative_difference": float(
                max(abs(row["omega_star_relative_difference"]) for row in rows)
            ),
            "cells_with_omega_star_outside": int(sum(not row["omega_star_inside"] for row in rows)),
        },
    }


def macros(result: dict, reference_alpha: str) -> dict[str, str]:
    summary = result["summary"]
    keys = sorted(result["by_alpha"], key=float)
    values = {
        "VeLemCells": str(summary["n_cells"]),
        "VeLemRatioMin": f"{summary['ratio_min']:.2f}",
        "VeLemRatioMax": f"{summary['ratio_max']:.2f}",
        "VeLemWithinFive": str(summary["cells_within_five_percent"]),
        "VeLemStarDev": f"{100 * summary['omega_star_max_relative_difference']:.1f}",
        "VeLemOutsideCells": str(summary["cells_with_omega_star_outside"]),
    }
    for label, key in zip(LABELS, keys):
        block = result["by_alpha"][key]
        values[f"VeLemAlpha{label}"] = f"{float(key):.1f}"
        values[f"VeLemSlope{label}"] = f"{block['simulated_slope']:+.2f}"
        values[f"VeLemBoundSlope{label}"] = f"{block['bound_slope']:+.2f}"
        values[f"VeLemCross{label}"] = f"{block['crossover_band_decades']:.1f}"
        values[f"VeLemInside{label}"] = f"{block['minimum_band_for_inside_decades']:.2f}"
        values[f"VeLemShift{label}"] = f"{block['omega_star_shift_decades']:+.2f}"
    reference_rows = [
        row for row in result["cells"] if math.isclose(row["alpha"], float(reference_alpha))
    ]
    narrow = min(reference_rows, key=lambda row: row["bandwidth_decades"])
    values["VeLemOmegaStarRef"] = f"{narrow['omega_star_formula']:.1f}"
    # Monte Carlo precision of each simulated/bound ratio, and how many fall
    # below one, so a ratio under the bound is read as what it is.
    values["VeLemMcse"] = f"{100 * summary['monte_carlo_relative_se']:.1f}"
    values["VeLemBelowOne"] = str(summary["cells_below_one"])
    recheck = result.get("recheck")
    if recheck:
        values["VeLemRecheckAlpha"] = f"{recheck['alpha']:.1f}"
        values["VeLemRecheckBand"] = f"{recheck['bandwidth_decades']:.0f}"
        values["VeLemRecheckN"] = str(recheck["n_replicates"])
        values["VeLemRecheckRatio"] = f"{recheck['ratio']:.2f}"
        values["VeLemRecheckMcse"] = f"{100 * recheck['monte_carlo_relative_se']:.1f}"
    slope = result.get("binder_slope")
    if slope:
        values["VeBinderSlopeBand"] = f"{slope['band_decades']:.0f}"
        values["VeBinderSlopeMax"] = f"{slope['slope_max']:.2f}"
        values["VeBinderSlopeMin"] = f"{slope['slope_min']:.2f}"
        values["VeBinderSlopeFactor"] = f"{slope['factor']:.0f}"
    return values


def main() -> int:
    ensure_output_dirs()
    identifiability = load_json("viscoelastic_identifiability.json")
    reference_alpha = "0.60" if "0.60" in identifiability["by_alpha"] else next(iter(identifiability["by_alpha"]))
    result = compare(identifiability)
    n_production = int(identifiability["protocol"]["n_replicates"])
    ratios = np.array([row["ratio"] for row in result["cells"]])
    result["summary"]["monte_carlo_relative_se"] = 1.0 / math.sqrt(2.0 * (n_production - 1))
    result["summary"]["cells_below_one"] = int(np.sum(ratios < 1.0))
    print("rechecking the lowest cell with more replicates", flush=True)
    result["recheck"] = recheck_lowest_cell(result, n_production)
    result["binder_slope"] = binder_local_slope(max(cell["bandwidth_decades"] for cell in result["cells"]))
    save_json("viscoelastic_theory.json", result)
    path = write_macros(
        "numbers_viscoelastic_theory.tex", macros(result, reference_alpha), "scripts/run_viscoelastic_theory.py"
    )
    summary = result["summary"]
    print(
        f"simulated/bound sd ratio in [{summary['ratio_min']:.3f}, {summary['ratio_max']:.3f}] over "
        f"{summary['n_cells']} cells ({summary['cells_within_five_percent']} within 5 %); "
        f"w* formula vs fits: max {100 * summary['omega_star_max_relative_difference']:.2f} %; "
        f"w* outside the band in {summary['cells_with_omega_star_outside']} cells"
    )
    print(f"wrote results/viscoelastic_theory.json and {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
