"""How far down in trajectory count does the panel still separate the families?

    python scripts/run_sample_size_study.py
    python scripts/run_sample_size_study.py --quick

Writes ``results/select_sample_size.json`` and the macros in
``paper/sections/numbers_sample_size.tex``, and also regenerates the transfer
macros in ``paper/sections/numbers_pooled.tex`` fields that the supplement
appendix needs (grid seed, ridge, per-cell count), so the appendix can be
checked against the files rather than against memory.

The screening grid stops at 50 trajectories per experiment and the headline
study uses 100.  A single-particle tracking experiment often has one.  That is
the regime a reader most likely to apply this battery is working in, and until
now the paper said nothing about it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, save_json, write_macros  # noqa: E402
from mkoif.paths import RESULTS, ensure_output_dirs  # noqa: E402
from mkoif.trajectories.sample_size import ENSEMBLE_STATISTICS, run_study  # noqa: E402


def macros(study: dict, pooled: dict | None) -> dict[str, str]:
    rows = {row["n_traj"]: row for row in study["rows"]}
    protocol = study["protocol"]
    out = {
        "SelSizeT": str(protocol["n_step"]),
        "SelSizeAlpha": f"{protocol['alpha']:.2f}",
        "SelSizePerFamily": str(protocol["n_experiments_per_family"]),
        "SelSizeBootstrap": protocol["interval"].split()[-2],
        "SelSizeSmallest": str(min(rows)),
        "SelSizeLargest": str(max(rows)),
        "SelSizeMinFeatures": str(len(rows[min(rows)]["features_declared"])),
        "SelSizeKurtosisN": str(ENSEMBLE_STATISTICS["kurtosis"]),
    }
    for n_traj in (1, 2, 10, 100):
        if n_traj not in rows:
            continue
        row = rows[n_traj]
        tag = {1: "One", 2: "Two", 10: "Ten", 100: "Hundred"}[n_traj]
        out[f"SelSizePanel{tag}"] = f"{row['panel']:.3f}"
        out[f"SelSizePanelLo{tag}"] = f"{row['panel_low']:.3f}"
        out[f"SelSizePanelHi{tag}"] = f"{row['panel_high']:.3f}"
        out[f"SelSizeSingle{tag}"] = f"{row['best_single']:.3f}"
        out[f"SelSizeMsd{tag}"] = f"{row['msd_only']:.3f}"
    one = rows[min(rows)]
    out["SelSizeSingleNameOne"] = one["best_single_name"].replace("_", " ")
    out["SelSizeEaAvail"] = f"{100 * one['feature_availability']['ea_slope']:.1f}\\,\\%"
    # The stored transform_gain compares the two panels on different rows, and at
    # N = 1 the untransformed fit fails numerically (sample_size_diagnostics.py),
    # so it is recorded but not quoted.
    out["SelSizeDeclarationsHold"] = "yes" if study["declarations_all_hold"] else "no"
    # Experiments whose ageing ratio is not finite (a trajectory that does not
    # move in one of its two windows) are dropped; the text states how many.
    total = 4 * protocol["n_experiments_per_family"]
    out["SelSizeTotal"] = str(total)
    for n_traj, tag in ((1, "One"), (2, "Two"), (5, "Five")):
        if n_traj in rows:
            out[f"SelSizeKept{tag}"] = str(rows[n_traj]["n_kept"])
    full = [n for n in sorted(rows) if rows[n]["n_kept"] == total]
    if full:
        out["SelSizeFullFrom"] = str(full[0])

    if pooled:
        out["SelPooledSeed"] = str(pooled["protocol"]["seed"])
        out["SelPooledPerCell"] = str(
            pooled["protocol"]["n_experiments_per_family_per_condition"]
        )
        out["SelPooledRidge"] = "10^{-6}"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument(
        "--macros",
        action="store_true",
        help="rewrite the macros from the stored results/select_sample_size.json without rerunning",
    )
    args = parser.parse_args()
    ensure_output_dirs()

    if args.macros:
        study = json.loads((RESULTS / "select_sample_size.json").read_text(encoding="utf-8"))
        pooled_path = RESULTS / "select_pooled.json"
        pooled = json.loads(pooled_path.read_text(encoding="utf-8")) if pooled_path.exists() else None
        path = write_macros(
            "numbers_sample_size.tex", macros(study, pooled), "scripts/run_sample_size_study.py"
        )
        print(f"wrote {path.name} from the stored results")
        return 0

    study = run_study(
        sizes=(1, 5, 100) if args.quick else None or (1, 2, 5, 10, 20, 50, 100),
        n_experiments=40 if args.quick else 240,
        n_bootstrap=50 if args.quick else 200,
        seed=args.seed,
    )
    study["environment"] = environment_record(seed=args.seed, quick=args.quick)
    save_json("select_sample_size.json", study)

    pooled_path = RESULTS / "select_pooled.json"
    pooled = json.loads(pooled_path.read_text(encoding="utf-8")) if pooled_path.exists() else None
    path = write_macros(
        "numbers_sample_size.tex", macros(study, pooled), "scripts/run_sample_size_study.py"
    )
    print(f"wrote results/select_sample_size.json and {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
