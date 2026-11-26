"""Does the discrimination panel transfer across observation conditions?

    python scripts/run_pooled_study.py            # full grid
    python scripts/run_pooled_study.py --quick    # smoke-test sizes

Writes ``results/select_pooled.json`` and the generated macros in
``paper/sections/numbers_pooled.tex``.

The screening grid trains and evaluates within each condition, which
demonstrates conditional separability.  This trains one classifier across the
whole nuisance distribution and tests it on conditions held out entirely, which
is the claim a reader applying the battery to their own recording protocol
needs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, save_json, write_macros  # noqa: E402
from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.trajectories import pooled  # noqa: E402


def macros(study: dict) -> dict[str, str]:
    inside = study["in_distribution"]
    condition = study["leave_one_condition_out"]
    length = study["leave_one_length_out"]
    worst_fold = min(length["folds"], key=lambda fold: fold["balanced_accuracy"])
    worst_length = worst_fold["held_out"].split("=", 1)[1]
    return {
        "SelPooledNCond": str(study["protocol"]["n_conditions"]),
        "SelPooledNExp": str(study["protocol"]["n_total_experiments"]),
        "SelPooledRepeats": str(study["protocol"]["n_repeats_in_distribution"]),
        "SelPooledAcc": f"{inside['balanced_accuracy_median']:.3f}",
        "SelPooledAccLo": f"{inside['balanced_accuracy_p2p5']:.3f}",
        "SelPooledAccHi": f"{inside['balanced_accuracy_p97p5']:.3f}",
        "SelPooledEce": f"{inside['ece_median']:.3f}",
        "SelPooledLoCoAcc": f"{condition['mean_balanced_accuracy']:.3f}",
        "SelPooledLoCoMin": f"{condition['min_balanced_accuracy']:.3f}",
        "SelPooledLoCoMax": f"{condition['max_balanced_accuracy']:.3f}",
        "SelPooledLoAlphaAcc": f"{study['leave_one_alpha_out']['mean_balanced_accuracy']:.3f}",
        "SelPooledLoAlphaMin": f"{study['leave_one_alpha_out']['min_balanced_accuracy']:.3f}",
        "SelPooledLoNoiseAcc": f"{study['leave_one_noise_out']['mean_balanced_accuracy']:.3f}",
        "SelPooledLoNoiseMin": f"{study['leave_one_noise_out']['min_balanced_accuracy']:.3f}",
        "SelPooledCostCond": f"{study['transfer_cost']['condition']:+.3f}",
        "SelPooledCostAlpha": f"{study['transfer_cost']['alpha']:+.3f}",
        "SelPooledCostNoise": f"{study['transfer_cost']['noise']:+.3f}",
        "SelPooledLoLengthAcc": f"{length['mean_balanced_accuracy']:.3f}",
        "SelPooledLoLengthMin": f"{length['min_balanced_accuracy']:.3f}",
        "SelPooledLoLengthWorstT": worst_length,
        "SelPooledCostLength": f"{study['transfer_cost']['length']:+.3f}",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=20260815)
    args = parser.parse_args()
    ensure_output_dirs()

    kwargs = dict(n_experiments=6, n_repeats=5) if args.quick else {}
    print("Pooled generalisation across observation conditions", flush=True)
    study = pooled.run_study(seed=args.seed, **kwargs)
    study["environment"] = environment_record(seed=args.seed, quick=args.quick)
    save_json("select_pooled.json", study)
    path = write_macros("numbers_pooled.tex", macros(study), "scripts/run_pooled_study.py")

    inside = study["in_distribution"]["balanced_accuracy_median"]
    print(
        f"  pooled in-distribution {inside:.3f}; "
        f"leave-one-condition-out {study['leave_one_condition_out']['mean_balanced_accuracy']:.3f} "
        f"(min {study['leave_one_condition_out']['min_balanced_accuracy']:.3f}); "
        f"leave-one-alpha-out {study['leave_one_alpha_out']['mean_balanced_accuracy']:.3f}; "
        f"leave-one-noise-out {study['leave_one_noise_out']['mean_balanced_accuracy']:.3f}; "
        f"leave-one-length-out {study['leave_one_length_out']['mean_balanced_accuracy']:.3f}"
    )
    print(f"wrote results/select_pooled.json and {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
