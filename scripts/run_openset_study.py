"""Abstention, open-set metrics and a reserved falsifier evaluated on every case.

    python scripts/run_openset_study.py            # full sizes
    python scripts/run_openset_study.py --quick    # smoke-test sizes

Writes ``results/select_openset.json`` and the generated macros in
``paper/sections/numbers_openset.tex``.  Answers two defects of the closed
catalogue: that MKOIF-Select had no way to say "none of these", and that its
reserved statistic was scored only on experiments it had already classified
correctly, so it could not reject anything.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, load_json, save_json, write_macros  # noqa: E402
from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.trajectories import openset  # noqa: E402
from mkoif.trajectories.select import N_TRAJ  # noqa: E402
from mkoif.viscoelastic.sequential_mc import wilson  # noqa: E402


def macros(study: dict) -> dict[str, str]:
    primary = study["conditions"]["primary"]
    hard = study["conditions"]["hard"]
    out = {
        "SelAbstainQuantile": f"{100 * primary['protocol']['abstention_quantile']:.0f}",
        "SelAbstainRate": f"{100 * primary['closed_set']['abstention_rate']:.1f}",
        "SelOodAbstain": f"{100 * primary['open_set']['ood_abstention_rate']:.0f}",
        "SelOodForced": f"{100 * primary['open_set']['ood_forced_assignment_rate']:.0f}",
        "SelOodAuroc": f"{primary['open_set']['auroc']:.2f}",
        "SelOodAveragePrecision": f"{primary['open_set']['average_precision']:.2f}",
        "SelOodFlagged": f"{100 * primary['combined_rule']['ood_flagged_rate']:.0f}",
        "SelCatalogueFlagged": f"{100 * primary['combined_rule']['catalogue_flagged_rate']:.0f}",
        "SelReservedLevel": f"{100 * primary['protocol']['reserved_level']:.0f}",
        "SelReservedFprHit": f"{100 * primary['reserved_falsifier']['rejection_on_correct']:.1f}",
        "SelReservedOod": f"{100 * primary['reserved_falsifier']['rejection_on_ood']:.0f}",
        "SelOpenAccuracy": f"{primary['closed_set']['accuracy']:.3f}",
        "SelOpenNTest": str(primary["protocol"]["n_test_per_family"]),
        # The hard condition is where the falsifier's power is measurable.
        "SelHardT": str(hard["protocol"]["n_step"]),
        "SelHardSigma": f"{hard['protocol']['sigma_loc']:.1f}",
        "SelNoiseGainShort": f"{100 * study['noise_contrast']['noise_gain']['256']:+.0f}",
        "SelNoiseGainLong": f"{100 * study['noise_contrast']['noise_gain']['1024']:+.0f}",
        "SelShortCost": f"{100 * study['noise_contrast']['shortening_costs']['256']:+.0f}",
        "SelHardAccuracy": f"{hard['closed_set']['accuracy']:.3f}",
        "SelHardNErrors": str(hard["reserved_falsifier"]["n_errors"]),
        "SelReservedPowerErr": f"{100 * hard['reserved_falsifier']['rejection_on_errors']:.0f}",
        "SelHardReservedFprHit": f"{100 * hard['reserved_falsifier']['rejection_on_correct']:.1f}",
        "SelHardOodAuroc": f"{hard['open_set']['auroc']:.2f}",
    }
    # The design of this study, which differs from the primary classifier's.
    protocol = primary["protocol"]
    out["SelOpenNTrain"] = str(protocol["n_train_per_family"])
    out["SelOpenNCalib"] = str(protocol["n_calibration_per_family"])
    out["SelOpenNOod"] = str(protocol["n_ood_per_family"])
    out["SelOpenNTraj"] = str(N_TRAJ)
    out["SelOpenT"] = str(protocol["n_step"])
    # Accuracy on the experiments the rule keeps, and the counts behind the
    # abstention rates, as the article and the response letters quote them.
    n_catalogue = protocol["n_test_per_family"] * len(protocol.get("families", openset.FAMILIES))
    n_ood = protocol["n_ood_per_family"] * len(protocol.get("ood_families", openset.OOD_FAMILIES))
    out["SelOpenAccRetained"] = f"{primary['closed_set']['accuracy_on_retained']:.3f}"
    out["SelOpenHardAccRetained"] = f"{hard['closed_set']['accuracy_on_retained']:.3f}"
    out["SelOpenHardAbstain"] = f"{100 * hard['closed_set']['abstention_rate']:.1f}"
    out["SelOpenCatNTotal"] = str(n_catalogue)
    out["SelOpenCatNAbstain"] = str(round(primary["open_set"]["catalogue_abstention_rate"] * n_catalogue))
    out["SelOpenOodNTotal"] = str(n_ood)
    out["SelOpenOodNAbstain"] = str(round(primary["open_set"]["ood_abstention_rate"] * n_ood))
    # Counts and Wilson intervals of the reserved falsifier in both conditions:
    # the primary condition gives its level, the hard one its power.
    for tag, block in (("", primary), ("Hard", hard)):
        reserved = block["reserved_falsifier"]
        hits = round(reserved["rejection_on_correct"] * reserved["n_correct"])
        misses = round(reserved["rejection_on_errors"] * reserved["n_errors"])
        low, high = wilson(hits, reserved["n_correct"])
        out[f"Sel{tag}ReservedHitRej"] = str(hits)
        out[f"Sel{tag}ReservedNCorrect"] = str(reserved["n_correct"])
        out[f"Sel{tag}ReservedFprHitLo"] = f"{100 * low:.1f}"
        out[f"Sel{tag}ReservedFprHitHi"] = f"{100 * high:.1f}"
        low, high = wilson(misses, reserved["n_errors"])
        out[f"Sel{tag}ReservedErrRej"] = str(misses)
        out[f"Sel{tag}ReservedNErr"] = str(reserved["n_errors"])
        out[f"Sel{tag}ReservedPowerErrLo"] = f"{100 * low:.0f}"
        out[f"Sel{tag}ReservedPowerErrHi"] = f"{100 * high:.0f}"
    # LaTeX control sequences are letters only, so the retained fraction has to
    # be spelled out: \SelSelective50 would parse as \SelSelective followed by
    # a stray "50" and break every later definition in the preamble.
    words = {0.5: "Half", 0.9: "Ninety"}
    for entry in primary["closed_set"]["selective_risk"]:
        name = words.get(entry["retained_fraction"])
        if name:
            out[f"SelSelective{name}"] = f"{entry['accuracy']:.3f}"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument(
        "--macros",
        action="store_true",
        help="rewrite the macros from the stored results/select_openset.json without rerunning",
    )
    args = parser.parse_args()
    ensure_output_dirs()

    if args.macros:
        path = write_macros(
            "numbers_openset.tex", macros(load_json("select_openset.json")), "scripts/run_openset_study.py"
        )
        print(f"wrote {path.name} from the stored results")
        return 0

    sizes = (
        dict(n_train=40, n_calibration=20, n_test=20, n_ood=20)
        if args.quick
        else dict(n_train=120, n_calibration=60, n_test=90, n_ood=90)
    )
    study = openset.run_both(seed=args.seed, **sizes)
    study["environment"] = environment_record(seed=args.seed, quick=args.quick)
    save_json("select_openset.json", study)
    path = write_macros("numbers_openset.tex", macros(study), "scripts/run_openset_study.py")

    for name, block in study["conditions"].items():
        reserved = block["reserved_falsifier"]
        print(
            f"  {name:8s} accuracy {block['closed_set']['accuracy']:.3f}  "
            f"AUROC {block['open_set']['auroc']:.3f}  "
            f"abstain(OOD) {block['open_set']['ood_abstention_rate']:.2f}  "
            f"reserved: hits {reserved['rejection_on_correct']:.3f} / "
            f"errors {reserved['rejection_on_errors']:.3f} (n={reserved['n_errors']})"
        )
    print(f"wrote results/select_openset.json and {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
