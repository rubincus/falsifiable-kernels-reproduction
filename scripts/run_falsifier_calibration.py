"""What level does falsifier 1 actually run at, and does it keep any power?

    python scripts/run_falsifier_calibration.py
    python scripts/run_falsifier_calibration.py --quick
    python scripts/run_falsifier_calibration.py --resume     # keep the rates, redo the audits
    python scripts/run_falsifier_calibration.py --gradient   # the bandwidth check, on its own

Writes ``results/viscoelastic_falsifier_calibration.json`` and the generated
macros in ``paper/sections/numbers_falsifier_calibration.tex``; ``--gradient``
writes ``results/viscoelastic_falsifier_gradient.json`` instead and touches
nothing else.

The case study declares falsifier 1 at the 1 % level and reports a rejection of
2S2P1D on the synthetic binder.  The binder *is* a 2S2P1D, so that rejection is
false by construction and the only question is how often it happens.  This
driver answers it by drawing the sweep again, and measures power on the same
material seen through instrument inertia so that a test which stops rejecting
everything cannot be mistaken for a test that was repaired.

``--gradient`` is the check that bounds what may be concluded from the answer.
The tempting reading is that the level tracks identifiability, and the bandwidth
sweep tests it on one operator instead of inferring it from two.  It comes out
flat, so the reading does not survive and the manuscript states the narrower
claim.  It is kept as a driver because a negative result that shaped a claim has
to be reproducible too.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, write_macros  # noqa: E402
from mkoif.paths import RESULTS, ensure_output_dirs  # noqa: E402
from mkoif.viscoelastic.calibration import (  # noqa: E402
    bandwidth_gradient,
    run_study,
    simulated_null_level,
    springpot_audit,
)
from mkoif.viscoelastic.sequential_mc import wilson  # noqa: E402


def macros(study: dict) -> dict[str, str]:
    verdict = study["verdict"]
    rows = {(r["contamination"], r["ensemble_channel"]): r for r in study["rows"]}
    broken = rows[("none", "complex")]
    fixed = rows[("none", "magnitude")]
    out = {
        "VeCalNReal": str(study["protocol"]["n_realisations"]),
        "VeCalLevelNominal": f"{100 * study['protocol']['nominal_level']:g}",
        "VeCalBrokenLevel": f"{100 * verdict['published_level']:.0f}",
        "VeCalBrokenLevelLo": f"{100 * broken['band_rejection_low']:.0f}",
        "VeCalBrokenLevelHi": f"{100 * broken['band_rejection_high']:.0f}",
        "VeCalBrokenPoint": f"{100 * broken['point_rejection_rate']:.0f}",
        "VeCalFixedLevel": f"{100 * verdict['corrected_level']:.0f}",
        "VeCalFixedLevelLo": f"{100 * fixed['band_rejection_low']:.0f}",
        "VeCalFixedLevelHi": f"{100 * fixed['band_rejection_high']:.0f}",
        "VeCalBrokenPower": f"{100 * verdict['published_power']:.0f}",
        "VeCalFixedPower": f"{100 * verdict['corrected_power']:.0f}",
        "VeCalLevelRestored": "yes" if verdict["level_restored"] else "no",
        "VeCalPowerRetained": "yes" if verdict["power_retained"] else "no",
    }
    audit = study.get("springpot_audit")
    if audit:
        out["VeCalSpringpotN"] = str(audit["springpot"]["n_realisations"])
        # One decimal: the point of the comparison is the factor between this and
        # the nominal level, and rounding 2.5 to 2 hides half of it.
        out["VeCalSpringpotLevel"] = f"{100 * audit['springpot']['rejection_rate']:.1f}"
        # Its Wilson interval, so "liberal" is a measured statement.
        n_springpot = audit["springpot"]["n_realisations"]
        low, high = wilson(round(audit["springpot"]["rejection_rate"] * n_springpot), n_springpot)
        out["VeCalSpringpotLevelLo"] = f"{100 * low:.1f}"
        out["VeCalSpringpotLevelHi"] = f"{100 * high:.1f}"
        out["VeCalSpringpotPower"] = f"{100 * audit['binder']['rejection_rate']:.0f}"
        out["VeCalSpringpotChi"] = f"{audit['binder']['median_chi_square_per_dof']:.0f}"
    simulated = study.get("simulated_null")
    if simulated:
        out["VeCalSimN"] = str(simulated["n_realisations"])
        out["VeCalSimLevel"] = f"{100 * simulated['rejection_rate']:.0f}"
        out["VeCalSimLevelLo"] = f"{max(100 * simulated['rejection_low'], 0.0):.0f}"
        out["VeCalSimLevelHi"] = f"{100 * simulated['rejection_high']:.0f}"
        out["VeCalSimCover"] = f"{100 * simulated['median_band_coverage']:.0f}"
        out["VeCalSimNull"] = str(simulated["n_null"])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--realisations", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse the stored rejection rates and only add the two audits",
    )
    parser.add_argument(
        "--gradient",
        action="store_true",
        help="only run the bandwidth gradient that bounds the identifiability reading",
    )
    parser.add_argument(
        "--macros",
        action="store_true",
        help="rewrite the macros from the stored results without rerunning or rewriting them",
    )
    args = parser.parse_args()
    ensure_output_dirs()

    if args.macros:
        stored = json.loads(
            (RESULTS / "viscoelastic_falsifier_calibration.json").read_text(encoding="utf-8")
        )
        path = write_macros(
            "numbers_falsifier_calibration.tex", macros(stored), "scripts/run_falsifier_calibration.py"
        )
        print(f"wrote {path.name} from the stored results")
        return 0

    if args.gradient:
        gradient = bandwidth_gradient(
            n_realisations=10 if args.quick else 40,
            n_bootstrap=20 if args.quick else 50,
        )
        (RESULTS / "viscoelastic_falsifier_gradient.json").write_text(
            json.dumps(gradient, indent=1, sort_keys=True), encoding="utf-8"
        )
        print(
            f"  rate-spread correlation {gradient['rate_vs_spread_correlation']:+.2f}, "
            f"monotone in bandwidth: {gradient['monotone_in_bandwidth']}"
        )
        print("wrote results/viscoelastic_falsifier_gradient.json")
        return 0

    n_realisations = args.realisations or (20 if args.quick else 100)
    n_bootstrap = 40 if args.quick else 100
    stored = RESULTS / "viscoelastic_falsifier_calibration.json"
    if args.resume and stored.exists():
        study = json.loads(stored.read_text(encoding="utf-8"))
        print("  reusing the stored rejection rates")
    else:
        study = run_study(
            n_realisations=n_realisations,
            n_bootstrap=n_bootstrap,
            seed=args.seed,
        )
    if "springpot_audit" not in study:
        print("  auditing the same falsifier on an operator with no soft direction")
        study["springpot_audit"] = springpot_audit()
    if "simulated_null" not in study:
        print("  measuring the level once the threshold is simulated instead of assumed")
        study["simulated_null"] = simulated_null_level(
            n_realisations=10 if args.quick else 20
        )
    study["environment"] = environment_record(seed=args.seed, quick=args.quick)
    stored.write_text(json.dumps(study, indent=1, sort_keys=True), encoding="utf-8")
    path = write_macros(
        "numbers_falsifier_calibration.tex", macros(study), "scripts/run_falsifier_calibration.py"
    )
    verdict = study["verdict"]
    print()
    print(f"  published ensemble : level {100 * verdict['published_level']:.0f} %, "
          f"power {100 * verdict['published_power']:.0f} %")
    print(f"  corrected ensemble : level {100 * verdict['corrected_level']:.0f} %, "
          f"power {100 * verdict['corrected_power']:.0f} %")
    print(f"wrote results/viscoelastic_falsifier_calibration.json and {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
