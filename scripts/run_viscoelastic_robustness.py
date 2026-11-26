"""What the case study's calibration costs if the measurement error is correlated.

    python scripts/run_viscoelastic_robustness.py
    python scripts/run_viscoelastic_robustness.py --quick

Writes ``results/viscoelastic_robustness.json`` and the generated macros in
``paper/sections/numbers_viscoelastic_robustness.tex``.

Every threshold in this package is calibrated assuming errors independent
between frequencies.  A real sweep has correlated errors.  This applies
thresholds calibrated the first way to data generated the second way, at equal
total variance, and reports the false-rejection rate a practitioner would incur.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, load_json, save_json, write_macros  # noqa: E402
from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.viscoelastic import robustness  # noqa: E402


def macros(study: dict) -> dict[str, str]:
    protocol = study["protocol"]
    out = {
        "VeRobNominal": f"{100 * protocol['level']:.0f}",
        "VeRobNRep": str(protocol["n_replicates"]),
        # One decimal: 26/400 is 6.5 %, and rounding it half-to-even to "6"
        # understated the worst cell.
        "VeRobWorst": f"{100 * study['worst_false_rejection']:.1f}",
        "VeRobInflation": f"{study['inflation_factor']:.1f}",
        "VeRobIndependent": f"{100 * study['false_rejection_at_independence']:.0f}",
        "VeRobMaxCorrelation": f"{max(protocol['correlation_decades']):.0f}",
    }
    # The cell a reader will ask about: widest band, longest correlation.
    band = max(protocol["bands_decades"])
    correlation = max(protocol["correlation_decades"])
    cell = next(
        row
        for row in study["rows"]
        if row["bandwidth_decades"] == band and row["correlation_decades"] == correlation
    )
    out["VeRobBand"] = f"{band:.0f}"
    out["VeRobSpringpot"] = f"{100 * cell['springpot_false_rejection']:.0f}"
    out["VeRobKMode"] = f"{100 * cell['k_mode_false_rejection']:.0f}"
    out["VeRobKModes"] = str(cell["k_modes"])
    # The mildest correlation that a DSR sweep would plausibly show.
    mild = min(value for value in protocol["correlation_decades"] if value > 0)
    mild_cell = next(
        row
        for row in study["rows"]
        if row["bandwidth_decades"] == band and row["correlation_decades"] == mild
    )
    out["VeRobMildCorrelation"] = f"{mild:.2f}"
    out["VeRobMildSpringpot"] = f"{100 * mild_cell['springpot_false_rejection']:.0f}"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument(
        "--macros",
        action="store_true",
        help="rewrite the macros from the stored results/viscoelastic_robustness.json without rerunning",
    )
    args = parser.parse_args()
    ensure_output_dirs()

    if args.macros:
        study = load_json("viscoelastic_robustness.json")
        path = write_macros(
            "numbers_viscoelastic_robustness.tex",
            macros(study),
            "scripts/run_viscoelastic_robustness.py",
        )
        print(f"wrote {path.name} from the stored results")
        return 0

    kwargs = (
        dict(bands=(2.0, 6.0), correlation_decades=(0.0, 1.0), n_replicates=60)
        if args.quick
        else {}
    )
    print("Robustness: thresholds calibrated for independent error, applied to correlated", flush=True)
    study = robustness.run_study(seed=args.seed, **kwargs)
    study["environment"] = environment_record(seed=args.seed, quick=args.quick)
    save_json("viscoelastic_robustness.json", study)
    path = write_macros(
        "numbers_viscoelastic_robustness.tex",
        macros(study),
        "scripts/run_viscoelastic_robustness.py",
    )
    print(
        f"worst false rejection {100 * study['worst_false_rejection']:.0f} % "
        f"against a nominal {100 * study['protocol']['level']:.0f} % "
        f"(inflation {study['inflation_factor']:.0f}x)"
    )
    print(f"wrote results/viscoelastic_robustness.json and {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
