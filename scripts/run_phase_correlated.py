"""Does the 2S2P1D phase rejection survive correlated measurement error?

    python scripts/run_phase_correlated.py
    python scripts/run_phase_correlated.py --quick

Writes ``results/viscoelastic_phase_correlated.json`` and the generated macros
in ``paper/sections/numbers_phase_correlated.tex``.

The band test assumes independent errors twice: in the ensemble it draws and in
the reference distribution of its statistic.  The robustness study shows that
correlated error inflates the false-rejection rate of a springpot fit several
fold, so a verdict that matters has to be re-taken under the error structure it
will meet.  Here the ensemble, the band and the threshold are all built with
correlated error, and the threshold is simulated under the null in which the
fitted operator is true -- nothing is assumed about the statistic's
distribution.

**What this driver is not.**  Each row is a verdict on *one* sweep, and a single
verdict cannot measure a level however carefully its threshold is built.  The
springpot row was described here as a control that must pass, and that
description was wrong twice over.  A 2S2P1D represents the springpot curve well
-- chi-square per degree of freedom 0.80 fitting both channels, and the phase
predicted from the magnitude alone to 0.7 degrees, below the measurement
uncertainty -- so a rejection there is a false rejection and not power; and with
one draw scored against a threshold estimated from twenty null replicates,
neither reading is supported by the number in front of it.

The rates that decide the question are in
:mod:`mkoif.viscoelastic.calibration`, which repeats the whole construction over
independent sweeps and reports how often it rejects the operator that generated
the data.  This driver is retained for the worked single-sweep example, and its
macros are deliberately not cited in the manuscript.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, save_json, write_macros  # noqa: E402
from mkoif.paths import SYNTHETIC_DATA, ensure_output_dirs  # noqa: E402
from mkoif.viscoelastic import synthetic as syn  # noqa: E402
from mkoif.viscoelastic.data import MasterCurve, master_curve_from_model  # noqa: E402
from mkoif.viscoelastic.falsifiers import phase_band_test_correlated  # noqa: E402

#: 0.25 decades is where the robustness sweep found the worst inflation for a
#: springpot fit; 1.0 is a slow drift.  Both are declared before running.
CORRELATIONS = (0.25, 1.0)


def macros(study: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    worst = None
    for entry in study["binder"]:
        tag = "Short" if entry["correlation_decades"] < 0.5 else "Long"
        out[f"VePhaseCorr{tag}Rho"] = f"{entry['correlation_decades']:g}"
        out[f"VePhaseCorr{tag}Cover"] = f"{100 * entry['band_coverage']:.0f}"
        out[f"VePhaseCorr{tag}Chi"] = f"{entry['chi_square']:.0f}"
        out[f"VePhaseCorr{tag}Thresh"] = f"{entry['simulated_threshold']:.0f}"
        out[f"VePhaseCorr{tag}P"] = (
            f"{entry['p_value']:.3f}" if entry["p_value"] > 0 else f"$<${1.0 / entry['n_null']:.3f}"
        )
        out[f"VePhaseCorr{tag}Verdict"] = "rejected" if not entry["passed"] else "consistent"
        if worst is None or entry["p_value"] > worst:
            worst = entry["p_value"]
    out["VePhaseCorrWorstP"] = f"{worst:.3f}" if worst else "0.000"
    out["VePhaseCorrSurvives"] = (
        "yes" if all(not entry["passed"] for entry in study["binder"]) else "no"
    )
    out["VePhaseCorrNNull"] = str(study["binder"][0]["n_null"])
    out["VePhaseCorrNEnsemble"] = str(study["binder"][0]["n_ensemble"])
    control = study["control"]
    if control:
        out["VePhaseCorrControlCover"] = f"{100 * control[0]['band_coverage']:.0f}"
        out["VePhaseCorrControlVerdict"] = "consistent" if control[0]["passed"] else "rejected"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=20260816)
    args = parser.parse_args()
    ensure_output_dirs()

    sizes = dict(n_bootstrap=20, n_null=20) if args.quick else dict(n_bootstrap=100, n_null=100)
    correlations = (CORRELATIONS[0],) if args.quick else CORRELATIONS

    # The stored curves carry *independent* noise.  Scoring them against a null
    # simulated with correlated noise would compare two different experiments
    # and, as the control immediately shows, reject the control.  The question
    # is what happens if the measurement itself has correlated error, so the
    # data are regenerated from the same truths with that structure.
    reference = MasterCurve.from_csv(SYNTHETIC_DATA / "binder_master_curve.csv")
    truths = {"binder": syn.REFERENCE_BINDER, "control": syn.REFERENCE_SPRINGPOT}

    started = time.perf_counter()
    results: dict[str, list[dict]] = {"binder": [], "control": []}
    for label, truth in truths.items():
        for correlation in correlations:
            curve = master_curve_from_model(
                truth,
                reference.omega,
                rel_sigma=float(np.median(reference.rel_sigma)),
                label=f"{label}-correlated",
            ).with_correlated_noise(np.random.default_rng(args.seed + 7), correlation)
            outcome = phase_band_test_correlated(
                curve,
                correlation_decades=correlation,
                rng=np.random.default_rng(args.seed),
                **sizes,
            )
            results[label].append(outcome.summary())
            print(f"  {label:8s} rho={correlation:4.2f}: {outcome.headline}", flush=True)
            print(
                f"           passed={outcome.passed}  p={outcome.p_value:.3f}  "
                f"null median chi-square {outcome.detail['null_median_chi_square']:.1f}",
                flush=True,
            )
        if label == "control" and args.quick:
            break

    payload = {
        **results,
        "protocol": {
            "seed": args.seed,
            "correlation_decades": list(correlations),
            "declared_before_running": True,
            **sizes,
        },
        "environment": environment_record(seed=args.seed, quick=args.quick),
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }
    save_json("viscoelastic_phase_correlated.json", payload)
    path = write_macros(
        "numbers_phase_correlated.tex", macros(payload), "scripts/run_phase_correlated.py"
    )
    print(f"wrote results/viscoelastic_phase_correlated.json and {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
