"""Which experiments the small-N panels exclude, and what the single-trajectory panel recognises.

    python scripts/sample_size_diagnostics.py           # about a minute
    python scripts/sample_size_diagnostics.py --macros  # macros from the stored results

``scripts/run_sample_size_study.py`` fits the panel to the logarithm of the
ageing ratio and drops the experiments whose features are not finite.  This
script reruns its N = 1, 2 and 5 experiments with the same seeds (checking the
stored balanced accuracies first) and records, for the manuscript (Sec. 8.1,
S4.2):

* the excluded experiments by family and by cause.  The ageing ratio is
  mean(aged^2) / max(mean(fresh^2), 1e-300), with ``aged`` the displacement
  over the later window [T/4, 3T/8] and ``fresh`` over the initial window
  [0, T/8].  Its logarithm is not finite when no trajectory of the experiment
  moves in the later window; the kurtosis (N >= 3) is undefined when the
  displacements over [T/2, T] do not vary across trajectories.
* the experiments whose initial window does not move: their ratio is finite but
  of order 1e300 (the floor of the denominator), and they are kept.
* at N = 1, the out-of-fold confusion matrix of the panel, with the folds of the
  study, and what the panel fitted to the untransformed ratio predicts.

Writes ``results/select_sample_size_diagnostics.json`` and
``paper/sections/numbers_sample_size_diagnostics.tex``.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, load_json, save_json, write_macros  # noqa: E402
from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.trajectories.sample_size import (  # noqa: E402
    ENSEMBLE_STATISTICS,
    _balanced_accuracy,
    _out_of_fold,
    simulate_raw,
    transformed,
    usable_features,
)
from mkoif.trajectories.select import FAMILIES, FEATURES  # noqa: E402

RESULT = "select_sample_size_diagnostics.json"
STUDY = "select_sample_size.json"
SCRIPT = "scripts/sample_size_diagnostics.py"
SIZES = (1, 2, 5)
#: A ratio above this is the 1e-300 floor of the denominator at work.
FLOOR_SIGNATURE = 1e200


def _by_family(mask: np.ndarray, y: np.ndarray) -> dict[str, int]:
    return {name: int(np.sum(mask & (y == index))) for index, name in enumerate(FAMILIES)}


def diagnose(n_traj: int, protocol: dict, stored_panel: float) -> dict:
    seed = protocol["seed"]
    root = np.random.SeedSequence([seed, n_traj])
    x_raw, y = simulate_raw(
        root.spawn(len(FAMILIES)), protocol["n_experiments_per_family"], n_traj,
        protocol["n_step"], protocol["alpha"], protocol["sigma_loc"],
    )
    x_all = transformed(x_raw)
    declared = usable_features(n_traj)
    columns = [FEATURES.index(name) for name in declared]
    finite = np.isfinite(x_all[:, columns])
    keep = np.all(finite, axis=1)

    prediction = _out_of_fold(x_all[:, columns][keep], y[keep], np.random.default_rng(seed + 1))
    panel = _balanced_accuracy(y[keep], prediction)
    if abs(panel - stored_panel) > 1e-12:
        raise SystemExit(f"N={n_traj}: panel {panel} differs from results/{STUDY} ({stored_panel})")

    ageing = x_raw[:, FEATURES.index("ageing")]
    aged_frozen = ageing == 0.0
    fresh_frozen = ageing > FLOOR_SIGNATURE
    causes = {}
    for name in declared:
        column = FEATURES.index(name)
        causes[name] = _by_family(~np.isfinite(x_all[:, column]) & ~keep, y)
    record = {
        "n_traj": n_traj,
        "features_declared": list(declared),
        "panel": panel,
        "n_kept": int(keep.sum()),
        "excluded_by_family": _by_family(~keep, y),
        "excluded_by_feature_and_family": causes,
        "later_window_immobile_by_family": _by_family(aged_frozen, y),
        "initial_window_immobile_kept_by_family": _by_family(fresh_frozen & keep, y),
    }
    if n_traj == 1:
        y_kept = y[keep]
        matrix = np.zeros((len(FAMILIES), len(FAMILIES)), dtype=int)
        for true, predicted in zip(y_kept, prediction):
            matrix[true, predicted] += 1
        ctrw = FAMILIES.index("CTRW")
        hits = (y_kept == ctrw) & (prediction == ctrw)
        record["confusion_matrix"] = {
            "rows_true_columns_predicted": list(FAMILIES),
            "counts": matrix.tolist(),
        }
        record["ctrw_kept"] = int(np.sum(y_kept == ctrw))
        record["ctrw_correct"] = int(hits.sum())
        record["ctrw_correct_with_initial_window_immobile"] = int(np.sum(hits & fresh_frozen[keep]))
        record["recall_by_family"] = {
            name: float(matrix[i, i] / matrix[i].sum()) for i, name in enumerate(FAMILIES)
        }
        # The panel on the untransformed ratio, rows and folds as in the study.
        raw = x_raw[:, columns]
        keep_raw = np.all(np.isfinite(raw), axis=1)
        with warnings.catch_warnings(record=True) as caught, np.errstate(all="warn"):
            warnings.simplefilter("always")
            raw_prediction = _out_of_fold(raw[keep_raw], y[keep_raw], np.random.default_rng(seed + 1))
        record["untransformed_panel"] = {
            "n_rows": int(keep_raw.sum()),
            "balanced_accuracy": _balanced_accuracy(y[keep_raw], raw_prediction),
            "predicted_by_family": {
                name: int(np.sum(raw_prediction == i)) for i, name in enumerate(FAMILIES)
            },
            "largest_ratio": float(np.max(ageing[keep_raw])),
            "numerical_warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught}),
        }
    return record


def macros(payload: dict) -> dict[str, str]:
    rows = {row["n_traj"]: row for row in payload["rows"]}
    one = rows[1]
    out = {
        "SelDiagExclOne": str(sum(rows[1]["excluded_by_family"].values())),
        "SelDiagExclTwo": str(sum(rows[2]["excluded_by_family"].values())),
        "SelDiagExclFive": str(sum(rows[5]["excluded_by_family"].values())),
        "SelDiagExclFiveKurtosis": str(sum(rows[5]["excluded_by_feature_and_family"]["kurtosis"].values())),
        "SelDiagCtrwKeptOne": str(one["ctrw_kept"]),
        "SelDiagCtrwHitsOne": str(one["ctrw_correct"]),
        "SelDiagFreshFrozenOne": str(sum(one["initial_window_immobile_kept_by_family"].values())),
        "SelDiagRawRowsOne": str(one["untransformed_panel"]["n_rows"]),
        "SelDiagEbN": str(ENSEMBLE_STATISTICS["log_eb"]),
    }
    later = rows[5]["later_window_immobile_by_family"]
    out["SelDiagExclFiveAgeing"] = str(sum(later.values()))
    return out


def write_outputs(payload: dict) -> None:
    path = write_macros("numbers_sample_size_diagnostics.tex", macros(payload), SCRIPT)
    print(f"wrote {path.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--macros", action="store_true", help="rewrite the macros from the stored results")
    args = parser.parse_args()
    ensure_output_dirs()
    if args.macros:
        write_outputs(load_json(RESULT))
        return 0
    study = load_json(STUDY)
    protocol = dict(study["protocol"])
    protocol.setdefault("seed", 20260825)
    stored = {row["n_traj"]: row["panel"] for row in study["rows"]}
    rows = [diagnose(n_traj, protocol, stored[n_traj]) for n_traj in SIZES]
    for row in rows:
        excluded = row["excluded_by_family"]
        others = {name: count for name, count in excluded.items() if name != "CTRW" and count}
        if others:
            raise SystemExit(f"N={row['n_traj']}: exclusions outside CTRW: {others}")
        print(f"N={row['n_traj']}: kept {row['n_kept']}, excluded {excluded}")
    payload = {
        "study": f"results/{STUDY}",
        "protocol": protocol,
        "ageing_ratio": "mean(aged^2) / max(mean(fresh^2), 1e-300); aged over [T/4, 3T/8], fresh over [0, T/8]",
        "rows": rows,
        "environment": environment_record(seed=protocol["seed"]),
    }
    save_json(RESULT, payload)
    print(f"wrote results/{RESULT}")
    write_outputs(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
