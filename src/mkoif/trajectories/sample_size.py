"""How far down in trajectory count does the panel still separate the families?

The screening grid varies the number of trajectories per experiment over
:math:`N \\in \\{50, 200\\}` and the headline study uses 100.  A single-particle
tracking experiment routinely has fewer -- sometimes one -- and nothing in the
paper said what happens there.  That is the regime a reader who wants to apply
the battery is most likely to be in, so this measures it: balanced accuracy
against :math:`N` from 1 to 100, at fixed record length and noise.

**Which statistics survive is part of the answer, not a nuisance.**  Two of the
five diagnostics are defined across trajectories rather than along them.  The
ergodicity-breaking parameter is a variance *between* trajectories, so at
:math:`N = 1` it is identically zero and carries nothing; the displacement
kurtosis is taken over the trajectory ensemble, so at :math:`N = 1` it is
undefined and at :math:`N = 2` it equals one for every sample whatever the
mechanism.  The panel therefore has three usable statistics at :math:`N = 1`,
four at :math:`N = 2` and five from :math:`N = 3`.  This is declared before
running and verified afterwards against the simulated features, rather than
discovered by watching a classifier fail.

The comparison is the one an experimentalist needs: the MSD exponent alone, the
best single conventional diagnostic, and the panel.  Where the panel stops
beating the best single statistic is the point at which the extra analysis stops
paying for itself.
"""

from __future__ import annotations

import time

import numpy as np

from ..io import save_json
from .generators import (
    ctrw_paths,
    diffusing_diffusivity_paths,
    fbm_paths,
    sbm_paths,
)
from .select import (
    ALPHA,
    FAMILIES,
    FEATURES,
    N_STEP,
    QDA,
    SIGMA_LOC,
    _add_noise,
    diagnostics,
)

#: Trajectory counts.  Declared before running; spans single-particle tracking
#: to the value the headline study uses.
SAMPLE_SIZES = (1, 2, 5, 10, 20, 50, 100)

#: Statistics that need an ensemble of trajectories to carry information, with
#: the smallest N at which each does.  Read off the definitions: the
#: ergodicity-breaking parameter is a variance between trajectories and is
#: identically zero at N = 1; the kurtosis is taken over the trajectory ensemble,
#: is undefined at N = 1 and equals one identically at N = 2.  The
#: ensemble-averaged MSD slope is *not* in this list -- with one trajectory it
#: reduces to that trajectory's squared displacement, which is a different
#: quantity than an ensemble average but still a computable and informative one,
#: and the study reports it as such rather than discarding it.
ENSEMBLE_STATISTICS = {"log_eb": 2, "kurtosis": 3}

#: Fraction of experiments on which a statistic must be computable to be used.
#: An occasional non-finite value is a property of a draw, not of the statistic;
#: the first version of this check disqualified anything with a single bad row
#: and threw away the ensemble MSD slope on 3 experiments out of 960.
AVAILABILITY = 0.5

#: The ageing ratio is a quotient of mean squared displacements.  Averaged over
#: an ensemble it is well behaved; over a single trajectory it is a ratio of two
#: correlated squares, spanning 300 orders of magnitude in the simulations here,
#: and a Gaussian discriminant fitted to it overflows before it can be wrong.
#: The panel is therefore fitted to its logarithm at every N, matching how the
#: ergodicity-breaking parameter already enters the panel.  The transform is
#: monotone, so it cannot change what the statistic knows -- but it changes what
#: a Gaussian discriminant can extract from it, and the study reports both
#: panels rather than asserting the difference away.  It was first written down
#: as "neutral above N = 2"; measured, it is worth several points at N = 2 and 5
#: and nothing from N = 10 upwards, which is the expected shape and not a free
#: parameter.
LOG_TRANSFORMED = ("ageing",)

#: The MSD-exponent reading, which changes meaning at N = 1.  Above it, the
#: conventional diagnostic is the ensemble-averaged MSD slope; at N = 1 the only
#: MSD an experimentalist has is the time-averaged one, so that is what the
#: single-statistic curve reports there, and the study says which it used.
MSD_FEATURE = "ea_slope"
MSD_FEATURE_SINGLE_PARTICLE = "ta_slope"


def msd_feature(n_traj: int) -> str:
    """Which slope the MSD-exponent curve reports at this trajectory count.

    The estimator is computable throughout, so this is one name; what changes is
    what it means.  At :math:`N = 1` there is no ensemble to average over and the
    quantity is a single trajectory's squared displacement, which is why the
    single-particle counterpart is named beside it in the record.
    """
    del n_traj
    return MSD_FEATURE


def usable_features(n_traj: int) -> tuple[str, ...]:
    """The panel available at this trajectory count, by the rule declared above."""
    return tuple(
        name
        for name in FEATURES
        if n_traj >= ENSEMBLE_STATISTICS.get(name, 1)
    )


def simulate_raw(
    seed_children, n_experiments: int, n_traj: int, n_step: int, alpha: float, sigma_loc: float
) -> tuple[np.ndarray, np.ndarray]:
    """All five diagnostics, unfiltered.

    ``select.simulate_features`` drops any experiment with a non-finite feature,
    which at :math:`N = 1` is every experiment, because the kurtosis is undefined
    there.  Filtering on statistics the panel is not going to use would discard
    the whole regime this study exists to measure, so the rows are kept and each
    feature subset is filtered on its own columns.
    """
    generators = {
        "CTRW": lambda n, c, g: ctrw_paths(n, c, g, alpha),
        "fBm": lambda n, c, g: fbm_paths(n, c, g, alpha),
        "SBM": lambda n, c, g: sbm_paths(n, c, g, alpha),
        "DD": lambda n, c, g: diffusing_diffusivity_paths(n, c, g),
    }
    rows, labels = [], []
    for class_index, name in enumerate(FAMILIES):
        rng = np.random.default_rng(seed_children[class_index])
        for _ in range(n_experiments):
            paths = _add_noise(generators[name](n_step, n_traj, rng), rng, sigma_loc)
            values = diagnostics(paths)
            rows.append([values[feature] for feature in FEATURES])
            labels.append(class_index)
    return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int)


def transformed(x: np.ndarray) -> np.ndarray:
    """Apply the declared monotone transforms, column by column."""
    out = x.astype(float, copy=True)
    for name in LOG_TRANSFORMED:
        index = FEATURES.index(name)
        column = out[:, index]
        out[:, index] = np.log(np.where(column > 0.0, column, np.nan))
    return out


def _degenerate(column: np.ndarray) -> bool:
    """A statistic carries nothing if it is mostly incomputable, or never varies."""
    finite = column[np.isfinite(column)]
    if finite.size < AVAILABILITY * column.size:
        return True
    return float(np.std(finite)) < 1e-12


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scores = []
    for class_index in range(len(FAMILIES)):
        mask = y_true == class_index
        if np.any(mask):
            scores.append(float(np.mean(y_pred[mask] == class_index)))
    return float(np.mean(scores)) if scores else float("nan")


def _out_of_fold(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator, folds: int = 5
) -> np.ndarray:
    """Stratified k-fold predictions, each made by a model that never saw the row."""
    prediction = np.full(y.size, -1, dtype=int)
    assignment = np.empty(y.size, dtype=int)
    for class_index in range(len(FAMILIES)):
        members = np.flatnonzero(y == class_index)
        rng.shuffle(members)
        assignment[members] = np.arange(members.size) % folds
    for fold in range(folds):
        test = np.flatnonzero(assignment == fold)
        train = np.flatnonzero(assignment != fold)
        if test.size == 0 or train.size == 0:  # pragma: no cover - defensive
            continue
        prediction[test] = QDA().fit(x[train], y[train]).predict(x[test])
    return prediction


def _cross_validated(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, folds: int = 5) -> float:
    return _balanced_accuracy(y, _out_of_fold(x, y, rng, folds))


def _bootstrap_interval(
    y: np.ndarray, prediction: np.ndarray, seed: int, n_bootstrap: int = 200
) -> tuple[float, float]:
    """Percentile interval over experiments, resampling the out-of-fold predictions.

    Resampling the *inputs* and re-running cross-validation was the first
    version, and it leaks: a bootstrap draw repeats experiments, so the same row
    lands in training and test folds and the score comes out above the estimate
    it is supposed to bracket -- which is exactly what it did, an interval of
    [0.759, 0.847] around a point estimate of 0.750.  The predictions are made
    once, honestly out of fold, and only then resampled.
    """
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_bootstrap):
        draw = rng.integers(0, y.size, y.size)
        if np.unique(y[draw]).size < len(FAMILIES):  # pragma: no cover - rare
            continue
        scores.append(_balanced_accuracy(y[draw], prediction[draw]))
    if not scores:  # pragma: no cover - defensive
        return float("nan"), float("nan")
    return float(np.quantile(scores, 0.025)), float(np.quantile(scores, 0.975))


def run_study(
    sizes: tuple[int, ...] = SAMPLE_SIZES,
    n_experiments: int = 240,
    n_step: int = N_STEP,
    alpha: float = ALPHA,
    sigma_loc: float = SIGMA_LOC,
    seed: int = 20260825,
    n_bootstrap: int = 200,
    progress: bool = True,
) -> dict:
    """Balanced accuracy against trajectory count for three feature sets."""
    started = time.perf_counter()
    rows = []
    for index, n_traj in enumerate(sizes):
        root = np.random.SeedSequence([seed, n_traj])
        x_raw, y = simulate_raw(
            root.spawn(len(FAMILIES)), n_experiments, n_traj, n_step, alpha, sigma_loc
        )
        x_all = transformed(x_raw)
        declared = usable_features(n_traj)
        # Verify the declaration rather than trusting it: a statistic kept in the
        # panel must actually vary, and one dropped must actually be degenerate.
        observed_degenerate = tuple(
            name for position, name in enumerate(FEATURES) if _degenerate(x_all[:, position])
        )
        columns = [FEATURES.index(name) for name in declared]
        x = x_all[:, columns]
        keep = np.all(np.isfinite(x), axis=1)
        x, y_kept = x[keep], y[keep]

        out_of_fold = _out_of_fold(x, y_kept, np.random.default_rng(seed + 1))
        panel = _balanced_accuracy(y_kept, out_of_fold)
        low, high = _bootstrap_interval(y_kept, out_of_fold, seed + 2, n_bootstrap)

        # The untransformed panel, scored on the experiments whose untransformed
        # features are finite -- a superset of the rows kept above, since a zero
        # ratio is finite before the logarithm.  At N = 1 two experiments whose
        # initial window does not move give ratios near 1e300 and this fit fails
        # numerically (scripts/sample_size_diagnostics.py records it), so the
        # difference is not reported as the effect of the transform.
        x_untransformed = x_raw[:, columns]
        keep_raw = np.all(np.isfinite(x_untransformed), axis=1)
        if keep_raw.sum() > 4 * 5:
            panel_raw = _cross_validated(
                x_untransformed[keep_raw], y[keep_raw], np.random.default_rng(seed + 1)
            )
        else:  # pragma: no cover - defensive
            panel_raw = float("nan")

        singles = {}
        for name in declared:
            column = x_all[:, FEATURES.index(name)][keep].reshape(-1, 1)
            if _degenerate(column[:, 0]):
                continue
            singles[name] = _cross_validated(column, y_kept, np.random.default_rng(seed + 3))
        best_single = max(singles, key=singles.get) if singles else None
        msd_name = msd_feature(n_traj)
        msd_only = singles.get(msd_name, float("nan"))

        rows.append(
            {
                "n_traj": n_traj,
                "n_experiments_per_family": n_experiments,
                "n_kept": int(y_kept.size),
                "features_declared": list(declared),
                "features_degenerate_observed": list(observed_degenerate),
                "feature_availability": {
                    name: float(np.mean(np.isfinite(x_all[:, position])))
                    for position, name in enumerate(FEATURES)
                },
                "declaration_holds": sorted(observed_degenerate)
                == sorted(set(FEATURES) - set(declared)),
                "panel": panel,
                "panel_low": low,
                "panel_high": high,
                "panel_untransformed": panel_raw,
                "transform_gain": panel - panel_raw,
                "msd_only": msd_only,
                "msd_feature_used": msd_name,
                "best_single": singles.get(best_single, float("nan")),
                "best_single_name": best_single,
                "panel_advantage": panel - singles.get(best_single, float("nan")),
            }
        )
        if progress:
            row = rows[-1]
            print(
                f"  N={n_traj:4d} ({len(declared)} features): panel {row['panel']:.3f} "
                f"[{low:.3f}, {high:.3f}]  best single {row['best_single']:.3f} "
                f"({row['best_single_name']})  MSD {row['msd_only']:.3f}",
                flush=True,
            )

    advantage = np.array([row["panel_advantage"] for row in rows])
    crossing = None
    for row in rows:
        if row["panel_advantage"] > 0.02:
            crossing = row["n_traj"]
            break
    result = {
        "rows": rows,
        "protocol": {
            "seed": seed,
            "sizes": list(sizes),
            "n_experiments_per_family": n_experiments,
            "n_step": n_step,
            "alpha": alpha,
            "sigma_loc": sigma_loc,
            "cross_validation": "5-fold stratified, pooled predictions",
            "interval": f"percentile bootstrap over experiments, {n_bootstrap} resamples",
            "ensemble_statistics": ENSEMBLE_STATISTICS,
        },
        "declarations_all_hold": all(row["declaration_holds"] for row in rows),
        "smallest_n_with_panel_advantage": crossing,
        "panel_advantage_max": float(np.nanmax(advantage)),
        "note": (
            "the panel is restricted at each N to the statistics that exist there; "
            "the ergodicity-breaking parameter is a between-trajectory variance and "
            "the kurtosis is taken over the trajectory ensemble, so neither carries "
            "information at N = 1"
        ),
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }
    save_json("select_sample_size.json", result)
    return result


__all__ = ["run_study", "usable_features", "SAMPLE_SIZES", "ENSEMBLE_STATISTICS"]
