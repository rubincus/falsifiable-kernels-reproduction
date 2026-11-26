"""Does the panel transfer across observation conditions, or only within them?

The screening grid trains and evaluates inside each cell of
$(\\alpha, T, \\sigma_{\\rm loc}, N)$.  What that demonstrates is conditional
separability: given the nuisance parameters, the four families are distinct.  It
does not demonstrate that a panel trained under one recording protocol works
under another, and the two are different claims -- the second is what a reader
who wants to apply the battery to their own data actually needs.

This module measures the second.  One classifier is trained on experiments
pooled across the whole nuisance distribution and then tested on conditions held
out entirely: a whole cell, or every cell sharing an exponent, or every cell
sharing a noise level.  Held-out-cell accuracy is the transfer number; the gap
to the pooled in-distribution accuracy is the price of not knowing the
condition.

Two design points are worth stating because they decide what the numbers mean.
The features are the same five scale-invariant diagnostics as everywhere else,
so any loss is attributable to the nuisance spread and not to a different
representation.  And the folds are whole conditions, never random splits of a
condition's experiments, because a random split leaks the condition into
training and would reproduce the conditional number it is meant to test.
"""

from __future__ import annotations

import itertools
import time

import numpy as np

from ..io import save_json
from .select import FAMILIES, FEATURES, QDA, expected_calibration_error, simulate_features

#: The nuisance grid the pooled classifier is trained over.  Deliberately the
#: same axes as the screening grid, so the two numbers are comparable.
GRID_ALPHAS = (0.50, 0.70, 0.85)
GRID_LENGTHS = (256, 1024)
GRID_NOISES = (0.0, 0.1, 0.2)
GRID_TRAJ = (100,)


def conditions() -> list[dict]:
    return [
        {"alpha": alpha, "n_step": n_step, "sigma_loc": sigma, "n_traj": n_traj}
        for alpha, n_step, sigma, n_traj in itertools.product(
            GRID_ALPHAS, GRID_LENGTHS, GRID_NOISES, GRID_TRAJ
        )
    ]


def simulate_pool(
    seed: int, n_experiments: int, progress: bool = True
) -> tuple[np.ndarray, np.ndarray, list[dict], np.ndarray]:
    """Features, labels, the condition list and the condition index of each row."""
    cells = conditions()
    root = np.random.SeedSequence(seed)
    children = root.spawn(len(cells))
    rows, labels, indices = [], [], []
    for index, (cell, child) in enumerate(zip(cells, children)):
        x, y = simulate_features(
            child.spawn(len(FAMILIES)),
            n_experiments=n_experiments,
            n_traj=cell["n_traj"],
            n_step=cell["n_step"],
            alpha=cell["alpha"],
            sigma_loc=cell["sigma_loc"],
        )
        rows.append(x)
        labels.append(y)
        indices.append(np.full(y.size, index))
        if progress:
            print(
                f"  cell {index + 1:2d}/{len(cells)}: alpha={cell['alpha']:.2f} "
                f"T={cell['n_step']:5d} sigma={cell['sigma_loc']:.1f} -> {y.size} experiments",
                flush=True,
            )
    return (
        np.concatenate(rows),
        np.concatenate(labels),
        cells,
        np.concatenate(indices),
    )


def _ece(model, x: np.ndarray, y: np.ndarray) -> float:
    """Expected calibration error of the maximum posterior, as elsewhere."""
    probability = model.predict_proba(x)
    confidence = probability.max(axis=1)
    correct = model.classes_[np.argmax(probability, axis=1)] == y
    return expected_calibration_error(confidence, correct.astype(float))


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scores = []
    for class_index in range(len(FAMILIES)):
        mask = y_true == class_index
        if np.any(mask):
            scores.append(float(np.mean(y_pred[mask] == class_index)))
    return float(np.mean(scores)) if scores else float("nan")


def _wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval: usable at the small per-cell counts this study produces."""
    if total == 0:
        return float("nan"), float("nan")
    phat = successes / total
    denominator = 1.0 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    half = z * np.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denominator
    return float(centre - half), float(centre + half)


def _held_out(
    x: np.ndarray, y: np.ndarray, index: np.ndarray, groups: list[np.ndarray], names: list[str]
) -> dict:
    """Train without each group of conditions, test on it."""
    rows = []
    for name, held in zip(names, groups):
        test = np.isin(index, held)
        train = ~test
        if not np.any(test) or not np.any(train):  # pragma: no cover
            continue
        model = QDA().fit(x[train], y[train])
        prediction = model.predict(x[test])
        correct = int(np.count_nonzero(prediction == y[test]))
        low, high = _wilson(correct, int(test.sum()))
        confusion = np.zeros((len(FAMILIES), len(FAMILIES)), dtype=int)
        for true_label, predicted in zip(y[test], prediction):
            confusion[true_label, predicted] += 1
        rows.append(
            {
                "held_out": name,
                "n_test": int(test.sum()),
                "accuracy": float(correct / test.sum()),
                "balanced_accuracy": _balanced_accuracy(y[test], prediction),
                "wilson_low": low,
                "wilson_high": high,
                "ece": _ece(model, x[test], y[test]),
                # Rows are true families in FAMILIES order, columns predicted.
                # Reported per fold because a mean balanced accuracy hides which
                # pair a condition confuses, and that is the actionable part.
                "confusion": confusion.tolist(),
            }
        )
    balanced = np.array([row["balanced_accuracy"] for row in rows])
    return {
        "folds": rows,
        "mean_balanced_accuracy": float(balanced.mean()),
        "min_balanced_accuracy": float(balanced.min()),
        "max_balanced_accuracy": float(balanced.max()),
    }


def run_study(
    seed: int = 20260815,
    n_experiments: int = 24,
    n_repeats: int = 20,
    progress: bool = True,
) -> dict:
    """Pooled training, four held-out designs, and a repeated in-distribution baseline."""
    started = time.perf_counter()
    if progress:
        print("  simulating the pooled nuisance grid", flush=True)
    x, y, cells, index = simulate_pool(seed, n_experiments, progress=progress)

    # In-distribution baseline: random stratified splits of the pooled data.
    # This is what "pooled but the condition is represented in training" gives,
    # and the gap to the held-out numbers is the transfer cost.
    rng = np.random.default_rng(seed + 1)
    pooled_scores, pooled_ece = [], []
    for _ in range(n_repeats):
        order = rng.permutation(y.size)
        cut = int(0.7 * y.size)
        train, test = order[:cut], order[cut:]
        model = QDA().fit(x[train], y[train])
        prediction = model.predict(x[test])
        pooled_scores.append(_balanced_accuracy(y[test], prediction))
        pooled_ece.append(_ece(model, x[test], y[test]))
    pooled_scores = np.array(pooled_scores)
    pooled_ece_array = np.array(pooled_ece)

    by_condition = _held_out(
        x, y, index, [np.array([i]) for i in range(len(cells))],
        [
            f"alpha={cell['alpha']:.2f},T={cell['n_step']},sigma={cell['sigma_loc']:.1f}"
            for cell in cells
        ],
    )
    by_alpha = _held_out(
        x, y, index,
        [np.array([i for i, c in enumerate(cells) if c["alpha"] == a]) for a in GRID_ALPHAS],
        [f"alpha={a:.2f}" for a in GRID_ALPHAS],
    )
    by_noise = _held_out(
        x, y, index,
        [np.array([i for i, c in enumerate(cells) if c["sigma_loc"] == s]) for s in GRID_NOISES],
        [f"sigma={s:.1f}" for s in GRID_NOISES],
    )
    # Every cell sharing a record length is withheld together, so the
    # classifier never sees that T: with two lengths in the grid this is a
    # fourfold extrapolation in record length, in either direction.
    by_length = _held_out(
        x, y, index,
        [np.array([i for i, c in enumerate(cells) if c["n_step"] == t]) for t in GRID_LENGTHS],
        [f"T={t}" for t in GRID_LENGTHS],
    )

    result = {
        "protocol": {
            "seed": seed,
            "alphas": list(GRID_ALPHAS),
            "lengths": list(GRID_LENGTHS),
            "noise_levels": list(GRID_NOISES),
            "trajectories": list(GRID_TRAJ),
            "n_conditions": len(cells),
            "n_experiments_per_family_per_condition": n_experiments,
            "n_total_experiments": int(y.size),
            "features": list(FEATURES),
            "classifier": "regularized QDA, equal priors, identical to the closed-catalogue study",
            "n_repeats_in_distribution": n_repeats,
            "folds": "whole conditions; never random splits within a condition",
        },
        "in_distribution": {
            "balanced_accuracy_median": float(np.median(pooled_scores)),
            "balanced_accuracy_p2p5": float(np.quantile(pooled_scores, 0.025)),
            "balanced_accuracy_p97p5": float(np.quantile(pooled_scores, 0.975)),
            "ece_median": float(np.median(pooled_ece_array)),
            # Named precisely because it is easy to read as something it is not:
            # the range is the 2.5th-97.5th percentile of the scores from
            # `n_repeats` random 70/30 splits of the pooled data, so it measures
            # how much the answer moves with the split.  It is not a confidence
            # interval for a population value, and with 20 repeats its endpoints
            # are close to the observed minimum and maximum.
            "interval_meaning": (
                "percentile range over repeated random 70/30 splits of the pooled "
                "experiments; split-to-split spread, not a confidence interval"
            ),
            "n_splits": int(n_repeats),
            "train_fraction": 0.7,
        },
        "leave_one_condition_out": by_condition,
        "leave_one_alpha_out": by_alpha,
        "leave_one_noise_out": by_noise,
        "leave_one_length_out": by_length,
        "transfer_cost": {
            "condition": float(np.median(pooled_scores) - by_condition["mean_balanced_accuracy"]),
            "alpha": float(np.median(pooled_scores) - by_alpha["mean_balanced_accuracy"]),
            "noise": float(np.median(pooled_scores) - by_noise["mean_balanced_accuracy"]),
            "length": float(np.median(pooled_scores) - by_length["mean_balanced_accuracy"]),
        },
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }
    save_json("select_pooled.json", result)
    return result


__all__ = ["run_study", "conditions", "simulate_pool", "GRID_ALPHAS", "GRID_LENGTHS", "GRID_NOISES"]
