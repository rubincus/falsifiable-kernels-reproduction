"""MKOIF-Select discrimination, grid sensitivity and OOD stress test.

The primary cell retains 240 experiments per family.  A declared screening
grid spans alpha, record length, localization noise and ensemble size with 24
experiments per family/cell.  Three out-of-catalogue generators probe whether
the catalogue classifier returns unjustifiably confident labels.

Outputs:
  results/select_study.json
  results/select_grid.json
  sections/numbers_select.tex
  sections/table_select_grid.tex
"""

from __future__ import annotations

import json
import math

import numpy as np

from ..io import save_json
from ..paths import SECTIONS
from .generators import (
    ctrw_paths,
    diffusing_diffusivity_paths,
    fbm_paths,
    sbm_paths,
    slope,
)

# ------------------------------- CONFIG --------------------------------------
SELECT_SEED = 20260811
N_EXPERIMENTS = 240
N_TRAJ = 100
N_STEP = 1024
ALPHA = 0.70
SIGMA_LOC = 0.0
N_FOLDS = 5
RIDGE = 1e-6
FEATURES = ("ea_slope", "ta_slope", "log_eb", "ageing", "kurtosis")
RESERVED = "ageing"
CONSISTENCY_Z = 3.0
FAMILIES = ("CTRW", "fBm", "SBM", "DD")
GRID_ALPHAS = (0.50, 0.70, 0.85)
GRID_STEPS = (256, 1024, 4096)
GRID_SIGMAS = (0.0, 0.1, 0.2)
GRID_N_TRAJ = (50, 200)
GRID_N_EXPERIMENTS = 24
OOD_FAMILIES = ("tempered_CTRW", "fBm_smooth_trend", "CTRW_fBm_mixture")
OOD_N_EXPERIMENTS = 120
ECE_BINS = 10
# -----------------------------------------------------------------------------


def _mean_tamsd_fft(paths: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Ensemble-mean TAMSD at all lags, using aggregate FFT correlation."""
    count, length = paths.shape
    nfft = 1 << (2 * length - 1).bit_length()
    spectrum = np.fft.rfft(paths, n=nfft, axis=1)
    correlation = np.fft.irfft(
        np.sum(spectrum * spectrum.conjugate(), axis=0), n=nfft
    ).real[:length]
    square_by_time = np.sum(paths * paths, axis=0)
    prefix = np.concatenate(([0.0], np.cumsum(square_by_time)))
    total = prefix[-1]
    out = np.empty(lags.size, dtype=float)
    for index, lag in enumerate(lags):
        left = total - prefix[lag]
        right = prefix[length - lag]
        out[index] = (left + right - 2.0 * correlation[lag]) / (count * (length - lag))
    return np.maximum(out, np.finfo(float).tiny)


def diagnostics(paths: np.ndarray) -> dict[str, float]:
    """Five scale-invariant diagnostics for one synthetic experiment."""
    n = paths.shape[1] - 1
    lags = np.unique(np.geomspace(1, max(2, n // 8), 24).astype(int))
    mean_ta = _mean_tamsd_fft(paths, lags)
    eam = np.mean(paths * paths, axis=0)
    ea_slope = slope(np.arange(8, n + 1, dtype=float), eam[8:])
    ta_slope = slope(lags[1:].astype(float), mean_ta[1:])
    eb_lag = max(1, n // 32)
    delta = paths[:, eb_lag:] - paths[:, :-eb_lag]
    eb_values = np.mean(delta * delta, axis=1)
    eb = float(np.var(eb_values) / max(np.mean(eb_values) ** 2, 1e-300))
    aged = paths[:, 3 * n // 8] - paths[:, n // 4]
    fresh = paths[:, n // 8] - paths[:, 0]
    ageing = float(np.mean(aged**2) / max(np.mean(fresh**2), 1e-300))
    displacement = paths[:, -1] - paths[:, n // 2]
    centered = displacement - displacement.mean()
    m2 = np.mean(centered**2)
    kurtosis = float(np.mean(centered**4) / m2**2) if m2 > 0 else float("nan")
    return {
        "ea_slope": float(ea_slope),
        "ta_slope": float(ta_slope),
        "log_eb": float(math.log(max(eb, 1e-12))),
        "ageing": ageing,
        "kurtosis": kurtosis,
    }


def _add_noise(paths: np.ndarray, rng: np.random.Generator, sigma_loc: float) -> np.ndarray:
    if sigma_loc == 0.0:
        return paths
    return paths + sigma_loc * rng.normal(size=paths.shape)


def simulate_features(
    rng_children,
    *,
    n_experiments: int,
    n_traj: int,
    n_step: int,
    alpha: float,
    sigma_loc: float,
) -> tuple[np.ndarray, np.ndarray]:
    generators = {
        "CTRW": lambda n, c, g: ctrw_paths(n, c, g, alpha),
        "fBm": lambda n, c, g: fbm_paths(n, c, g, alpha),
        "SBM": lambda n, c, g: sbm_paths(n, c, g, alpha),
        "DD": lambda n, c, g: diffusing_diffusivity_paths(n, c, g),
    }
    rows, labels = [], []
    for class_index, name in enumerate(FAMILIES):
        rng = np.random.default_rng(rng_children[class_index])
        for _ in range(n_experiments):
            paths = generators[name](n_step, n_traj, rng)
            paths = _add_noise(paths, rng, sigma_loc)
            d = diagnostics(paths)
            rows.append([d[feature] for feature in FEATURES])
            labels.append(class_index)
    x = np.asarray(rows, dtype=float)
    y = np.asarray(labels, dtype=int)
    keep = np.all(np.isfinite(x), axis=1)
    return x[keep], y[keep]


class QDA:
    """Regularized quadratic discriminant with equal priors."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> "QDA":
        self.classes_ = np.unique(y)
        self.means_, self.invs_, self.logdets_ = [], [], []
        dimension = x.shape[1]
        for class_index in self.classes_:
            xc = x[y == class_index]
            mean = xc.mean(axis=0)
            covariance = np.atleast_2d(np.cov(xc, rowvar=False)) + RIDGE * np.eye(dimension)
            self.means_.append(mean)
            self.invs_.append(np.linalg.inv(covariance))
            self.logdets_.append(float(np.linalg.slogdet(covariance)[1]))
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        scores = []
        for mean, inverse, logdet in zip(self.means_, self.invs_, self.logdets_):
            delta = x - mean
            mahalanobis = np.einsum("ij,jk,ik->i", delta, inverse, delta)
            scores.append(-0.5 * (mahalanobis + logdet))
        score = np.column_stack(scores)
        score -= score.max(axis=1, keepdims=True)
        with np.errstate(under="ignore"):
            probability = np.exp(score)
        probability /= probability.sum(axis=1, keepdims=True)
        return probability

    def log_posteriors(self, x: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(self.predict_proba(x), 1e-300))

    def log_densities(self, x: np.ndarray) -> np.ndarray:
        """Unnormalised per-class Gaussian log densities.

        The normalised posterior cannot express "far from every class": divide
        two vanishing densities and the ratio is whatever it is.  Open-set
        decisions therefore have to be taken on these, not on
        :meth:`predict_proba`.
        """
        scores = []
        for mean, inverse, logdet in zip(self.means_, self.invs_, self.logdets_):
            delta = x - mean
            mahalanobis = np.einsum("ij,jk,ik->i", delta, inverse, delta)
            scores.append(-0.5 * (mahalanobis + logdet + x.shape[1] * math.log(2.0 * math.pi)))
        return np.column_stack(scores)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


def expected_calibration_error(
    confidence: np.ndarray, correct: np.ndarray, n_bins: int = ECE_BINS
) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for index in range(n_bins):
        if index == n_bins - 1:
            member = (confidence >= edges[index]) & (confidence <= edges[index + 1])
        else:
            member = (confidence >= edges[index]) & (confidence < edges[index + 1])
        if np.any(member):
            ece += float(np.mean(member)) * abs(
                float(np.mean(correct[member])) - float(np.mean(confidence[member]))
            )
    return ece


def cross_validate(x: np.ndarray, y: np.ndarray, cols: list[int], rng: np.random.Generator) -> dict:
    """Stratified K-fold CV with balanced accuracy, log-loss and ECE."""
    n_classes = len(FAMILIES)
    folds = np.empty(y.size, dtype=int)
    for class_index in range(n_classes):
        indices = np.flatnonzero(y == class_index)
        indices = indices[rng.permutation(indices.size)]
        folds[indices] = np.arange(indices.size) % N_FOLDS
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    losses, confidence, correct = [], [], []
    for fold in range(N_FOLDS):
        train, test = folds != fold, folds == fold
        model = QDA().fit(x[train][:, cols], y[train])
        probability = model.predict_proba(x[test][:, cols])
        prediction = model.classes_[np.argmax(probability, axis=1)]
        for actual, predicted in zip(y[test], prediction):
            confusion[actual, predicted] += 1
        losses.extend(-np.log(np.maximum(probability[np.arange(test.sum()), y[test]], 1e-300)))
        confidence.extend(np.max(probability, axis=1))
        correct.extend(prediction == y[test])
    per_class = confusion.diagonal() / np.maximum(confusion.sum(axis=1), 1)
    confidence_array = np.asarray(confidence)
    correct_array = np.asarray(correct, dtype=float)
    return {
        "balanced_accuracy": float(per_class.mean()),
        "per_class_accuracy": per_class.tolist(),
        "log_loss": float(np.mean(losses)),
        "ece_10_bin": expected_calibration_error(confidence_array, correct_array),
        "mean_confidence": float(np.mean(confidence_array)),
        "confusion": confusion.tolist(),
    }


def worst_pair(confusion: np.ndarray) -> tuple[str, int]:
    off_diagonal = confusion.astype(float).copy()
    np.fill_diagonal(off_diagonal, 0.0)
    symmetric = off_diagonal + off_diagonal.T
    i, j = np.unravel_index(np.argmax(np.triu(symmetric, 1)), symmetric.shape)
    return f"{FAMILIES[i]}/{FAMILIES[j]}", int(symmetric[i, j])


def holdout_consistency(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
    """Reserve one statistic and test correct selections against its training band."""
    reserved_index = FEATURES.index(RESERVED)
    cols = [index for index in range(len(FEATURES)) if index != reserved_index]
    n_classes = len(FAMILIES)
    folds = np.empty(y.size, dtype=int)
    for class_index in range(n_classes):
        indices = np.flatnonzero(y == class_index)
        indices = indices[rng.permutation(indices.size)]
        folds[indices] = np.arange(indices.size) % N_FOLDS
    consistent = total = 0
    for fold in range(N_FOLDS):
        train, test = folds != fold, folds == fold
        model = QDA().fit(x[train][:, cols], y[train])
        prediction = model.predict(x[test][:, cols])
        for class_index in range(n_classes):
            values = x[train][y[train] == class_index, reserved_index]
            mean, sd = values.mean(), max(values.std(ddof=1), 1e-12)
            selected = (prediction == class_index) & (y[test] == class_index)
            z = np.abs(x[test][selected, reserved_index] - mean) / sd
            consistent += int(np.count_nonzero(z <= CONSISTENCY_Z))
            total += int(selected.sum())
    return consistent / max(total, 1)


def tempered_ctrw_paths(
    n: int, count: int, rng: np.random.Generator, alpha: float
) -> np.ndarray:
    grid = np.arange(n + 1, dtype=float)
    paths = np.zeros((count, n + 1), dtype=float)
    for row in range(count):
        waits, total = [], 0.0
        while total <= n:
            pareto = 1.0 + rng.pareto(alpha, size=512)
            tempered = np.minimum(pareto, rng.exponential(500.0, size=512))
            tempered = np.maximum(tempered, np.finfo(float).eps)
            waits.append(tempered)
            total += float(tempered.sum())
        event_times = np.cumsum(np.concatenate(waits))
        event_times = event_times[event_times <= n]
        jumps = rng.normal(size=event_times.size)
        positions = np.concatenate(([0.0], np.cumsum(jumps)))
        paths[row] = positions[np.searchsorted(event_times, grid, side="right")]
    return paths


def ood_paths(name: str, n: int, count: int, rng: np.random.Generator, alpha: float) -> np.ndarray:
    if name == "tempered_CTRW":
        return tempered_ctrw_paths(n, count, rng, alpha)
    if name == "fBm_smooth_trend":
        paths = fbm_paths(n, count, rng, alpha)
        time = np.linspace(0.0, 1.0, n + 1)
        amplitude = rng.normal(0.0, 0.35, size=count) * n ** (alpha / 2.0)
        return paths + amplitude[:, None] * time[None, :] ** 2
    if name == "CTRW_fBm_mixture":
        first = count // 2
        return np.vstack((
            ctrw_paths(n, first, rng, alpha),
            fbm_paths(n, count - first, rng, alpha),
        ))
    raise KeyError(name)


def ood_study(model: QDA, root: np.random.SeedSequence) -> dict:
    children = root.spawn(len(OOD_FAMILIES))
    bins = np.linspace(0.0, 1.0, 11)
    all_confidence, by_family = [], {}
    for name, child in zip(OOD_FAMILIES, children):
        rng = np.random.default_rng(child)
        rows = []
        for _ in range(OOD_N_EXPERIMENTS):
            paths = ood_paths(name, N_STEP, N_TRAJ, rng, ALPHA)
            paths = _add_noise(paths, rng, SIGMA_LOC)
            d = diagnostics(paths)
            rows.append([d[feature] for feature in FEATURES])
        x = np.asarray(rows)
        probability = model.predict_proba(x)
        confidence = np.max(probability, axis=1)
        predicted = model.classes_[np.argmax(probability, axis=1)]
        all_confidence.extend(confidence)
        by_family[name] = {
            "n_experiments": OOD_N_EXPERIMENTS,
            "fraction_max_posterior_gt_0.9": float(np.mean(confidence > 0.9)),
            "mean_max_posterior": float(np.mean(confidence)),
            "histogram_bins": bins.tolist(),
            "histogram_counts": np.histogram(confidence, bins=bins)[0].tolist(),
            "predicted_catalogue_counts": {
                FAMILIES[index]: int(np.count_nonzero(predicted == index))
                for index in range(len(FAMILIES))
            },
        }
    combined = np.asarray(all_confidence)
    return {
        "families": list(OOD_FAMILIES),
        "n_experiments_per_family": OOD_N_EXPERIMENTS,
        "fraction_max_posterior_gt_0.9": float(np.mean(combined > 0.9)),
        "mean_max_posterior": float(np.mean(combined)),
        "histogram_bins": bins.tolist(),
        "histogram_counts": np.histogram(combined, bins=bins)[0].tolist(),
        "by_family": by_family,
        "warning": "High catalogue posterior is not evidence that an OOD generator belongs to that class.",
    }


def primary_study(root: np.random.SeedSequence) -> tuple[dict, np.ndarray, np.ndarray]:
    simulation_root, cv_root, ood_root = root.spawn(3)
    x, y = simulate_features(
        simulation_root.spawn(len(FAMILIES)),
        n_experiments=N_EXPERIMENTS,
        n_traj=N_TRAJ,
        n_step=N_STEP,
        alpha=ALPHA,
        sigma_loc=SIGMA_LOC,
    )
    runs = {}
    for index, feature in enumerate(FEATURES):
        runs[feature] = cross_validate(x, y, [index], np.random.default_rng(cv_root))
    runs["panel"] = cross_validate(
        x, y, list(range(len(FEATURES))), np.random.default_rng(cv_root)
    )
    no_age_cols = [index for index, feature in enumerate(FEATURES) if feature != RESERVED]
    runs["panel_no_ageing"] = cross_validate(x, y, no_age_cols, np.random.default_rng(cv_root))
    consistency = holdout_consistency(x, y, np.random.default_rng(cv_root))
    model = QDA().fit(x, y)
    ood = ood_study(model, ood_root)
    payload = {
        "seed": SELECT_SEED,
        "n_experiments_per_family": N_EXPERIMENTS,
        "n_trajectories": N_TRAJ,
        "n_steps": N_STEP,
        "alpha_target": ALPHA,
        "sigma_loc": SIGMA_LOC,
        "families": list(FAMILIES),
        "features": list(FEATURES),
        "n_folds": N_FOLDS,
        "ridge": RIDGE,
        "reserved_statistic": RESERVED,
        "consistency_band_z": CONSISTENCY_Z,
        "runs": runs,
        "holdout_consistency": consistency,
        "n_kept_experiments": int(y.size),
        "out_of_catalogue": ood,
    }
    save_json("select_study.json", payload)
    return payload, x, y


def grid_study(root: np.random.SeedSequence) -> dict:
    configurations = [
        (alpha, n_step, sigma, n_traj)
        for alpha in GRID_ALPHAS
        for n_step in GRID_STEPS
        for sigma in GRID_SIGMAS
        for n_traj in GRID_N_TRAJ
    ]
    children = root.spawn(len(configurations))
    cells = []
    for cell_index, ((alpha, n_step, sigma, n_traj), child) in enumerate(
        zip(configurations, children), start=1
    ):
        simulation_root, cv_root = child.spawn(2)
        x, y = simulate_features(
            simulation_root.spawn(len(FAMILIES)),
            n_experiments=GRID_N_EXPERIMENTS,
            n_traj=n_traj,
            n_step=n_step,
            alpha=alpha,
            sigma_loc=sigma,
        )
        panel = cross_validate(
            x, y, list(range(len(FEATURES))), np.random.default_rng(cv_root)
        )
        msd = cross_validate(
            x, y, [FEATURES.index("ea_slope")], np.random.default_rng(cv_root)
        )
        cells.append({
            "alpha": alpha,
            "n_steps": n_step,
            "sigma_loc": sigma,
            "n_trajectories": n_traj,
            "n_experiments_per_family": GRID_N_EXPERIMENTS,
            "n_kept_experiments": int(y.size),
            "panel_balanced_accuracy": panel["balanced_accuracy"],
            "panel_ece_10_bin": panel["ece_10_bin"],
            "panel_log_loss": panel["log_loss"],
            "msd_balanced_accuracy": msd["balanced_accuracy"],
        })
        print(
            f"grid {cell_index:02d}/{len(configurations)} alpha={alpha:.2f} T={n_step} "
            f"sigma={sigma:.1f} N={n_traj}: acc={panel['balanced_accuracy']:.3f}, "
            f"ECE={panel['ece_10_bin']:.3f}",
            flush=True,
        )
    accuracy = np.array([cell["panel_balanced_accuracy"] for cell in cells])
    ece = np.array([cell["panel_ece_10_bin"] for cell in cells])
    payload = {
        "seed_sequence_entropy": SELECT_SEED,
        "purpose": "screening sensitivity grid; Monte Carlo precision is lower than in the primary cell",
        "axes": {
            "alpha": list(GRID_ALPHAS),
            "n_steps": list(GRID_STEPS),
            "sigma_loc": list(GRID_SIGMAS),
            "n_trajectories": list(GRID_N_TRAJ),
        },
        "n_cells": len(cells),
        "n_experiments_per_family_per_cell": GRID_N_EXPERIMENTS,
        "summary": {
            "panel_accuracy_min": float(np.min(accuracy)),
            "panel_accuracy_median": float(np.median(accuracy)),
            "panel_accuracy_max": float(np.max(accuracy)),
            "panel_ece_median": float(np.median(ece)),
            "panel_ece_max": float(np.max(ece)),
        },
        "cells": cells,
    }
    save_json("select_grid.json", payload)
    return payload


def write_tex(primary: dict, grid: dict) -> None:
    runs = primary["runs"]
    singles = {feature: runs[feature]["balanced_accuracy"] for feature in FEATURES}
    best_single = max(singles, key=singles.get)
    pair, _ = worst_pair(np.asarray(runs["panel"]["confusion"]))
    pretty = {
        "ea_slope": "the ensemble MSD exponent",
        "ta_slope": "the TAMSD exponent",
        "log_eb": "the ergodicity-breaking parameter",
        "ageing": "the ageing ratio",
        "kurtosis": "the kurtosis",
    }
    macros = {
        "SelNExp": str(N_EXPERIMENTS),
        "SelNTraj": str(N_TRAJ),
        "SelT": str(N_STEP),
        "SelMsdAcc": f"{runs['ea_slope']['balanced_accuracy']:.2f}",
        "SelBestSingleAcc": f"{singles[best_single]:.2f}",
        "SelBestSingleName": pretty.get(best_single, best_single),
        "SelPanelAcc": f"{runs['panel']['balanced_accuracy']:.2f}",
        "SelPanelNoAgeAcc": f"{runs['panel_no_ageing']['balanced_accuracy']:.2f}",
        "SelPanelWorstPair": pair,
        "SelHoldoutConsistency": f"{100.0 * primary['holdout_consistency']:.0f}\\%",
        "SelPanelLogLoss": f"{runs['panel']['log_loss']:.2f}",
        "SelMsdLogLoss": f"{runs['ea_slope']['log_loss']:.2f}",
        "SelPanelEce": f"{runs['panel']['ece_10_bin']:.3f}",
        "SelGridNCell": str(grid["n_cells"]),
        "SelGridNExp": str(GRID_N_EXPERIMENTS),
        "SelGridPanelMin": f"{grid['summary']['panel_accuracy_min']:.2f}",
        "SelGridPanelMedian": f"{grid['summary']['panel_accuracy_median']:.2f}",
        "SelGridPanelMax": f"{grid['summary']['panel_accuracy_max']:.2f}",
        "SelGridEceMedian": f"{grid['summary']['panel_ece_median']:.3f}",
        "SelGridEceMax": f"{grid['summary']['panel_ece_max']:.3f}",
        "SelOodNExp": str(OOD_N_EXPERIMENTS),
        "SelOodConfident": f"{100.0 * primary['out_of_catalogue']['fraction_max_posterior_gt_0.9']:.0f}\\%",
        "SelOodMeanConf": f"{primary['out_of_catalogue']['mean_max_posterior']:.2f}",
    }
    # Per-generator view of the out-of-catalogue stress test (added in the
    # first round of review): confident fractions, the catalogue labels the
    # foreign generators receive, and the counts behind the pooled fraction.
    by_family = primary["out_of_catalogue"]["by_family"]
    for family, tag in (("fBm_smooth_trend", "Trend"), ("CTRW_fBm_mixture", "Mixture"), ("tempered_CTRW", "Tempered")):
        macros[f"SelOodConf{tag}"] = f"{100.0 * by_family[family]['fraction_max_posterior_gt_0.9']:.0f}"
    macros["SelOodTemperedAsDd"] = str(by_family["tempered_CTRW"]["predicted_catalogue_counts"]["DD"])
    macros["SelOodMixtureAsCtrw"] = str(by_family["CTRW_fBm_mixture"]["predicted_catalogue_counts"]["CTRW"])
    macros["SelOodNTotal"] = str(sum(block["n_experiments"] for block in by_family.values()))
    macros["SelOodNConfident"] = str(sum(round(block["fraction_max_posterior_gt_0.9"] * block["n_experiments"])
                                         for block in by_family.values()))
    lines = ["% GENERATED by src/mkoif_select.py. Do not edit manually."]
    lines.extend(rf"\newcommand{{\{key}}}{{{value}}}" for key, value in sorted(macros.items()))
    (SECTIONS / "numbers_select.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    table = [
        "% GENERATED by src/mkoif_select.py. Do not edit manually.",
        r"\begin{longtable}{@{}rrrrrrr@{}}",
        r"\caption{MKOIF-Select screening grid. Each cell contains 24 experiments per catalogue family. ECE uses ten equal-width confidence bins.}\label{tab:select-grid}\\",
        r"\toprule",
        r"$\alpha$ & $T$ & $\sigma_{\rm loc}$ & $N$ & Panel BA & ECE & MSD BA \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"$\alpha$ & $T$ & $\sigma_{\rm loc}$ & $N$ & Panel BA & ECE & MSD BA \\",
        r"\midrule",
        r"\endhead",
    ]
    for cell in grid["cells"]:
        table.append(
            f"{cell['alpha']:.2f} & {cell['n_steps']} & {cell['sigma_loc']:.1f} & "
            f"{cell['n_trajectories']} & {cell['panel_balanced_accuracy']:.3f} & "
            f"{cell['panel_ece_10_bin']:.3f} & {cell['msd_balanced_accuracy']:.3f} \\\\"
        )
    table.extend([r"\bottomrule", r"\end{longtable}"])
    (SECTIONS / "table_select_grid.tex").write_text("\n".join(table) + "\n", encoding="utf-8", newline="\n")

    compact = [
        "% GENERATED by src/mkoif_select.py. Do not edit manually.",
        r"\begin{table*}[p]",
        r"\centering\small",
        r"\caption{Compact summary of the MKOIF-Select screening grid. The preprint appendix and \texttt{results/select\_grid.json} contain the full 54-cell matrix.}\label{tab:select-grid}",
        r"\begin{tabular}{@{}lr@{}}",
        r"\toprule",
        r"Quantity & Value \\",
        r"\midrule",
        f"Grid cells & {grid['n_cells']} \\\\ ",
        f"Experiments per catalogue family/cell & {GRID_N_EXPERIMENTS} \\\\ ",
        f"Panel balanced accuracy (minimum/median/maximum) & "
        f"{grid['summary']['panel_accuracy_min']:.3f}/"
        f"{grid['summary']['panel_accuracy_median']:.3f}/"
        f"{grid['summary']['panel_accuracy_max']:.3f} \\\\ ",
        f"Ten-bin ECE (median/maximum) & {grid['summary']['panel_ece_median']:.3f}/"
        f"{grid['summary']['panel_ece_max']:.3f} \\\\ ",
        f"OOD experiments with maximum catalogue posterior $>0.9$ & "
        f"{100.0 * primary['out_of_catalogue']['fraction_max_posterior_gt_0.9']:.0f}\\% \\\\ ",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    (SECTIONS / "table_select_grid_compact.tex").write_text(
        "\n".join(compact) + "\n", encoding="utf-8", newline="\n"
    )


def main() -> None:
    root = np.random.SeedSequence(SELECT_SEED)
    primary_root, grid_root = root.spawn(2)
    primary, _, _ = primary_study(primary_root)
    grid = grid_study(grid_root)
    write_tex(primary, grid)
    print(json.dumps({
        "primary_panel_accuracy": primary["runs"]["panel"]["balanced_accuracy"],
        "primary_panel_ece": primary["runs"]["panel"]["ece_10_bin"],
        "grid_summary": grid["summary"],
        "ood_confident_fraction": primary["out_of_catalogue"]["fraction_max_posterior_gt_0.9"],
    }, indent=2))

