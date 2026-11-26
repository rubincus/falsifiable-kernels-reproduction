"""Abstention, open-set metrics, and a reserved falsifier that can actually fail.

Two defects of the closed-catalogue study are addressed here, and both are
defects of *design* rather than of tuning.

**The catalogue has no exit.**  MKOIF-Select assigns one of four families to
everything it is shown, and the out-of-catalogue study found that most
deliberately foreign experiments still receive a catalogue label with posterior
above 0.9.  That is not a calibration failure: a normalised posterior cannot
express "far from every class", because dividing two vanishing densities leaves
no trace of how small they were.  The rule below scores on the unnormalised
class density instead, thresholds it on a calibration block, and gives the
algorithm a fourth output -- ``catalogue insufficient``.

**The reserved falsifier was conditioned on success.**  The original
``holdout_consistency`` measured, among experiments the classifier got *right*,
how often the withheld ageing statistic fell inside its training band.  That
quantity cannot reject anything: the cases where a falsifier should fire --
misclassifications, and foreign generators -- were excluded from the
denominator before it was computed.  Here the band is predeclared per class from
training replicates, the threshold is fixed before test data are seen, and it is
evaluated on *every* test case, so the same number has three readings: the rate
on correct predictions (which should sit at the nominal level), the rate on
errors (power), and the rate on foreign data (open-set power).

The reserved statistic is also computed on a disjoint half of each trajectory
from the one that produced the classifier's features.  Without that, the
"withheld" statistic shares its sample with the features it is supposed to
audit, and agreement between them is partly an accounting identity.
"""

from __future__ import annotations

import math
import time

import numpy as np

from ..io import save_json
from .select import (
    ALPHA,
    FAMILIES,
    FEATURES,
    N_STEP,
    N_TRAJ,
    OOD_FAMILIES,
    RESERVED,
    SIGMA_LOC,
    QDA,
    _add_noise,
    diagnostics,
    ood_paths,
)
from .generators import (
    ctrw_paths,
    diffusing_diffusivity_paths,
    fbm_paths,
    sbm_paths,
)

#: Quantile of the training-density distribution below which the catalogue is
#: declared insufficient.  Predeclared: it is not tuned on the OOD data.
ABSTENTION_QUANTILE = 0.01
#: Nominal two-sided rate of the reserved falsifier, also predeclared.
RESERVED_LEVEL = 0.01


def _generators(alpha: float):
    return {
        "CTRW": lambda n, c, g: ctrw_paths(n, c, g, alpha),
        "fBm": lambda n, c, g: fbm_paths(n, c, g, alpha),
        "SBM": lambda n, c, g: sbm_paths(n, c, g, alpha),
        "DD": lambda n, c, g: diffusing_diffusivity_paths(n, c, g),
    }


def split_features(paths: np.ndarray) -> tuple[list[float], float]:
    """Classifier features from the second half, reserved statistic from the first.

    Both halves are re-zeroed at their own start so each is a legitimate
    trajectory segment.  The split is what makes the reserved statistic an
    intervention: it is measured on data the classifier never saw.
    """
    half = paths.shape[1] // 2
    early = paths[:, : half + 1] - paths[:, :1]
    late = paths[:, half:] - paths[:, half : half + 1]
    features = diagnostics(late)
    reserved = diagnostics(early)[RESERVED]
    return [features[name] for name in FEATURES if name != RESERVED], float(reserved)


def simulate_split(
    rng_children, n_experiments: int, alpha: float, sigma_loc: float, n_step: int = N_STEP
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    generators = _generators(alpha)
    rows, reserved, labels = [], [], []
    for class_index, name in enumerate(FAMILIES):
        rng = np.random.default_rng(rng_children[class_index])
        for _ in range(n_experiments):
            paths = _add_noise(generators[name](n_step, N_TRAJ, rng), rng, sigma_loc)
            features, statistic = split_features(paths)
            rows.append(features)
            reserved.append(statistic)
            labels.append(class_index)
    x = np.asarray(rows, dtype=float)
    r = np.asarray(reserved, dtype=float)
    y = np.asarray(labels, dtype=int)
    keep = np.all(np.isfinite(x), axis=1) & np.isfinite(r)
    return x[keep], r[keep], y[keep]


def simulate_ood_split(
    rng_children, n_experiments: int, alpha: float, sigma_loc: float, n_step: int = N_STEP
) -> tuple[np.ndarray, np.ndarray]:
    rows, reserved = [], []
    for name, child in zip(OOD_FAMILIES, rng_children):
        rng = np.random.default_rng(child)
        for _ in range(n_experiments):
            paths = _add_noise(ood_paths(name, n_step, N_TRAJ, rng, alpha), rng, sigma_loc)
            features, statistic = split_features(paths)
            rows.append(features)
            reserved.append(statistic)
    x = np.asarray(rows, dtype=float)
    r = np.asarray(reserved, dtype=float)
    keep = np.all(np.isfinite(x), axis=1) & np.isfinite(r)
    return x[keep], r[keep]


def roc_metrics(catalogue_score: np.ndarray, foreign_score: np.ndarray) -> dict:
    """AUROC and average precision for "is this foreign", from the score alone."""
    labels = np.concatenate([np.zeros(catalogue_score.size), np.ones(foreign_score.size)])
    # Foreign data should score *low*, so the detector is the negated score.
    scores = -np.concatenate([catalogue_score, foreign_score])
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    positives = labels.sum()
    negatives = labels.size - positives
    if positives == 0 or negatives == 0:  # pragma: no cover
        return {"auroc": float("nan"), "average_precision": float("nan")}
    true_positive = np.cumsum(labels)
    false_positive = np.cumsum(1.0 - labels)
    tpr = true_positive / positives
    fpr = false_positive / negatives
    auroc = float(np.trapezoid(tpr, fpr))
    precision = true_positive / np.maximum(true_positive + false_positive, 1)
    average_precision = float(np.sum(np.diff(np.concatenate([[0.0], tpr])) * precision))
    return {"auroc": auroc, "average_precision": average_precision}


def run_study(
    seed: int = 20260814,
    n_train: int = 120,
    n_calibration: int = 60,
    n_test: int = 60,
    n_ood: int = 60,
    alpha: float = ALPHA,
    sigma_loc: float = SIGMA_LOC,
    n_step: int = N_STEP,
    abstention_quantile: float = ABSTENTION_QUANTILE,
    reserved_level: float = RESERVED_LEVEL,
    label: str = "primary",
    progress: bool = True,
) -> dict:
    """Train, calibrate and test with a declared abstention rule and a real falsifier.

    Run this at the primary condition to check the rule does not fire on
    catalogue data, and at a harder one to measure the falsifier's power: where
    the classifier is 98 % accurate there are too few errors for the rate on
    errors to mean anything, and a falsifier whose power cannot be measured has
    not been demonstrated.
    """
    started = time.perf_counter()
    root = np.random.SeedSequence(seed)
    train_seed, calibration_seed, test_seed, ood_seed = root.spawn(4)

    if progress:
        print(
            f"  [{label}] simulating train / calibration / test / out-of-catalogue "
            f"(T={n_step}, sigma_loc={sigma_loc})",
            flush=True,
        )
    x_train, r_train, y_train = simulate_split(
        train_seed.spawn(len(FAMILIES)), n_train, alpha, sigma_loc, n_step
    )
    x_cal, r_cal, y_cal = simulate_split(
        calibration_seed.spawn(len(FAMILIES)), n_calibration, alpha, sigma_loc, n_step
    )
    x_test, r_test, y_test = simulate_split(
        test_seed.spawn(len(FAMILIES)), n_test, alpha, sigma_loc, n_step
    )
    x_ood, r_ood = simulate_ood_split(
        ood_seed.spawn(len(OOD_FAMILIES)), n_ood, alpha, sigma_loc, n_step
    )

    model = QDA().fit(x_train, y_train)

    # -- abstention rule, fixed on the calibration block ---------------------
    calibration_score = model.log_densities(x_cal).max(axis=1)
    threshold = float(np.quantile(calibration_score, abstention_quantile))

    def evaluate(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        densities = model.log_densities(x)
        return model.classes_[np.argmax(densities, axis=1)], densities.max(axis=1)

    test_prediction, test_score = evaluate(x_test)
    ood_prediction, ood_score = evaluate(x_ood)
    test_abstain = test_score < threshold
    ood_abstain = ood_score < threshold

    # -- reserved falsifier, band predeclared from the training block --------
    bands = {}
    for class_index in range(len(FAMILIES)):
        values = r_train[y_train == class_index]
        bands[class_index] = (
            float(np.quantile(values, reserved_level / 2.0)),
            float(np.quantile(values, 1.0 - reserved_level / 2.0)),
        )

    def reserved_rejects(prediction: np.ndarray, statistic: np.ndarray) -> np.ndarray:
        low = np.array([bands[int(index)][0] for index in prediction])
        high = np.array([bands[int(index)][1] for index in prediction])
        return (statistic < low) | (statistic > high)

    test_reject = reserved_rejects(test_prediction, r_test)
    ood_reject = reserved_rejects(ood_prediction, r_ood)
    correct = test_prediction == y_test

    # -- selective risk: accuracy against the fraction retained -------------
    order = np.argsort(-test_score)
    retained_accuracy = np.cumsum(correct[order]) / np.arange(1, correct.size + 1)
    fractions = np.arange(1, correct.size + 1) / correct.size
    selective = [
        {
            "retained_fraction": float(fraction),
            "accuracy": float(
                retained_accuracy[max(int(round(fraction * correct.size)) - 1, 0)]
            ),
        }
        for fraction in (0.5, 0.7, 0.9, 1.0)
    ]

    result = {
        "protocol": {
            "label": label,
            "seed": seed,
            "n_step": n_step,
            "sigma_loc": sigma_loc,
            "n_train_per_family": n_train,
            "n_calibration_per_family": n_calibration,
            "n_test_per_family": n_test,
            "n_ood_per_family": n_ood,
            "families": list(FAMILIES),
            "ood_families": list(OOD_FAMILIES),
            "features_used": [name for name in FEATURES if name != RESERVED],
            "reserved_statistic": RESERVED,
            "reserved_window": "first half of each trajectory; features from the second half",
            "abstention_score": "maximum unnormalised class log-density",
            "abstention_quantile": abstention_quantile,
            "abstention_threshold": threshold,
            "reserved_level": reserved_level,
            "declared_before_test": True,
        },
        "closed_set": {
            "accuracy": float(np.mean(correct)),
            "accuracy_on_retained": float(np.mean(correct[~test_abstain]))
            if np.any(~test_abstain)
            else float("nan"),
            "abstention_rate": float(np.mean(test_abstain)),
            "selective_risk": selective,
        },
        "open_set": {
            **roc_metrics(test_score, ood_score),
            "ood_abstention_rate": float(np.mean(ood_abstain)),
            "catalogue_abstention_rate": float(np.mean(test_abstain)),
            "ood_forced_assignment_rate": float(np.mean(~ood_abstain)),
        },
        "reserved_falsifier": {
            "level_nominal": reserved_level,
            "rejection_on_correct": float(np.mean(test_reject[correct])),
            "rejection_on_errors": float(np.mean(test_reject[~correct]))
            if np.any(~correct)
            else float("nan"),
            "rejection_on_ood": float(np.mean(ood_reject)),
            "n_correct": int(correct.sum()),
            "n_errors": int((~correct).sum()),
            "note": (
                "evaluated on every test case, not only on correct predictions; "
                "the rate on correct predictions is the calibration check, the rate "
                "on errors is the power"
            ),
        },
        "combined_rule": {
            # Either alarm is enough to decline a catalogue label.
            "ood_flagged_rate": float(np.mean(ood_abstain | ood_reject)),
            "catalogue_flagged_rate": float(np.mean(test_abstain | test_reject)),
        },
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }
    return result


#: The 2x2 that decides which knob makes the problem hard.  Declared here, and
#: swept before the "hard" condition is chosen, so that the choice is a
#: statement about the design and not a search for a convenient number.
CONTRAST_GRID = ((1024, 0.0), (256, 0.0), (1024, 0.2), (256, 0.2))


def scale_error_paths(paths: np.ndarray, rng: np.random.Generator, level: float) -> np.ndarray:
    """One multiplicative calibration error per trajectory.

    The alternative noise model that the contrast finding has to be checked
    against.  Localisation noise is additive and writes a white floor into the
    short-lag time-averaged MSD; a calibration error of the tracking scale
    inflates the same statistic *without* that floor.  If the improvement in
    discrimination comes from the floor being family-dependent, as claimed, this
    model must not reproduce it -- and a finding of mine is exactly the kind that
    should be made to face its own alternative.
    """
    if level <= 0.0:
        return paths
    return paths * (1.0 + level * rng.normal(size=(paths.shape[0], 1)))


def noise_contrast_sweep(seed: int, progress: bool = True, **sizes) -> dict:
    """Accuracy against record length and localisation noise, one factor at a time.

    Worth its own function because the answer is not the expected one:
    shortening the record makes the classification harder, as it must, but
    *adding* localisation noise makes it easier -- markedly so on short records.
    The noise floor it puts into the short-lag TAMSD is family-dependent, so it
    acts as a contrast agent rather than an impairment.  A classifier validated
    with noise present may be exploiting the noise instead of the physics, which
    is a caution the closed-catalogue study had no way to raise.
    """
    rows = []
    for n_step, sigma in CONTRAST_GRID:
        block = run_study(
            seed=seed,
            label=f"T{n_step}_sigma{sigma}",
            n_step=n_step,
            sigma_loc=sigma,
            progress=False,
            **sizes,
        )
        rows.append(
            {
                "n_step": n_step,
                "sigma_loc": sigma,
                "accuracy": block["closed_set"]["accuracy"],
                "n_errors": block["reserved_falsifier"]["n_errors"],
            }
        )
        if progress:
            print(
                f"  contrast T={n_step:5d} sigma={sigma:.1f}: accuracy "
                f"{rows[-1]['accuracy']:.3f} ({rows[-1]['n_errors']} errors)",
                flush=True,
            )
    clean = {row["n_step"]: row["accuracy"] for row in rows if row["sigma_loc"] == 0.0}
    noisy = {row["n_step"]: row["accuracy"] for row in rows if row["sigma_loc"] > 0.0}
    return {
        "rows": rows,
        "shortening_costs": {
            str(length): clean[1024] - clean[length] for length in clean if length != 1024
        },
        "noise_gain": {str(length): noisy[length] - clean[length] for length in clean},
    }


def noise_model_control(
    seed: int,
    n_experiments: int = 40,
    n_traj: int = 100,
    lengths: tuple[int, ...] = (256, 1024),
    localisation: float = 0.2,
    scale_levels: tuple[float, ...] = (0.2, 0.5),
    alpha: float = ALPHA,
    n_replicates: int = 8,
    progress: bool = True,
) -> dict:
    """Does the contrast effect survive a different noise model, or was it the model?

    Localisation noise improving discrimination is a claim about a *mechanism*
    -- a white floor at short lags that differs by family -- and a claim about a
    mechanism has to be separable from "noise helps".  A per-trajectory
    multiplicative scale error inflates the same statistic without the floor, so
    it is the control the finding needs.

    Two design points were forced by getting them wrong first.  The features come
    from ``split_features``, so the representation and the effective record length
    match the sweep under test; scored on whole trajectories the classification is
    already at ceiling and no noise model can show a gain, which makes the control
    vacuous rather than negative.  And the error bars are across independent
    replicate simulations, not across folds of one: fold-to-fold spread omits the
    simulation variance, and on this contrast that is most of the variance -- a
    single split gave gains that did not reproduce at the next seed.

    The comparison is paired.  Each replicate generates one set of base
    trajectories and derives all four treatments from it, so the clean and noisy
    arms differ by the treatment and not by the draw.
    """
    generators = _generators(alpha)
    treatments = [("none", 0.0), ("localisation", localisation)] + [
        ("scale", value) for value in scale_levels
    ]
    rows = []
    for n_step in lengths:
        # accuracy[treatment] = one entry per replicate
        accuracy: dict[tuple[str, float], list[float]] = {key: [] for key in treatments}
        for replicate in range(n_replicates):
            root = np.random.SeedSequence([seed, n_step, replicate])
            children = root.spawn(len(FAMILIES) + 1)
            table = {key: ([], []) for key in treatments}
            for class_index, name in enumerate(FAMILIES):
                rng = np.random.default_rng(children[class_index])
                noise_rng = {
                    key: np.random.default_rng(
                        np.random.SeedSequence([seed, n_step, replicate, class_index, index])
                    )
                    for index, key in enumerate(treatments)
                }
                for _ in range(n_experiments):
                    base = generators[name](n_step, n_traj, rng)
                    for key in treatments:
                        kind, level = key
                        if kind == "localisation":
                            paths = _add_noise(base, noise_rng[key], level)
                        elif kind == "scale":
                            paths = scale_error_paths(base, noise_rng[key], level)
                        else:
                            paths = base
                        values, _ = split_features(paths)
                        table[key][0].append(values)
                        table[key][1].append(class_index)
            fold_order = np.random.default_rng(children[-1]).permutation(
                len(table[treatments[0]][1])
            )
            for key in treatments:
                x = np.asarray(table[key][0], dtype=float)
                y = np.asarray(table[key][1], dtype=int)
                keep = np.all(np.isfinite(x), axis=1)
                order = fold_order[keep[fold_order]]
                scores = []
                for fold in range(5):
                    test = order[fold::5]
                    train = np.setdiff1d(order, test)
                    model = QDA().fit(x[train], y[train])
                    scores.append(float(np.mean(model.predict(x[test]) == y[test])))
                accuracy[key].append(float(np.mean(scores)))
        clean = np.asarray(accuracy[treatments[0]])
        for key in treatments:
            kind, level = key
            values = np.asarray(accuracy[key])
            gain = values - clean
            gain_se = (
                float(gain.std(ddof=1) / math.sqrt(n_replicates)) if kind != "none" else 0.0
            )
            rows.append(
                {
                    "n_step": n_step,
                    "noise_model": kind,
                    "level": level,
                    "accuracy": float(values.mean()),
                    "accuracy_se": float(values.std(ddof=1) / math.sqrt(n_replicates)),
                    "gain_over_clean": float(gain.mean()),
                    "gain_se": gain_se,
                    "gain_significant": bool(abs(gain.mean()) > 2.0 * gain_se),
                    "n_replicates": n_replicates,
                }
            )
            if progress:
                print(
                    f"  noise control T={n_step:5d} {kind:12s} level={level:.1f}: "
                    f"accuracy {values.mean():.3f} "
                    f"({100 * gain.mean():+.1f} +- {200 * gain_se:.1f} pts)",
                    flush=True,
                )
    localisation_rows = [r for r in rows if r["noise_model"] == "localisation"]
    scale_rows = [r for r in rows if r["noise_model"] == "scale"]
    best_localisation = max(localisation_rows, key=lambda r: r["gain_over_clean"])
    best_scale = max(scale_rows, key=lambda r: r["gain_over_clean"])
    separated = best_localisation["gain_over_clean"] - best_scale["gain_over_clean"] > 2.0 * math.hypot(
        best_localisation["gain_se"], best_scale["gain_se"]
    )
    return {
        "rows": rows,
        "localisation_gain_max": best_localisation["gain_over_clean"],
        "localisation_gain_se": best_localisation["gain_se"],
        "scale_gain_max": best_scale["gain_over_clean"],
        "scale_gain_se": best_scale["gain_se"],
        "localisation_significantly_positive": bool(
            any(r["gain_significant"] and r["gain_over_clean"] > 0 for r in localisation_rows)
        ),
        "scale_significantly_positive": bool(
            any(r["gain_significant"] and r["gain_over_clean"] > 0 for r in scale_rows)
        ),
        "models_separated": bool(separated),
        "scale_helps_at_long_record": bool(
            any(r["gain_over_clean"] > 0 for r in scale_rows if r["n_step"] == max(lengths))
        ),
        "note": (
            "the claim under test is that the improvement is specific to additive "
            "localisation noise, whose short-lag floor is family-dependent; a "
            "multiplicative scale error inflates the same statistic without that floor. "
            "Gains are paired within replicate and their standard errors are across "
            "independent replicate simulations, which is where most of the variance is."
        ),
    }


def run_both(seed: int = 20260814, progress: bool = True, **kwargs) -> dict:
    """The primary condition, a genuinely harder one, and the sweep that picked it."""
    primary = run_study(seed=seed, label="primary", progress=progress, **kwargs)
    contrast_sizes = {key: max(value // 2, 10) for key, value in kwargs.items()}
    contrast = noise_contrast_sweep(seed + 2, progress=progress, **contrast_sizes)
    noise_control = noise_model_control(seed + 3, progress=progress)
    # Declared rule: the hard condition is the shortest record with no added
    # noise, which the sweep confirms is the hardest cell of the grid.
    hard = run_study(
        seed=seed + 1, label="hard", n_step=256, sigma_loc=0.0, progress=progress, **kwargs
    )
    payload = {
        "conditions": {"primary": primary, "hard": hard},
        "noise_contrast": contrast,
        "noise_model_control": noise_control,
        "note": (
            "the primary condition shows the abstention rule does not fire on catalogue "
            "data; the hard condition (T=256, no added noise -- the hardest cell of the "
            "declared grid) makes errors common enough that the reserved falsifier's "
            "power on them is measurable"
        ),
    }
    save_json("select_openset.json", payload)
    return payload


__all__ = [
    "run_study",
    "run_both",
    "split_features",
    "roc_metrics",
    "ABSTENTION_QUANTILE",
    "RESERVED_LEVEL",
]
