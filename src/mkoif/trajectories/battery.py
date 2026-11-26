"""Estimator battery for the fBm exponent study in manuscript Sec. 7.

The script compares three estimators under a common simulation protocol:

* ordinary least squares (OLS) on log-TAMSD, with its usual naive interval;
* oracle generalized least squares (GLS), using the across-replicate
  covariance of log-TAMSD and a declared diagonal regularization;
* the exact Gaussian likelihood of the fGn increment vector.  Toeplitz
  determinants are evaluated by Durbin--Levinson recursion and quadratic
  forms by the Gohberg--Semencul inverse formula with FFT convolutions.

For noisy trajectories the known localization-noise variance and the unit
fGn innovation variance used by the generator are fixed.  Thus the noisy MLE
is deliberately an oracle, observation-model-aware benchmark; the clean MLE
profiles the unknown fGn variance analytically.

Outputs:
  results/estimator_battery.json
  sections/numbers_battery.tex
  sections/table_battery.tex
"""

from __future__ import annotations

import json
import math

import numpy as np
from scipy.fft import next_fast_len
from scipy.linalg import solve_toeplitz

from ..io import save_json
from ..paths import SECTIONS
from .config import ALPHA
from .generators import fbm_paths
from .studies import estimate_slopes


SEED = 20260812
LENGTHS = (256, 1024, 4096)
NOISE_LEVELS = (0.0, 0.2)
N_REPLICATES = 400
H_GRID = np.linspace(0.05, 0.95, 181)
LR95 = 3.841458820694124
GLS_RIDGE = 1e-4


def _linear_intervals(estimates: np.ndarray, se: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    half = 1.959963984540054 * se
    return estimates - half, estimates + half


def ols_log_tamsd(lags: np.ndarray, values: np.ndarray) -> dict[str, np.ndarray]:
    """Pathwise OLS slopes and conventional independent-residual SEs."""
    y = np.log(np.maximum(values, np.finfo(float).tiny))
    x = np.log(lags.astype(float))
    xc = x - x.mean()
    denom = float(xc @ xc)
    estimates = (y @ xc) / denom
    intercept = y.mean(axis=1)
    residual = y - intercept[:, None] - estimates[:, None] * xc[None, :]
    sigma2 = np.sum(residual * residual, axis=1) / max(x.size - 2, 1)
    se = np.sqrt(sigma2 / denom)
    low, high = _linear_intervals(estimates, se)
    return {"estimate": estimates, "se": se, "low": low, "high": high}


def gls_log_tamsd(lags: np.ndarray, values: np.ndarray) -> dict[str, np.ndarray]:
    """Oracle GLS using the across-trajectory covariance of log-TAMSD."""
    y = np.log(np.maximum(values, np.finfo(float).tiny))
    x = np.log(lags.astype(float))
    # The pivot makes the intercept stable but leaves the slope invariant.
    xp = x - x.mean()
    design = np.column_stack([xp, np.ones_like(xp)])
    covariance = np.cov(y, rowvar=False)
    covariance += GLS_RIDGE * np.diag(np.diag(covariance))
    precision_design = np.linalg.solve(covariance, design)
    normal_inverse = np.linalg.inv(design.T @ precision_design)
    operator = normal_inverse @ precision_design.T
    estimates = (operator @ y.T)[0]
    se = np.full(estimates.shape, math.sqrt(float(normal_inverse[0, 0])))
    low, high = _linear_intervals(estimates, se)
    return {
        "estimate": estimates,
        "se": se,
        "low": low,
        "high": high,
        "covariance": covariance,
    }


def fgn_covariance(n: int, hurst: float, sigma_loc: float) -> np.ndarray:
    """First row of Cov(diff(path)) for unit-scale fGn plus localization noise."""
    k = np.arange(n, dtype=float)
    covariance = 0.5 * (
        np.abs(k + 1.0) ** (2.0 * hurst)
        - 2.0 * np.abs(k) ** (2.0 * hurst)
        + np.abs(k - 1.0) ** (2.0 * hurst)
    )
    if sigma_loc:
        variance = sigma_loc * sigma_loc
        covariance[0] += 2.0 * variance
        if n > 1:
            covariance[1] -= variance
    return covariance


def toeplitz_logdet(first_row: np.ndarray) -> float:
    """Log determinant of a positive-definite symmetric Toeplitz matrix."""
    n = first_row.size
    if first_row[0] <= 0:
        raise np.linalg.LinAlgError("non-positive initial innovation variance")
    coefficients = np.empty(max(n - 1, 0), dtype=float)
    innovation = float(first_row[0])
    logdet = math.log(innovation)
    for order in range(1, n):
        if order == 1:
            reflection = float(first_row[1] / innovation)
        else:
            reflection = float(
                (first_row[order] - coefficients[: order - 1] @ first_row[1:order][::-1])
                / innovation
            )
            previous = coefficients[: order - 1].copy()
            coefficients[: order - 1] = previous - reflection * previous[::-1]
        coefficients[order - 1] = reflection
        innovation *= 1.0 - reflection * reflection
        if innovation <= 0 or not np.isfinite(innovation):
            raise np.linalg.LinAlgError("Toeplitz covariance is not positive definite")
        logdet += math.log(innovation)
    return logdet


def _quadratic_forms_from_first_inverse_column(
    reversed_fft: np.ndarray,
    first_inverse_column: np.ndarray,
    n: int,
    nfft: int,
) -> np.ndarray:
    """Compute y' T^-1 y for all rows using Gohberg--Semencul."""
    x = first_inverse_column
    z = np.concatenate(([0.0], x[:0:-1]))
    xfft = np.fft.rfft(x, n=nfft)
    zfft = np.fft.rfft(z, n=nfft)
    conv_x = np.fft.irfft(reversed_fft * xfft[None, :], n=nfft, axis=1)[:, :n]
    conv_z = np.fft.irfft(reversed_fft * zfft[None, :], n=nfft, axis=1)[:, :n]
    q = (np.einsum("ij,ij->i", conv_x, conv_x)
         - np.einsum("ij,ij->i", conv_z, conv_z)) / x[0]
    if np.any(q <= 0) or not np.all(np.isfinite(q)):
        raise FloatingPointError("non-positive Gaussian quadratic form")
    return q


def _parabolic_minimum(grid: np.ndarray, objective: np.ndarray) -> np.ndarray:
    indices = np.argmin(objective, axis=1)
    out = grid[indices].copy()
    step = float(grid[1] - grid[0])
    for row, index in enumerate(indices):
        if 0 < index < grid.size - 1:
            left, center, right = objective[row, index - 1:index + 2]
            denominator = left - 2.0 * center + right
            if denominator > 0:
                offset = 0.5 * (left - right) / denominator
                out[row] = grid[index] + float(np.clip(offset, -1.0, 1.0)) * step
    return out


def _profile_intervals(grid: np.ndarray, objective: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low = np.empty(objective.shape[0])
    high = np.empty(objective.shape[0])
    for row_index, row in enumerate(objective):
        minimum = int(np.argmin(row))
        target = float(row[minimum] + LR95)
        left = np.flatnonzero(row[:minimum] > target)
        if left.size:
            i = int(left[-1])
            fraction = (target - row[i]) / (row[i + 1] - row[i])
            low[row_index] = grid[i] + fraction * (grid[i + 1] - grid[i])
        else:
            low[row_index] = grid[0]
        right = np.flatnonzero(row[minimum + 1:] > target)
        if right.size:
            j = minimum + 1 + int(right[0])
            fraction = (target - row[j - 1]) / (row[j] - row[j - 1])
            high[row_index] = grid[j - 1] + fraction * (grid[j] - grid[j - 1])
        else:
            high[row_index] = grid[-1]
    return low, high


def exact_gaussian_mle(paths: np.ndarray, sigma_loc: float) -> dict[str, np.ndarray]:
    """Exact fGn Gaussian profile likelihood for every trajectory."""
    increments = np.diff(paths, axis=1)
    count, n = increments.shape
    nfft = next_fast_len(2 * n - 1)
    reversed_fft = np.fft.rfft(increments[:, ::-1], n=nfft, axis=1)
    objective = np.empty((count, H_GRID.size), dtype=float)
    unit = np.zeros(n, dtype=float)
    unit[0] = 1.0
    for column, hurst in enumerate(H_GRID):
        covariance = fgn_covariance(n, float(hurst), sigma_loc)
        logdet = toeplitz_logdet(covariance)
        first_inverse = solve_toeplitz(
            (covariance, covariance), unit, check_finite=False
        )
        quadratic = _quadratic_forms_from_first_inverse_column(
            reversed_fft, first_inverse, n, nfft
        )
        if sigma_loc == 0.0:
            # Profile the unknown signal variance analytically.
            objective[:, column] = logdet + n * np.log(quadratic / n)
        else:
            # Oracle noisy benchmark: both the true localization variance and
            # the unit fGn innovation variance are fixed.
            objective[:, column] = logdet + quadratic
    estimates_h = _parabolic_minimum(H_GRID, objective)
    low_h, high_h = _profile_intervals(H_GRID, objective)
    return {
        "estimate": 2.0 * estimates_h,
        "low": 2.0 * low_h,
        "high": 2.0 * high_h,
        "objective": objective,
    }


def summarize(method: dict[str, np.ndarray]) -> dict[str, float]:
    estimate = method["estimate"]
    low, high = method["low"], method["high"]
    return {
        "mean": float(np.mean(estimate)),
        "sd": float(np.std(estimate, ddof=1)),
        "bias": float(np.mean(estimate) - ALPHA),
        "mean_interval_width": float(np.mean(high - low)),
        "coverage": float(np.mean((low <= ALPHA) & (ALPHA <= high))),
    }


def _macro_tag(n: int, noise: float) -> str:
    length = {LENGTHS[0]: "Tshort", LENGTHS[1]: "Tmid", LENGTHS[2]: "Tlong"}[n]
    return length + ("Noise" if noise else "")


def write_tex(payload: dict) -> None:
    method_names = {"ols": "Ols", "gls": "Gls", "mle": "Mle"}
    macros: dict[str, str] = {
        "BatNRep": str(N_REPLICATES),
        "BatAlphaTrue": f"{ALPHA:.2f}",
        "BatNoiseSigma": f"{NOISE_LEVELS[1]:.1f}",
    }
    for condition in payload["conditions"]:
        tag = _macro_tag(condition["n_steps"], condition["sigma_loc"])
        for method, title in method_names.items():
            row = condition["methods"][method]
            macros[f"Bat{title}Mean{tag}"] = f"{row['mean']:.3f}"
            macros[f"Bat{title}Sd{tag}"] = f"{row['sd']:.3f}"
            macros[f"Bat{title}Bias{tag}"] = f"{row['bias']:+.3f}"
            macros[f"Bat{title}Width{tag}"] = f"{row['mean_interval_width']:.3f}"
            macros[f"Bat{title}Cov{tag}"] = f"{row['coverage']:.3f}"
    clean_long = next(
        row for row in payload["conditions"]
        if row["n_steps"] == LENGTHS[-1] and row["sigma_loc"] == 0.0
    )
    gain = 100.0 * (1.0 - clean_long["methods"]["mle"]["sd"]
                    / clean_long["methods"]["ols"]["sd"])
    macros["BatMleGainPct"] = f"{gain:.0f}\\%"
    lines = ["% GENERATED by src/estimator_battery.py. Do not edit manually."]
    lines.extend(rf"\newcommand{{\{key}}}{{{value}}}" for key, value in sorted(macros.items()))
    (SECTIONS / "numbers_battery.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    table = [
        "% GENERATED by src/estimator_battery.py. Do not edit manually.",
        r"\begin{longtable}{@{}rrlrrrrr@{}}",
        r"\caption{Estimator battery for $\alpha=0.70$: mean 95\% interval width and empirical coverage (GLS and the noisy likelihood are oracle benchmarks).}\label{tab:battery}\\",
        r"\toprule",
        r"$T$ & $\sigma_{\rm loc}$ & Method & Mean & SD & Bias & Width & Coverage \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"$T$ & $\sigma_{\rm loc}$ & Method & Mean & SD & Bias & Width & Coverage \\",
        r"\midrule",
        r"\endhead",
    ]
    labels = {"ols": "OLS (naive interval)", "gls": "oracle GLS", "mle": "exact Gaussian"}
    for condition in payload["conditions"]:
        for method in ("ols", "gls", "mle"):
            row = condition["methods"][method]
            table.append(
                f"{condition['n_steps']} & {condition['sigma_loc']:.1f} & {labels[method]} & "
                f"{row['mean']:.3f} & {row['sd']:.3f} & {row['bias']:+.3f} & "
                f"{row['mean_interval_width']:.3f} & {row['coverage']:.3f} \\\\"
            )
        table.append(r"\addlinespace")
    table.extend([r"\bottomrule", r"\end{longtable}"])
    (SECTIONS / "table_battery.tex").write_text("\n".join(table) + "\n", encoding="utf-8", newline="\n")

    compact = [
        "% GENERATED by src/estimator_battery.py. Do not edit manually.",
        r"\begin{table*}[p]",
        r"\centering\small",
        r"\caption{Compact summary of the estimator battery at $T=4096$. The full table and \texttt{results/estimator\_battery.json} contain all six conditions.}\label{tab:battery}",
        r"\begin{tabular}{@{}rlrrrrr@{}}",
        r"\toprule",
        r"$\sigma_{\rm loc}$ & Method & Mean & SD & Bias & Width & Coverage \\",
        r"\midrule",
    ]
    for condition in payload["conditions"]:
        if condition["n_steps"] != LENGTHS[-1]:
            continue
        for method in ("ols", "gls", "mle"):
            row = condition["methods"][method]
            compact.append(
                f"{condition['sigma_loc']:.1f} & {labels[method]} & {row['mean']:.3f} & "
                f"{row['sd']:.3f} & {row['bias']:+.3f} & {row['mean_interval_width']:.3f} & "
                f"{row['coverage']:.3f} \\\\"
            )
    compact.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (SECTIONS / "table_battery_compact.tex").write_text(
        "\n".join(compact) + "\n", encoding="utf-8", newline="\n"
    )


def main() -> None:
    root = np.random.SeedSequence(SEED)
    children = root.spawn(len(LENGTHS) * len(NOISE_LEVELS))
    conditions = []
    child_index = 0
    for n in LENGTHS:
        for noise in NOISE_LEVELS:
            rng = np.random.default_rng(children[child_index])
            child_index += 1
            clean = fbm_paths(n, N_REPLICATES, rng, ALPHA)
            observed = clean if noise == 0.0 else clean + noise * rng.normal(size=clean.shape)
            _, lags, values = estimate_slopes(observed)
            methods = {
                "ols": summarize(ols_log_tamsd(lags, values)),
                "gls": summarize(gls_log_tamsd(lags, values)),
                "mle": summarize(exact_gaussian_mle(observed, noise)),
            }
            conditions.append({
                "n_steps": n,
                "sigma_loc": noise,
                "n_replicates": N_REPLICATES,
                "lags": lags.tolist(),
                "methods": methods,
            })
            print(n, noise, {name: {k: round(v, 4) for k, v in row.items()}
                              for name, row in methods.items()})
    payload = {
        "seed": SEED,
        "alpha_true": ALPHA,
        "hurst_grid": H_GRID.tolist(),
        "likelihood_ratio_cutoff_95": LR95,
        "gls_ridge_relative_to_diagonal": GLS_RIDGE,
        "noisy_likelihood": (
            "oracle: true localization sigma and unit fGn innovation variance fixed; H estimated"
        ),
        "clean_likelihood": "fGn innovation variance profiled analytically; H estimated",
        "conditions": conditions,
    }
    save_json("estimator_battery.json", payload)
    write_tex(payload)

