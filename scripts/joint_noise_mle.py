"""Joint estimation of exponent, amplitude and localisation noise (manuscript Sec. 7.6, S1.6).

    python scripts/joint_noise_mle.py                # simulate and fit; minutes on 20 processes
    python scripts/joint_noise_mle.py --workers 8
    python scripts/joint_noise_mle.py --tables       # macros and table from the stored results

The estimator battery (``scripts/run_estimator_battery.py``) evaluates the exact
Gaussian likelihood of the fGn increments as an oracle: with localisation noise
it fixes the noise variance and the unit fGn amplitude at their generating
values.  This script removes both assumptions.  For a path of T steps the
increments of the observed positions y_t = x_t + sigma_loc eps_t are Gaussian
with Toeplitz covariance s^2 Gamma_H + sigma_loc^2 M, where Gamma_H is the unit
fGn autocovariance and M has first row (2, -1, 0, ...).  With
r = sigma_loc^2 / s^2 the amplitude is profiled analytically, s^2 = q / T with q
the quadratic form of the increments in (Gamma_H + r M)^-1, which leaves

    L(H, r) = log det(Gamma_H + r M) + T log(q / T).

At every H of the battery grid, L is evaluated on r in {0} U [1e-4, 1] (41
log-spaced values) and its minimum over r refined by parabolic interpolation in
log r.  The exponent alpha = 2H is the minimiser of that profile, refined as in
the battery, and its 95 % interval the likelihood-ratio interval with cutoff
3.841.  The noise estimate is read at the grid value of H that minimises the
profile: sigma_loc = (r s^2)^(1/2), with s^2 = q / T interpolated in log r with
the same parabola; it is zero when the minimum lies at r = 0.

The oracle is evaluated on the same trajectories: amplitude 1 and the true
sigma_loc fixed, as in the battery (in the clean rows it therefore also fixes
the amplitude, which the clean likelihood of the battery profiles).
Log determinants come from the Durbin--Levinson recursion, run on all values of
r at once; its last prediction coefficients give the first column of the
inverse, from which the Gohberg--Semencul formula evaluates every quadratic
form by FFT convolution, as in the battery.

The design repeats the battery's -- alpha = 0.70, T in {256, 1024, 4096},
sigma_loc in {0, 0.2}, 400 trajectories per condition -- with the battery's
layout of child seeds (``SeedSequence(SEED).spawn(6)``, length outer, noise
inner) and an independent root seed.  Values of H are spread over a process
pool; the result does not depend on the number of workers.

Writes ``results/joint_noise_mle.json``, ``paper/sections/numbers_joint_noise.tex``
and ``paper/sections/table_jointnoise.tex``.
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.fft import next_fast_len  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, load_json, save_json, write_macros  # noqa: E402
from mkoif.paths import SECTIONS, ensure_output_dirs  # noqa: E402
from mkoif.trajectories.battery import (  # noqa: E402
    H_GRID,
    LENGTHS,
    LR95,
    N_REPLICATES,
    NOISE_LEVELS,
    _parabolic_minimum,
    _profile_intervals,
    _quadratic_forms_from_first_inverse_column,
    fgn_covariance,
)
from mkoif.trajectories.config import ALPHA  # noqa: E402
from mkoif.trajectories.generators import fbm_paths  # noqa: E402

SEED = 20261209
RATIOS = np.concatenate(([0.0], np.geomspace(1e-4, 1.0, 41)))
RESULT = "joint_noise_mle.json"
SCRIPT = "scripts/joint_noise_mle.py"


# ---------------------------------------------------------------- numerics

def durbin_levinson(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log determinants and first inverse columns of symmetric Toeplitz matrices.

    ``rows`` holds the first rows, shape (m, n); the recursion runs on all m at
    once.  With prediction coefficients phi and innovation variances v, the log
    determinant is sum_k log v_k, and, the matrix being persymmetric, the first
    column of its inverse is [1, -phi_{n-1,1}, ..., -phi_{n-1,n-1}] / v_{n-1}.
    """
    rows = np.asarray(rows, dtype=float)
    m, n = rows.shape
    innovation = rows[:, 0].copy()
    if np.any(innovation <= 0):
        raise np.linalg.LinAlgError("non-positive initial innovation variance")
    logdet = np.log(innovation)
    phi = np.zeros((m, max(n - 1, 0)))
    for order in range(1, n):
        if order == 1:
            numerator = rows[:, 1].copy()
        else:
            numerator = rows[:, order] - np.einsum(
                "ij,ij->i", phi[:, :order - 1], rows[:, order - 1:0:-1]
            )
        reflection = numerator / innovation
        if order > 1:
            phi[:, :order - 1] -= reflection[:, None] * phi[:, order - 2::-1]
        phi[:, order - 1] = reflection
        innovation = innovation * (1.0 - reflection * reflection)
        if np.any(innovation <= 0) or not np.all(np.isfinite(innovation)):
            raise np.linalg.LinAlgError("Toeplitz covariance is not positive definite")
        logdet += np.log(innovation)
    first = np.empty((m, n))
    first[:, 0] = 1.0
    first[:, 1:] = -phi
    first /= innovation[:, None]
    return logdet, first


def minimise_over_ratio(objective: np.ndarray, quadratic: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Minimum over the noise ratio of L(H, r) for one H, per trajectory.

    ``objective`` and ``quadratic`` have one column per entry of ``RATIOS``.
    A minimum at a log-spaced r with both neighbours on the log scale is refined
    by the parabola through the three points in log r; a minimum at r = 0, at
    the first log-spaced value (whose left neighbour, r = 0, is off that scale)
    or at r = 1 is kept as it is.
    """
    count = objective.shape[0]
    rows = np.arange(count)
    index = np.argmin(objective, axis=1)
    value = objective[rows, index].copy()
    log_ratio = np.full(count, -np.inf)
    positive = index > 0
    log_ratio[positive] = np.log(RATIOS[index[positive]])
    log_q = np.log(quadratic[rows, index])
    step = float(np.log(RATIOS[2]) - np.log(RATIOS[1]))
    interior = (index >= 2) & (index <= RATIOS.size - 2)
    if np.any(interior):
        i = index[interior]
        r = rows[interior]
        left, centre, right = objective[r, i - 1], objective[r, i], objective[r, i + 1]
        curvature = left - 2.0 * centre + right
        ok = curvature > 0
        offset = np.zeros_like(centre)
        offset[ok] = np.clip(0.5 * (left[ok] - right[ok]) / curvature[ok], -1.0, 1.0)
        refined = centre.copy()
        refined[ok] = centre[ok] - 0.125 * (left[ok] - right[ok]) ** 2 / curvature[ok]
        value[interior] = refined
        log_ratio[interior] += offset * step
        q_left, q_centre, q_right = (np.log(quadratic[r, i - 1]), np.log(quadratic[r, i]),
                                     np.log(quadratic[r, i + 1]))
        log_q[interior] = (q_centre + 0.5 * (q_right - q_left) * offset
                           + 0.5 * (q_right - 2.0 * q_centre + q_left) * offset * offset)
    ratio = np.where(np.isfinite(log_ratio), np.exp(log_ratio), 0.0)
    amplitude = np.exp(log_q) / n
    return {"value": value, "ratio": ratio, "amplitude": amplitude}


def _profile_hurst_values(task: tuple) -> dict[str, np.ndarray]:
    """Joint profile and oracle objective at a block of H values (one worker task)."""
    increments, sigma_true, hurst_values = task
    count, n = increments.shape
    nfft = next_fast_len(2 * n - 1)
    reversed_fft = np.fft.rfft(increments[:, ::-1], n=nfft, axis=1)
    out = {key: np.empty((count, len(hurst_values)))
           for key in ("joint", "ratio", "amplitude", "oracle")}
    for column, hurst in enumerate(hurst_values):
        unit_fgn = fgn_covariance(n, float(hurst), 0.0)
        rows = np.tile(unit_fgn, (RATIOS.size + 1, 1))
        rows[:-1, 0] += 2.0 * RATIOS
        rows[:-1, 1] -= RATIOS
        rows[-1] = fgn_covariance(n, float(hurst), sigma_true)  # oracle: s = 1, true sigma_loc
        logdet, first = durbin_levinson(rows)
        quadratic = np.column_stack([
            _quadratic_forms_from_first_inverse_column(reversed_fft, first[j], n, nfft)
            for j in range(rows.shape[0])
        ])
        joint = logdet[None, :-1] + n * np.log(quadratic[:, :-1] / n)
        best = minimise_over_ratio(joint, quadratic[:, :-1], n)
        out["joint"][:, column] = best["value"]
        out["ratio"][:, column] = best["ratio"]
        out["amplitude"][:, column] = best["amplitude"]
        out["oracle"][:, column] = logdet[-1] + quadratic[:, -1]
    return out


def fit_condition(paths: np.ndarray, sigma_true: float, pool: ProcessPoolExecutor | None,
                  blocks: int) -> dict[str, dict]:
    """Joint and oracle estimates for every trajectory of one condition."""
    increments = np.diff(paths, axis=1)
    chunks = np.array_split(H_GRID, blocks)
    tasks = [(increments, sigma_true, chunk) for chunk in chunks if chunk.size]
    parts = list(pool.map(_profile_hurst_values, tasks)) if pool else [
        _profile_hurst_values(task) for task in tasks
    ]
    joined = {key: np.concatenate([part[key] for part in parts], axis=1) for key in parts[0]}
    results = {}
    for method in ("joint", "oracle"):
        objective = joined[method]
        estimate = 2.0 * _parabolic_minimum(H_GRID, objective)
        low, high = _profile_intervals(H_GRID, objective)
        results[method] = {"estimate": estimate, "low": 2.0 * low, "high": 2.0 * high}
    at_minimum = np.argmin(joined["joint"], axis=1)
    rows = np.arange(paths.shape[0])
    ratio = joined["ratio"][rows, at_minimum]
    amplitude = joined["amplitude"][rows, at_minimum]
    results["joint"]["sigma_loc"] = np.sqrt(ratio * amplitude)
    results["joint"]["amplitude"] = amplitude
    results["joint"]["at_zero"] = ratio == 0.0
    return results


# ---------------------------------------------------------------- summaries

def summarize(method: dict[str, np.ndarray]) -> dict:
    estimate, low, high = method["estimate"], method["low"], method["high"]
    row = {
        "mean": float(np.mean(estimate)),
        "sd": float(np.std(estimate, ddof=1)),
        "bias": float(np.mean(estimate) - ALPHA),
        "mean_interval_width": float(np.mean(high - low)),
        "coverage": float(np.mean((low <= ALPHA) & (ALPHA <= high))),
    }
    if "sigma_loc" in method:
        sigma = method["sigma_loc"]
        row.update({
            "sigma_loc_median": float(np.median(sigma)),
            "sigma_loc_q25": float(np.quantile(sigma, 0.25)),
            "sigma_loc_q75": float(np.quantile(sigma, 0.75)),
            "percent_at_zero": float(100.0 * np.mean(method["at_zero"])),
            "amplitude_median": float(np.median(method["amplitude"])),
        })
    return row


def _tag(n_steps: int, sigma_loc: float) -> str:
    length = {LENGTHS[0]: "Tshort", LENGTHS[1]: "Tmid", LENGTHS[2]: "Tlong"}[n_steps]
    return length + ("Noise" if sigma_loc else "Clean")


def _signed(value: float) -> str:
    text = f"{value:+.3f}"
    return "+0.000" if text == "-0.000" else text


def macros(payload: dict) -> dict[str, str]:
    out = {"JntNRep": str(payload["n_replicates"]), "JntSeed": str(payload["seed"])}
    ratios, coverages, clean_bias = [], [], []
    for condition in payload["conditions"]:
        tag = _tag(condition["n_steps"], condition["sigma_loc"])
        for prefix, method in (("Jnt", "joint"), ("Orc", "oracle")):
            row = condition["methods"][method]
            out[f"{prefix}Mean{tag}"] = f"{row['mean']:.3f}"
            out[f"{prefix}Sd{tag}"] = f"{row['sd']:.3f}"
            out[f"{prefix}Bias{tag}"] = _signed(row["bias"])
            out[f"{prefix}Width{tag}"] = f"{row['mean_interval_width']:.3f}"
            out[f"{prefix}Cov{tag}"] = f"{row['coverage']:.3f}"
        joint = condition["methods"]["joint"]
        out[f"JntSigmaMed{tag}"] = f"{joint['sigma_loc_median']:.3f}"
        out[f"JntSigmaLo{tag}"] = f"{joint['sigma_loc_q25']:.3f}"
        out[f"JntSigmaHi{tag}"] = f"{joint['sigma_loc_q75']:.3f}"
        out[f"JntZero{tag}"] = f"{joint['percent_at_zero']:.0f}"
        ratios.append(joint["sd"] / condition["methods"]["oracle"]["sd"])
        coverages.append(joint["coverage"])
        if not condition["sigma_loc"]:
            clean_bias.append(joint["bias"])
    zeros = [c["methods"]["joint"]["percent_at_zero"] for c in payload["conditions"]]
    out.update({
        "JntSdRatioLo": f"{min(ratios):.1f}",
        "JntSdRatioHi": f"{max(ratios):.1f}",
        "JntCovLo": f"{min(coverages):.3f}",
        "JntCovHi": f"{max(coverages):.3f}",
        "JntBiasMaxClean": _signed(max(clean_bias)),
        "JntZeroLo": f"{min(zeros):.0f}",
        "JntZeroHi": f"{max(zeros):.0f}",
        # Monte Carlo standard error of a coverage near 0.95 at this replication.
        "JntCovMcse": f"{np.sqrt(0.95 * 0.05 / payload['n_replicates']):.3f}",
    })
    return out


def table(payload: dict) -> str:
    lines = [
        f"% GENERATED by {SCRIPT} from results/{RESULT}. Do not edit manually.",
        r"\begin{table}[H]",
        r"\caption{\RevC{Joint estimation of exponent, amplitude and localisation noise for "
        rf"$\alpha={payload['alpha_true']:.2f}$ ({payload['n_replicates']} trajectories per condition, "
        rf"seed {payload['seed']}): the joint exact Gaussian likelihood, with the fGn amplitude profiled "
        r"analytically and the noise ratio numerically, against the oracle that fixes the amplitude and "
        r"the localisation variance at their true values, on the same trajectories. Width and coverage "
        r"refer to the 95\,\% profile-likelihood interval of $\alpha$; the last two columns give the "
        r"estimated localisation standard deviation and the percentage of trajectories whose estimate "
        r"lies on the boundary $\hat\sigma_{\rm loc}=0$.}}",
        r"\label{tab:jointnoise}",
        r"\centering\small\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}>{\RevCon}r>{\RevCon}r>{\RevCon}l>{\RevCon}r>{\RevCon}r>{\RevCon}r"
        r">{\RevCon}r>{\RevCon}r>{\RevCon}l>{\RevCon}r@{}}",
        r"\toprule",
        r"$T$ & $\sigma_{\rm loc}$ & Method & Mean & SD & Bias & Width & Coverage & "
        r"$\hat\sigma_{\rm loc}$, median [IQR] & At 0 (\%) \\",
        r"\midrule",
    ]
    for position, condition in enumerate(payload["conditions"]):
        if position:
            lines.append(r"\addlinespace")
        lead = f"{condition['n_steps']} & {condition['sigma_loc']:.1f}"
        for method in ("joint", "oracle"):
            row = condition["methods"][method]
            cells = (f"{row['mean']:.3f} & {row['sd']:.3f} & {_signed(row['bias'])} & "
                     f"{row['mean_interval_width']:.3f} & {row['coverage']:.3f}")
            if method == "joint":
                noise = (f"{row['sigma_loc_median']:.3f} [{row['sigma_loc_q25']:.3f}, "
                         f"{row['sigma_loc_q75']:.3f}] & {row['percent_at_zero']:.0f}")
            else:
                noise = "-- & --"
            lines.append(f"{lead} & {method} & {cells} & {noise} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def write_outputs(payload: dict) -> None:
    macro_path = write_macros("numbers_joint_noise.tex", macros(payload), SCRIPT)
    table_path = SECTIONS / "table_jointnoise.tex"
    table_path.write_text(table(payload), encoding="utf-8", newline="\n")
    print(f"wrote {macro_path.name} and {table_path.name}")


# ---------------------------------------------------------------- driver

def _exclude_from_throttling() -> None:
    """Opt this process out of execution-speed throttling (Windows only)."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class _State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    state = _State(1, 0x1, 0x0)  # current version, EXECUTION_SPEED controlled, not throttled
    handle = kernel32.GetCurrentProcess()
    kernel32.SetProcessInformation(handle, 4, ctypes.byref(state), ctypes.sizeof(state))
    kernel32.SetPriorityClass(handle, 0x4000)  # below normal: the desktop stays responsive


def _rounded(values: np.ndarray) -> list[float]:
    return [round(float(v), 5) for v in values]


def run(workers: int) -> dict:
    children = np.random.SeedSequence(SEED).spawn(len(LENGTHS) * len(NOISE_LEVELS))
    conditions = []
    start = time.perf_counter()
    pool = ProcessPoolExecutor(max_workers=workers, initializer=_exclude_from_throttling) if workers > 1 else None
    try:
        child_index = 0
        for n_steps in LENGTHS:
            for noise in NOISE_LEVELS:
                # The battery's generation, child by child, with this script's root seed.
                rng = np.random.default_rng(children[child_index])
                child_index += 1
                clean = fbm_paths(n_steps, N_REPLICATES, rng, ALPHA)
                observed = clean if noise == 0.0 else clean + noise * rng.normal(size=clean.shape)
                fitted = fit_condition(observed, noise, pool, blocks=max(1, 2 * workers))
                methods = {name: summarize(fitted[name]) for name in ("joint", "oracle")}
                conditions.append({
                    "n_steps": n_steps,
                    "sigma_loc": noise,
                    "n_replicates": N_REPLICATES,
                    "methods": methods,
                    "per_trajectory": {
                        "joint_alpha": _rounded(fitted["joint"]["estimate"]),
                        "joint_low": _rounded(fitted["joint"]["low"]),
                        "joint_high": _rounded(fitted["joint"]["high"]),
                        "joint_sigma_loc": _rounded(fitted["joint"]["sigma_loc"]),
                        "oracle_alpha": _rounded(fitted["oracle"]["estimate"]),
                    },
                })
                j, o = methods["joint"], methods["oracle"]
                print(
                    f"T={n_steps:5d} sigma={noise:.1f}: joint mean {j['mean']:.3f} sd {j['sd']:.3f} "
                    f"cov {j['coverage']:.3f} width {j['mean_interval_width']:.3f} | oracle mean {o['mean']:.3f} "
                    f"sd {o['sd']:.3f} cov {o['coverage']:.3f} | sigma_hat {j['sigma_loc_median']:.3f} "
                    f"at 0 {j['percent_at_zero']:.0f}%  ({time.perf_counter() - start:.0f} s)",
                    flush=True,
                )
    finally:
        if pool is not None:
            pool.shutdown()
    return {
        "seed": SEED,
        "alpha_true": ALPHA,
        "n_replicates": N_REPLICATES,
        "hurst_grid": H_GRID.tolist(),
        "noise_ratio_grid": RATIOS.tolist(),
        "likelihood_ratio_cutoff_95": LR95,
        "joint_likelihood": (
            "exact Gaussian likelihood of the increments, covariance s^2 Gamma_H + sigma_loc^2 M; "
            "s^2 profiled analytically, r = sigma_loc^2/s^2 minimised on noise_ratio_grid with parabolic "
            "refinement in log r; H profiled on hurst_grid; sigma_loc read at the grid H of the minimum"
        ),
        "oracle_likelihood": "unit fGn amplitude and true sigma_loc fixed; H estimated",
        "conditions": conditions,
        "wall_clock_seconds": time.perf_counter() - start,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", action="store_true", help="rewrite macros and table from the stored results")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 8))
    args = parser.parse_args()
    ensure_output_dirs()
    if args.tables:
        write_outputs(load_json(RESULT))
        return 0
    _exclude_from_throttling()
    payload = run(args.workers)
    payload["environment"] = environment_record(seed=SEED, workers=args.workers)
    save_json(RESULT, payload)
    print(f"wrote results/{RESULT} ({payload['wall_clock_seconds'] / 60:.1f} min)")
    write_outputs(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
