"""Known localisation noise, unknown amplitude: the control of manuscript Sec. 7.6 and S1.6.

    python scripts/joint_noise_known_sigma.py                # minutes on 16 processes
    python scripts/joint_noise_known_sigma.py --workers 8
    python scripts/joint_noise_known_sigma.py --tables       # macros from the stored results

``scripts/joint_noise_mle.py`` compares the joint likelihood, which estimates
the exponent, the fGn amplitude and the localisation variance, with an oracle
that fixes both nuisance quantities at their generating values.  The gap
between the two is the joint cost of estimating the amplitude and the noise.
This script measures the intermediate case that an independent calibration of
the noise provides: sigma_loc fixed at its true value and the amplitude s^2
estimated, on the same trajectories.

For a path of T steps the increments have covariance
s^2 Gamma_H + sigma_loc^2 M = s^2 (Gamma_H + r M), with r = sigma_loc^2 / s^2.
With sigma_loc known,

    -2 log L(H, s^2) = T log s^2 + log det(Gamma_H + r M) + q_r / s^2,

where q_r is the quadratic form of the increments in (Gamma_H + r M)^-1; it is
minimised over s^2 on a log grid of 49 values in [0.5, 2] with parabolic
refinement in log s^2 (analytically, s^2 = q / T, when sigma_loc = 0), and the
resulting profile in H is treated exactly as the battery treats its
likelihoods: the exponent is its refined minimiser and the 95 % interval the
likelihood-ratio interval.  A profile minimum on the edge of the amplitude grid
stops the run.

The trajectories are regenerated with the seed and the child layout of
``joint_noise_mle.py``; the oracle is recomputed on them and checked against
the per-trajectory oracle estimates stored in ``results/joint_noise_mle.json``
before anything is written.

Writes ``results/joint_noise_known_sigma.json`` and
``paper/sections/numbers_joint_noise_known.tex``.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joint_noise_mle as joint  # noqa: E402
from mkoif.io import environment_record, load_json, save_json, write_macros  # noqa: E402
from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.trajectories.battery import (  # noqa: E402
    H_GRID,
    LENGTHS,
    N_REPLICATES,
    NOISE_LEVELS,
    _parabolic_minimum,
    _profile_intervals,
    _quadratic_forms_from_first_inverse_column,
    fgn_covariance,
)
from mkoif.trajectories.config import ALPHA  # noqa: E402
from mkoif.trajectories.generators import fbm_paths  # noqa: E402

AMPLITUDES = np.exp(np.linspace(np.log(0.5), np.log(2.0), 49))
RESULT = "joint_noise_known_sigma.json"
SCRIPT = "scripts/joint_noise_known_sigma.py"
#: Largest admissible gap between the recomputed and the stored oracle estimates
#: (the exponent is read on the battery grid with parabolic refinement).
ORACLE_TOLERANCE = 1e-4


def known_noise_objective(increments: np.ndarray, sigma_true: float,
                          hurst_values: np.ndarray) -> dict[str, np.ndarray]:
    """-2 log L profiled over the amplitude, and the oracle, at a block of H values."""
    count, n = increments.shape
    nfft = next_fast_len(2 * n - 1)
    reversed_fft = np.fft.rfft(increments[:, ::-1], n=nfft, axis=1)
    out = {key: np.empty((count, len(hurst_values))) for key in ("known", "oracle", "edge")}
    log_amplitude = np.log(AMPLITUDES)
    rows_index = np.arange(count)
    for column, hurst in enumerate(hurst_values):
        unit = fgn_covariance(n, float(hurst), 0.0)
        if sigma_true == 0.0:
            logdet, first = joint.durbin_levinson(unit[None, :])
            quadratic = _quadratic_forms_from_first_inverse_column(reversed_fft, first[0], n, nfft)
            out["known"][:, column] = logdet[0] + n * np.log(quadratic / n)
            out["oracle"][:, column] = logdet[0] + quadratic
            out["edge"][:, column] = 0.0
            continue
        # s^2 Gamma_H + sigma^2 M = s^2 (Gamma_H + r M) with r = sigma^2 / s^2.
        ratios = sigma_true ** 2 / AMPLITUDES
        rows = np.tile(unit, (AMPLITUDES.size + 1, 1))
        rows[:-1, 0] += 2.0 * ratios
        rows[:-1, 1] -= ratios
        rows[-1] = fgn_covariance(n, float(hurst), sigma_true)  # oracle: s = 1, true sigma_loc
        logdet, first = joint.durbin_levinson(rows)
        quadratic = np.column_stack([
            _quadratic_forms_from_first_inverse_column(reversed_fft, first[j], n, nfft)
            for j in range(rows.shape[0])
        ])
        objective = (n * log_amplitude[None, :] + logdet[None, :-1]
                     + quadratic[:, :-1] / AMPLITUDES[None, :])
        index = np.argmin(objective, axis=1)
        value = objective[rows_index, index].copy()
        interior = (index > 0) & (index < AMPLITUDES.size - 1)
        i, r = index[interior], rows_index[interior]
        left, centre, right = objective[r, i - 1], objective[r, i], objective[r, i + 1]
        curvature = left - 2.0 * centre + right
        ok = curvature > 0
        refined = centre.copy()
        refined[ok] = centre[ok] - 0.125 * (left[ok] - right[ok]) ** 2 / curvature[ok]
        value[interior] = refined
        out["known"][:, column] = value
        out["edge"][:, column] = (~interior).astype(float)
        out["oracle"][:, column] = logdet[-1] + quadratic[:, -1]
    return out


def _task(arguments: tuple) -> dict[str, np.ndarray]:
    return known_noise_objective(*arguments)


def fit_condition(paths: np.ndarray, sigma_true: float, pool: ProcessPoolExecutor | None,
                  blocks: int) -> dict[str, dict]:
    increments = np.diff(paths, axis=1)
    tasks = [(increments, sigma_true, chunk) for chunk in np.array_split(H_GRID, blocks) if chunk.size]
    parts = list(pool.map(_task, tasks)) if pool else [_task(task) for task in tasks]
    joined = {key: np.concatenate([part[key] for part in parts], axis=1) for key in parts[0]}
    results = {}
    for method in ("known", "oracle"):
        objective = joined[method]
        estimate = 2.0 * _parabolic_minimum(H_GRID, objective)
        low, high = _profile_intervals(H_GRID, objective)
        results[method] = {"estimate": estimate, "low": 2.0 * low, "high": 2.0 * high}
    at_minimum = np.argmin(joined["known"], axis=1)
    results["edge_hits"] = int(np.sum(joined["edge"][np.arange(paths.shape[0]), at_minimum] > 0))
    return results


def summarize(method: dict[str, np.ndarray]) -> dict:
    estimate, low, high = method["estimate"], method["low"], method["high"]
    covered = (low <= ALPHA) & (ALPHA <= high)
    return {
        "mean": float(np.mean(estimate)),
        "sd": float(np.std(estimate, ddof=1)),
        "bias": float(np.mean(estimate) - ALPHA),
        "mean_interval_width": float(np.mean(high - low)),
        "coverage": float(np.mean(covered)),
        "covered": int(np.sum(covered)),
    }


def macros(payload: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    ratios, coverages = [], []
    for condition in payload["conditions"]:
        tag = joint._tag(condition["n_steps"], condition["sigma_loc"])
        known = condition["known_sigma"]
        out[f"JnkSd{tag}"] = f"{known['sd']:.3f}"
        out[f"JnkCov{tag}"] = f"{known['coverage']:.3f}"
        out[f"JnkWidth{tag}"] = f"{known['mean_interval_width']:.3f}"
        out[f"JnkBias{tag}"] = joint._signed(known["bias"])
        ratios.append(condition["sd_ratio_known_over_oracle"])
        coverages.append(known["coverage"])
    out.update({
        "JnkSdRatioLo": f"{min(ratios):.2f}",
        "JnkSdRatioHi": f"{max(ratios):.2f}",
        "JnkCovLo": f"{min(coverages):.3f}",
        "JnkCovHi": f"{max(coverages):.3f}",
    })
    return out


def write_outputs(payload: dict) -> None:
    path = write_macros("numbers_joint_noise_known.tex", macros(payload), SCRIPT)
    print(f"wrote {path.name}")


def run(workers: int) -> dict:
    stored = load_json(joint.RESULT)
    by_condition = {(c["n_steps"], c["sigma_loc"]): c for c in stored["conditions"]}
    children = np.random.SeedSequence(joint.SEED).spawn(len(LENGTHS) * len(NOISE_LEVELS))
    conditions = []
    start = time.perf_counter()
    pool = (ProcessPoolExecutor(max_workers=workers, initializer=joint._exclude_from_throttling)
            if workers > 1 else None)
    try:
        child_index = 0
        for n_steps in LENGTHS:
            for noise in NOISE_LEVELS:
                # joint_noise_mle.py's generation, child by child.
                rng = np.random.default_rng(children[child_index])
                child_index += 1
                clean = fbm_paths(n_steps, N_REPLICATES, rng, ALPHA)
                observed = clean if noise == 0.0 else clean + noise * rng.normal(size=clean.shape)
                fitted = fit_condition(observed, noise, pool, blocks=max(1, 2 * workers))
                if fitted["edge_hits"]:
                    raise SystemExit(f"T={n_steps} sigma={noise}: {fitted['edge_hits']} amplitude "
                                     "estimates on the edge of the grid; widen AMPLITUDES")
                reference = by_condition[(n_steps, noise)]
                stored_oracle = np.asarray(reference["per_trajectory"]["oracle_alpha"])
                gap = float(np.max(np.abs(fitted["oracle"]["estimate"] - stored_oracle)))
                if gap > ORACLE_TOLERANCE:
                    raise SystemExit(f"T={n_steps} sigma={noise}: oracle differs from "
                                     f"{joint.RESULT} by {gap:.2e}; the trajectories are not the stored ones")
                known = summarize(fitted["known"])
                oracle_sd = reference["methods"]["oracle"]["sd"]
                joint_sd = reference["methods"]["joint"]["sd"]
                conditions.append({
                    "n_steps": n_steps,
                    "sigma_loc": noise,
                    "n_replicates": N_REPLICATES,
                    "known_sigma": known,
                    "oracle_check_max_abs_difference": gap,
                    "sd_ratio_known_over_oracle": known["sd"] / oracle_sd,
                    "sd_ratio_joint_over_oracle": joint_sd / oracle_sd,
                    "per_trajectory": {
                        "known_alpha": joint._rounded(fitted["known"]["estimate"]),
                        "known_low": joint._rounded(fitted["known"]["low"]),
                        "known_high": joint._rounded(fitted["known"]["high"]),
                    },
                })
                print(f"T={n_steps:5d} sigma={noise:.1f}: known-sigma sd {known['sd']:.4f} "
                      f"cov {known['coverage']:.3f} ({known['covered']}/{N_REPLICATES}); "
                      f"sd ratio to oracle {known['sd'] / oracle_sd:.3f} (joint {joint_sd / oracle_sd:.3f}); "
                      f"oracle check {gap:.1e}  ({time.perf_counter() - start:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    return {
        "seed": joint.SEED,
        "trajectories": f"those of results/{joint.RESULT} (same seed and child layout)",
        "alpha_true": ALPHA,
        "n_replicates": N_REPLICATES,
        "hurst_grid": H_GRID.tolist(),
        "amplitude_grid": AMPLITUDES.tolist(),
        "known_sigma_likelihood": (
            "exact Gaussian likelihood of the increments, covariance s^2 Gamma_H + sigma_loc^2 M with "
            "sigma_loc fixed at its true value; s^2 minimised on amplitude_grid with parabolic refinement "
            "in log s^2 (analytically when sigma_loc = 0); H profiled on hurst_grid"
        ),
        "oracle_tolerance": ORACLE_TOLERANCE,
        "conditions": conditions,
        "wall_clock_seconds": time.perf_counter() - start,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", action="store_true", help="rewrite the macros from the stored results")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 8))
    args = parser.parse_args()
    ensure_output_dirs()
    if args.tables:
        write_outputs(load_json(RESULT))
        return 0
    joint._exclude_from_throttling()
    payload = run(args.workers)
    payload["environment"] = environment_record(seed=joint.SEED, workers=args.workers)
    save_json(RESULT, payload)
    print(f"wrote results/{RESULT} ({payload['wall_clock_seconds'] / 60:.1f} min)")
    write_outputs(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
