"""The trajectory-domain studies: degeneracy, robustness, identifiability, refinement.

Verbatim from the Version 5 package (``src/reproduce.py``).  Each study returns
its payload and writes it to ``results/``; the runner in
``scripts/run_trajectory_study.py`` sequences them and emits the LaTeX macros.
"""

from __future__ import annotations

import json
import math
import re

import numpy as np

from ..io import save_json
from ..paths import PAPER, RESULTS, SECTIONS
from .config import (
    ALPHA,
    DD_SUBSTEPS,
    FIXED_LAGS,
    HURST,
    N_BATCH,
    N_STEP,
    N_SWEEP_STEP,
    N_SWEEP_TRAJ,
    N_TRAJ,
    SEED,
    SWEEP_ALPHAS,
    SWEEP_SEEDS,
)
from .generators import (
    ctrw_paths,
    diffusing_diffusivity_paths,
    fbm_paths,
    fgn_batch,
    sbm_paths,
    slope,
    tamsd,
)


def _observable_vector(paths: np.ndarray, lags: np.ndarray, ta: np.ndarray, n: int) -> dict:
    eam = np.mean(paths * paths, axis=0)
    fit_times = np.arange(32, n + 1)
    ea_slope = slope(fit_times, eam[32:])
    ta_slope = slope(lags[1:], np.mean(ta, axis=0)[1:])
    eb_values = tamsd(paths, np.array([n // 32]))[:, 0]
    aged = paths[:, n // 4 + n // 8] - paths[:, n // 4]
    fresh = paths[:, n // 8] - paths[:, 0]
    displacement = paths[:, -1] - paths[:, n // 2]
    centered = displacement - displacement.mean()
    return {
        "ea_slope": ea_slope,
        "ta_slope": ta_slope,
        "ergodicity_breaking": float(np.var(eb_values) / np.mean(eb_values) ** 2),
        "ageing_ratio": float(np.mean(aged**2) / np.mean(fresh**2)),
        "kurtosis": float(np.mean(centered**4) / np.mean(centered**2) ** 2),
    }


def analyse_process(name: str, paths: np.ndarray, anomalous: bool, alpha: float = ALPHA) -> dict:
    n = paths.shape[1] - 1
    if anomalous:
        scale = math.sqrt(1.0 / np.mean(paths[:, n // 2] ** 2))
        paths = paths * scale
    lags = np.unique(np.geomspace(1, n // 8, 32).astype(int))
    ta = tamsd(paths, lags)
    eam = np.mean(paths * paths, axis=0)
    summary = _observable_vector(paths, lags, ta, n)
    batch_values = []
    for group in np.array_split(np.arange(paths.shape[0]), N_BATCH):
        batch_values.append(_observable_vector(paths[group], lags, ta[group], n))
    mcse = {
        key: float(np.std([row[key] for row in batch_values], ddof=1) / math.sqrt(N_BATCH))
        for key in summary
    }
    return {
        "name": name,
        **summary,
        "mcse": mcse,
        "eam": eam.tolist(),
        "lags": lags.tolist(),
        "mean_tamsd": np.mean(ta, axis=0).tolist(),
        "sample_tamsd": ta[:40].tolist(),
    }


def degeneracy_study(rng: np.random.Generator) -> dict:
    generators = [
        ("CTRW", ctrw_paths, True),
        ("fBm", fbm_paths, True),
        ("SBM", sbm_paths, True),
        ("DD", diffusing_diffusivity_paths, False),
    ]
    processes = {}
    for name, generator, anomalous in generators:
        paths = generator(N_STEP, N_TRAJ, rng)
        processes[name] = analyse_process(name, paths, anomalous)
        del paths
    slopes = [processes[name]["ea_slope"] for name in ("CTRW", "fBm", "SBM")]
    payload = {
        "seed": SEED,
        "alpha_target": ALPHA,
        "n_trajectories": N_TRAJ,
        "n_steps": N_STEP,
        "slope_mean": float(np.mean(slopes)),
        "slope_spread": float(max(slopes) - min(slopes)),
        "processes": processes,
    }
    save_json("degeneracy.json", payload)
    return payload


def robustness_sweep() -> dict:
    """Independent-seed sensitivity of the central MSD degeneracy claim."""
    generators = (("CTRW", ctrw_paths), ("fBm", fbm_paths), ("SBM", sbm_paths))
    raw: dict[str, dict[str, list[dict]]] = {}
    for alpha in SWEEP_ALPHAS:
        alpha_key = f"{alpha:.2f}"
        raw[alpha_key] = {name: [] for name, _ in generators}
        for seed in SWEEP_SEEDS:
            rng = np.random.default_rng(seed + int(alpha * 1000))
            for name, generator in generators:
                paths = generator(N_SWEEP_STEP, N_SWEEP_TRAJ, rng, alpha)
                scale = math.sqrt(1.0 / np.mean(paths[:, N_SWEEP_STEP // 2] ** 2))
                paths *= scale
                times = np.arange(32, N_SWEEP_STEP + 1)
                ea = slope(times, np.mean(paths * paths, axis=0)[32:])
                eb_values = tamsd(paths, np.array([N_SWEEP_STEP // 32]))[:, 0]
                aged = paths[:, 3 * N_SWEEP_STEP // 8] - paths[:, N_SWEEP_STEP // 4]
                fresh = paths[:, N_SWEEP_STEP // 8] - paths[:, 0]
                raw[alpha_key][name].append({
                    "seed": seed,
                    "ea_slope": ea,
                    "eb": float(np.var(eb_values) / np.mean(eb_values) ** 2),
                    "ageing": float(np.mean(aged * aged) / np.mean(fresh * fresh)),
                })
                del paths
    summary = {}
    for alpha_key, by_name in raw.items():
        summary[alpha_key] = {}
        for name, rows in by_name.items():
            summary[alpha_key][name] = {
                field: {"mean": float(np.mean([r[field] for r in rows])),
                        "seed_sd": float(np.std([r[field] for r in rows], ddof=1))}
                for field in ("ea_slope", "eb", "ageing")
            }
    payload = {
        "alphas": list(SWEEP_ALPHAS), "seeds": list(SWEEP_SEEDS),
        "n_trajectories_per_cell": N_SWEEP_TRAJ, "n_steps": N_SWEEP_STEP,
        "raw": raw, "summary": summary,
    }
    save_json("robustness_sweep.json", payload)
    return payload


def estimate_slopes(
    paths: np.ndarray,
    all_integer_lags: bool = False,
    lags: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = paths.shape[1] - 1
    if lags is None:
        max_lag = max(4, n // 10)
        lags = (np.arange(1, max_lag + 1) if all_integer_lags else
                np.unique(np.geomspace(1, max_lag, min(30, max_lag)).astype(int)))
    values = tamsd(paths, lags)
    estimates = np.array([slope(lags, row) for row in values])
    return estimates, lags, values


def identifiability_study(rng: np.random.Generator) -> dict:
    lengths = np.array([64, 128, 256, 512, 1024, 2048, 4096])
    noise_levels = [0.0, 0.05, 0.20]
    n_rep = 400
    summary: dict[str, dict[str, list[float]]] = {
        str(noise): {"mean": [], "sd": []} for noise in noise_levels
    }
    fixed_window: dict[str, dict[str, list[float]]] = {
        str(noise): {"lengths": [], "mean": [], "sd": []} for noise in noise_levels
    }
    long_clean = None
    long_ctrw = None
    surface_lags = None
    surface_values = None
    for n in lengths:
        clean = fbm_paths(int(n), n_rep, rng)
        for noise in noise_levels:
            observed = clean + noise * rng.normal(size=clean.shape) if noise else clean
            estimates, lags, values = estimate_slopes(observed)
            summary[str(noise)]["mean"].append(float(estimates.mean()))
            summary[str(noise)]["sd"].append(float(estimates.std(ddof=1)))
            if n >= 512:
                # Fixed absolute lag window, independent of T: isolates the
                # persistence of the localization-noise bias from the dilution
                # produced by the default max-lag = T/10 rule.
                est_fx, _, _ = estimate_slopes(observed, lags=FIXED_LAGS)
                est_fx = est_fx[np.isfinite(est_fx)]
                fixed_window[str(noise)]["lengths"].append(int(n))
                fixed_window[str(noise)]["mean"].append(float(est_fx.mean()))
                fixed_window[str(noise)]["sd"].append(float(est_fx.std(ddof=1)))
            if n == 1024 and noise == 0.0:
                order = np.argsort(np.abs(estimates - np.median(estimates)))
                surface_lags = lags
                surface_values = values
                representative = values[order[0]]
        if n == lengths[-1]:
            long_clean = clean

    assert long_clean is not None and surface_lags is not None and surface_values is not None
    f_est, long_lags, _ = estimate_slopes(long_clean)
    f_est_all, all_lags, _ = estimate_slopes(long_clean, all_integer_lags=True)
    long_ctrw = ctrw_paths(int(lengths[-1]), n_rep, rng)
    c_est_raw, _, _ = estimate_slopes(long_ctrw)
    immobile_ctrw = int(np.count_nonzero(np.ptp(long_ctrw, axis=1) == 0.0))
    c_est = c_est_raw[np.isfinite(c_est_raw)]
    f_est = f_est[np.isfinite(f_est)]
    f_est_all = f_est_all[np.isfinite(f_est_all)]
    if f_est.size < n_rep or c_est.size < int(0.8 * n_rep):
        raise RuntimeError("too many undefined single-trajectory slope estimates")

    # ---- Misfit surface in PIVOT coordinates (alpha, log a*) -----------------
    # a* is the TAMSD amplitude at the weighted-geometric-mean lag Delta*.
    # In these coordinates the slope-intercept correlation of the weighted
    # linear model vanishes identically; the uncentered correlation
    # r = -<x>_w / sqrt(<x^2>_w) is recorded only to document that the
    # previously reported value was a data-free property of the lag grid.
    log_lags = np.log(surface_lags.astype(float))
    log_obs = np.log(representative)
    log_samples = np.log(np.maximum(surface_values, np.finfo(float).tiny))
    sigma = np.maximum(np.std(log_samples, axis=0, ddof=1), 0.08)
    weights = 1.0 / sigma**2
    log_pivot = float(np.sum(weights * log_lags) / np.sum(weights))
    x_centered = log_lags - log_pivot
    a_center = float(np.sum(weights * log_obs) / np.sum(weights))
    alpha_grid = np.linspace(0.48, 0.92, 221)
    loga_grid = np.linspace(a_center - 0.55, a_center + 0.55, 221)
    aa, la = np.meshgrid(alpha_grid, loga_grid)
    model = la[:, :, None] + aa[:, :, None] * x_centered[None, None, :]
    misfit = np.sum(((log_obs[None, None, :] - model) / sigma[None, None, :]) ** 2, axis=2)
    misfit -= misfit.min()

    design_u = np.column_stack([log_lags, np.ones_like(log_lags)])
    cov_u = np.linalg.inv(design_u.T @ (weights[:, None] * design_u))
    corr_artifact = float(cov_u[0, 1] / math.sqrt(cov_u[0, 0] * cov_u[1, 1]))
    design_c = np.column_stack([x_centered, np.ones_like(x_centered)])
    cov_c = np.linalg.inv(design_c.T @ (weights[:, None] * design_c))
    corr_centered = float(cov_c[0, 1] / math.sqrt(cov_c[0, 0] * cov_c[1, 1]))
    # Profile of the misfit over the amplitude: invariant under amplitude
    # reparametrization, hence the honest summary of alpha uncertainty here.
    profile = misfit.min(axis=0)
    in_profile = alpha_grid[profile <= 2.30]
    alpha_width = float(in_profile.max() - in_profile.min()) if in_profile.size else float("nan")

    noise0 = summary["0.0"]
    noise2 = summary["0.2"]
    bias_clean = float(noise0["mean"][-1] - ALPHA)
    bias_total = float(noise2["mean"][-1] - ALPHA)

    payload = {
        "seed": SEED,
        "alpha_true": ALPHA,
        "n_replicates": n_rep,
        "lengths": lengths.tolist(),
        "noise_summary": summary,
        "fixed_window": {
            "lags": FIXED_LAGS.tolist(),
            "max_lag": int(FIXED_LAGS.max()),
            "summary": fixed_window,
        },
        "bias_decomposition": {
            "estimator_bias_sigma0_Tlong": bias_clean,
            "total_bias_sigma02_Tlong": bias_total,
            "noise_increment_Tlong": bias_total - bias_clean,
        },
        "surface": {
            "trajectory_length": 1024,
            "alpha_grid": alpha_grid.tolist(),
            "amplitude_grid": loga_grid.tolist(),
            "log_pivot_lag": log_pivot,
            "delta_weighted_misfit": misfit.tolist(),
            "correlation_centered": corr_centered,
            "correlation_uncentered_artifact": corr_artifact,
            "alpha_width_profile": alpha_width,
        },
        "misspecification": {
            "fbm_mean": float(f_est.mean()),
            "fbm_sd": float(f_est.std(ddof=1)),
            "ctrw_mean": float(c_est.mean()),
            "ctrw_sd": float(c_est.std(ddof=1)),
            "fbm_samples": f_est.tolist(),
            "ctrw_samples": c_est.tolist(),
            "ctrw_total": int(n_rep),
            "ctrw_valid": int(c_est.size),
            "ctrw_immobile": immobile_ctrw,
        },
        "estimator": {
            "lag_rule": "unique integer-rounded geomspace(1, floor(T/10), at most 30 points)",
            "fixed_window_rule": "unique integer-rounded geomspace(1, 51, 20), independent of T",
            "weighting": "unweighted ordinary least squares in log(TAMSD) versus log(lag)",
            "n_log_lags_at_T4096": int(long_lags.size),
            "n_all_integer_lags_at_T4096": int(all_lags.size),
            "fbm_sd_log_grid": float(f_est.std(ddof=1)),
            "fbm_sd_all_integer_grid": float(f_est_all.std(ddof=1)),
        },
    }
    save_json("identifiability.json", payload)
    return payload


def _dd_observables(paths: np.ndarray, n: int) -> dict:
    eb_values = tamsd(paths, np.array([n // 32]))[:, 0]
    aged = paths[:, 3 * n // 8] - paths[:, n // 4]
    fresh = paths[:, n // 8] - paths[:, 0]
    displacement = paths[:, -1] - paths[:, n // 2]
    centered = displacement - displacement.mean()
    return {
        "eb": float(np.var(eb_values) / np.mean(eb_values) ** 2),
        "ageing": float(np.mean(aged**2) / np.mean(fresh**2)),
        "kurtosis": float(np.mean(centered**4) / np.mean(centered**2) ** 2),
    }


def _dd_common_random_replicate(
    n: int, count: int, tau: float, substeps: tuple[int, ...], rng: np.random.Generator
) -> dict[int, np.ndarray]:
    """One replicate of every time step, driven by the same random numbers.

    The Ornstein--Uhlenbeck process is simulated once on the finest grid.  Any
    coarser grid whose step divides it is that same continuous path observed
    less often -- exactly, since an OU process sampled on any grid is again an
    exact AR(1) -- so subsampling it is not an approximation.  The displacement
    Gaussian of each unit step is shared across all grids as well.  What remains
    between two cells is therefore the discretisation of the integrated
    diffusivity and nothing else, which is what a refinement study has to
    isolate: with independent seeds per step the Monte Carlo error swamps it,
    and the resulting table is not evidence of convergence.
    """
    finest = max(substeps)
    dt = 1.0 / finest
    phi = math.exp(-dt / tau)
    innovation = math.sqrt(1.0 - phi * phi)
    y = rng.normal(size=count)
    paths = {sub: np.zeros((count, n + 1), dtype=float) for sub in substeps}
    for step in range(1, n + 1):
        integrated = {sub: np.zeros(count) for sub in substeps}
        for index in range(1, finest + 1):
            y = phi * y + innovation * rng.normal(size=count)
            for sub in substeps:
                stride = finest // sub
                if index % stride == 0:  # this fine point lies on the coarse grid
                    integrated[sub] += y * y / sub
        shared = rng.normal(size=count)  # common random number across grids
        for sub in substeps:
            paths[sub][:, step] = paths[sub][:, step - 1] + np.sqrt(2.0 * integrated[sub]) * shared
    return paths


def dd_central_convergence(substeps: tuple[int, ...] = (1, 8), seed_tag: int = 4242) -> dict:
    """Is the diffusing-diffusivity class converged *in the central experiment*?

    The refinement study runs at the sweep configuration; the figure, the
    signature matrix and the classifier run at the central one, and that is
    where the question has to be settled.  Common random numbers make the
    comparison paired, so the discretisation difference is resolved directly
    instead of being inferred from two independently seeded numbers.  Each
    observable is reported beside the Monte Carlo standard error the central
    study already quotes for it, which is the only scale on which "material"
    means anything.
    """
    paths = _dd_common_random_replicate(
        N_STEP, N_TRAJ, 200.0, substeps, np.random.default_rng(np.random.SeedSequence([SEED, seed_tag]))
    )
    coarse, fine = substeps[0], substeps[-1]
    analysed = {sub: analyse_process("DD", paths[sub], anomalous=False) for sub in substeps}
    observables = ("ergodicity_breaking", "ageing_ratio", "kurtosis")
    comparison = {}
    for key in observables:
        left, right = analysed[coarse][key], analysed[fine][key]
        mcse = analysed[fine]["mcse"][key]
        comparison[key] = {
            "coarse": float(left),
            "fine": float(right),
            "difference": float(right - left),
            "relative_difference": float((right - left) / left) if left else float("nan"),
            "mcse": float(mcse),
            "difference_in_mcse_units": float(abs(right - left) / mcse) if mcse else float("nan"),
        }
    worst = max(entry["difference_in_mcse_units"] for entry in comparison.values())
    payload = {
        "n_trajectories": N_TRAJ,
        "n_steps": N_STEP,
        "substeps_compared": [coarse, fine],
        "common_random_numbers": True,
        "observables": comparison,
        "worst_difference_in_mcse_units": worst,
        "converged_at_unit_step": bool(worst < 0.5),
        "note": (
            "a difference well below one Monte Carlo standard error means the "
            "central experiment cannot distinguish the two step sizes, so rerunning "
            "it at the finer one would change nothing it reports"
        ),
    }
    save_json("dd_central_convergence.json", payload)
    return payload


def dd_refinement_study(n_replicates: int = 8) -> dict:
    """Time-step refinement for the diffusing-diffusivity simulator.

    Uses common random numbers across time steps (see
    :func:`_dd_common_random_replicate`) and repeats the whole comparison over
    independent replicates, so each observable is reported as a mean with a
    standard error and the difference between two step sizes can be read against
    it.  The previous version drew an independent seed per step size, which mixed
    discretisation error with Monte Carlo error and produced a non-monotone
    table that could not demonstrate convergence either way.
    """
    n = N_SWEEP_STEP
    count = N_SWEEP_TRAJ
    tau = 200.0
    substeps = tuple(sorted(set(DD_SUBSTEPS) | {16}))
    root = np.random.SeedSequence([SEED, 77])
    replicates: dict[int, list[dict]] = {sub: [] for sub in substeps}
    for child in root.spawn(n_replicates):
        paths = _dd_common_random_replicate(
            n, count, tau, substeps, np.random.default_rng(child)
        )
        for sub in substeps:
            replicates[sub].append(_dd_observables(paths[sub], n))
        del paths
    out = {}
    for sub in substeps:
        rows = replicates[sub]
        out[str(sub)] = {"dt": 1.0 / sub}
        for key in ("eb", "ageing", "kurtosis"):
            values = np.array([row[key] for row in rows])
            out[str(sub)][key] = float(values.mean())
            out[str(sub)][f"{key}_se"] = float(values.std(ddof=1) / math.sqrt(values.size))
    # Convergence statement: the finest two grids must agree within one standard
    # error of their difference, which common random numbers make small.
    finest, previous = substeps[-1], substeps[-2]
    convergence = {}
    for key in ("eb", "ageing", "kurtosis"):
        left = np.array([row[key] for row in replicates[previous]])
        right = np.array([row[key] for row in replicates[finest]])
        difference = left - right  # paired: same random numbers
        se = float(difference.std(ddof=1) / math.sqrt(difference.size))
        convergence[key] = {
            "difference": float(difference.mean()),
            "paired_se": se,
            "within_one_se": bool(abs(difference.mean()) <= max(se, 1e-12)),
        }
    payload = {
        "n_trajectories": count,
        "n_steps": n,
        "tau": tau,
        "n_replicates": n_replicates,
        "substeps": list(substeps),
        "common_random_numbers": True,
        "cells": out,
        "convergence_finest_pair": {"coarse": previous, "fine": finest, **convergence},
    }
    save_json("dd_refinement.json", payload)
    return payload


def count_references() -> tuple[int, int]:
    """Total bib entries and audited/verified count.

    Prefers the Crossref audit in results/reference_audit.json when its record
    count matches the current bibliography; otherwise falls back to counting
    DOI fields and prints a reminder to re-run the online audit.
    """
    bib_text = (PAPER / "references.bib").read_text(encoding="utf-8")
    total = len(re.findall(r"(?m)^@\w+\{", bib_text))
    with_doi = len(re.findall(r"(?mi)^\s*doi\s*=", bib_text))
    audit_path = RESULTS / "reference_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("records") == total:
            return total, int(audit.get("verified", with_doi))
        print("NOTE: reference_audit.json is stale; re-run scripts/verify_references.py")
    return total, with_doi


def write_numbers(deg: dict, ident: dict, sweep: dict, ddref: dict, ddcentral: dict | None = None) -> None:
    p = deg["processes"]; noise0 = ident["noise_summary"]["0.0"]; noise2 = ident["noise_summary"]["0.2"]
    refs_total, refs_verified = count_references()
    # Records with no DOI field at all (as opposed to a DOI that failed the audit).
    refs_no_doi = refs_total - len(
        re.findall(r"(?mi)^\s*doi\s*=", (PAPER / "references.bib").read_text(encoding="utf-8"))
    )
    fx2 = ident["fixed_window"]["summary"]["0.2"]
    bias = ident["bias_decomposition"]
    ddc = ddref["cells"]
    macro = {
        "DegAlphaTarget": f"{ALPHA:.2f}", "DegSeed": str(SEED), "DegNPart": str(N_TRAJ), "DegNStep": str(N_STEP),
        "DegSlopeMean": f"{deg['slope_mean']:.3f}", "DegSlopeSpread": f"{deg['slope_spread']:.3f}",
        "DegCtrwEA": f"{p['CTRW']['ea_slope']:.3f}", "DegFbmEA": f"{p['fBm']['ea_slope']:.3f}", "DegSbmEA": f"{p['SBM']['ea_slope']:.3f}", "DegDdEA": f"{p['DD']['ea_slope']:.3f}",
        "DegCtrwTA": f"{p['CTRW']['ta_slope']:.3f}", "DegFbmTA": f"{p['fBm']['ta_slope']:.3f}", "DegSbmTA": f"{p['SBM']['ta_slope']:.3f}", "DegDdTA": f"{p['DD']['ta_slope']:.3f}",
        "DegCtrwEB": f"{p['CTRW']['ergodicity_breaking']:.3f}", "DegFbmEB": f"{p['fBm']['ergodicity_breaking']:.3f}", "DegSbmEB": f"{p['SBM']['ergodicity_breaking']:.3f}", "DegDdEB": f"{p['DD']['ergodicity_breaking']:.3f}",
        "DegCtrwKurt": f"{p['CTRW']['kurtosis']:.2f}", "DegFbmKurt": f"{p['fBm']['kurtosis']:.2f}", "DegSbmKurt": f"{p['SBM']['kurtosis']:.2f}", "DegDdKurt": f"{p['DD']['kurtosis']:.2f}",
        "DegCtrwAge": f"{p['CTRW']['ageing_ratio']:.3f}", "DegFbmAge": f"{p['fBm']['ageing_ratio']:.3f}", "DegSbmAge": f"{p['SBM']['ageing_ratio']:.3f}", "DegDdAge": f"{p['DD']['ageing_ratio']:.3f}",
        "DegCtrwEbSe": f"{p['CTRW']['mcse']['ergodicity_breaking']:.3f}", "DegFbmEbSe": f"{p['fBm']['mcse']['ergodicity_breaking']:.3f}", "DegSbmEbSe": f"{p['SBM']['mcse']['ergodicity_breaking']:.3f}", "DegDdEbSe": f"{p['DD']['mcse']['ergodicity_breaking']:.3f}",
        "DegCtrwAgeSe": f"{p['CTRW']['mcse']['ageing_ratio']:.3f}", "DegFbmAgeSe": f"{p['fBm']['mcse']['ageing_ratio']:.3f}", "DegSbmAgeSe": f"{p['SBM']['mcse']['ageing_ratio']:.3f}", "DegDdAgeSe": f"{p['DD']['mcse']['ageing_ratio']:.3f}",
        "DegAgeTheory": f"{((1.5 ** ALPHA - 1.0) / (0.5 ** ALPHA)):.3f}",
        "DegCtrwEbTheory": f"{(2.0 * math.gamma(1+ALPHA)**2 / math.gamma(1+2*ALPHA) - 1.0):.3f}",
        "DegSweepNSeed": str(len(SWEEP_SEEDS)), "DegSweepNPart": str(N_SWEEP_TRAJ), "DegSweepNStep": str(N_SWEEP_STEP),
        "DegSweepFbmSdLo": f"{sweep['summary']['0.50']['fBm']['ea_slope']['seed_sd']:.3f}", "DegSweepFbmSdMid": f"{sweep['summary']['0.70']['fBm']['ea_slope']['seed_sd']:.3f}", "DegSweepFbmSdHi": f"{sweep['summary']['0.85']['fBm']['ea_slope']['seed_sd']:.3f}",
        # How far the CTRW's finite-window mean slope sits from fBm's at each
        # sweep exponent: the text says the departure is systematic.
        **{
            f"DegSweepCtrwDev{tag}": f"{sweep['summary'][key]['CTRW']['ea_slope']['mean'] - sweep['summary'][key]['fBm']['ea_slope']['mean']:+.2f}"
            for key, tag in (("0.50", "Lo"), ("0.70", "Mid"), ("0.85", "Hi"))
        },
        "DegEbSpread": f"{max(p[n]['ergodicity_breaking'] for n in p)-min(p[n]['ergodicity_breaking'] for n in p):.3f}",
        "DegEbRatio": f"{max(p[n]['ergodicity_breaking'] for n in p)/max(min(p[n]['ergodicity_breaking'] for n in p),1e-12):.0f}",
        "IdAlphaTrue": f"{ALPHA:.2f}", "IdNRep": str(ident["n_replicates"]), "IdTshort": str(ident["lengths"][0]), "IdTlong": str(ident["lengths"][-1]),
        "IdSdShort": f"{noise0['sd'][0]:.3f}", "IdSdLong": f"{noise0['sd'][-1]:.3f}", "IdSdRatio": f"{noise0['sd'][0]/noise0['sd'][-1]:.1f}",
        "IdNoiseSigma": "0.20", "IdBiasTotal": f"{bias['total_bias_sigma02_Tlong']:+.3f}", "IdSdNoise": f"{noise2['sd'][-1]:.3f}",
        "IdBiasClean": f"{bias['estimator_bias_sigma0_Tlong']:+.3f}",
        "IdBiasNoiseInc": f"{bias['noise_increment_Tlong']:+.3f}",
        "IdFixLagMax": str(ident["fixed_window"]["max_lag"]),
        "IdFixTshort": str(fx2["lengths"][0]), "IdFixTlong": str(fx2["lengths"][-1]),
        "IdFixBiasShort": f"{fx2['mean'][0]-ALPHA:+.3f}", "IdFixBiasLong": f"{fx2['mean'][-1]-ALPHA:+.3f}",
        "IdFixSdShort": f"{fx2['sd'][0]:.3f}", "IdFixSdLong": f"{fx2['sd'][-1]:.3f}",
        "IdSurfT": str(ident["surface"]["trajectory_length"]),
        "IdCorrArtifact": f"{ident['surface']['correlation_uncentered_artifact']:.3f}",
        # Zero to rounding: printed without the sign a -1e-17 would carry.
        "IdCorrCentered": f"{ident['surface']['correlation_centered'] + 0.0:.2f}".replace("-0.00", "0.00"),
        "IdAlphaWidth": f"{ident['surface']['alpha_width_profile']:.2f}",
        "DdRefKurtDtOne": f"{ddc['1']['kurtosis']:.3f}", "DdRefKurtDtEighth": f"{ddc['8']['kurtosis']:.3f}",
        "DdRefKurtSe": f"{ddc['8']['kurtosis_se']:.3f}", "DdRefEbSe": f"{ddc['8']['eb_se']:.4f}",
        "DdRefAgeSe": f"{ddc['8']['ageing_se']:.4f}", "DdRefNRep": str(ddref["n_replicates"]),
        "DdRefFinest": str(ddref["substeps"][-1]),
        "DdRefEbDtOne": f"{ddc['1']['eb']:.3f}", "DdRefEbDtEighth": f"{ddc['8']['eb']:.3f}",
        "DdRefAgeDtOne": f"{ddc['1']['ageing']:.3f}", "DdRefAgeDtEighth": f"{ddc['8']['ageing']:.3f}",
        "IdCtrwAlpha": f"{ident['misspecification']['ctrw_mean']:.3f}", "IdCtrwSd": f"{ident['misspecification']['ctrw_sd']:.3f}", "IdFbmAlpha": f"{ident['misspecification']['fbm_mean']:.3f}", "IdFbmSd": f"{ident['misspecification']['fbm_sd']:.3f}",
        "IdNLogLags": str(ident['estimator']['n_log_lags_at_T4096']), "IdNAllLags": str(ident['estimator']['n_all_integer_lags_at_T4096']), "IdSdAllLags": f"{ident['estimator']['fbm_sd_all_integer_grid']:.3f}",
        "IdCtrwValid": str(ident['misspecification']['ctrw_valid']), "IdCtrwTotal": str(ident['misspecification']['ctrw_total']), "IdCtrwImmobile": str(ident['misspecification']['ctrw_immobile']),
        "RefsTotal": str(refs_total), "RefsVerified": str(refs_verified), "RefsNoDoi": str(refs_no_doi),
        **(
            {
                "DdCentralKurtRel": f"{100 * ddcentral['observables']['kurtosis']['relative_difference']:+.2f}",
                "DdCentralEbRel": f"{100 * ddcentral['observables']['ergodicity_breaking']['relative_difference']:+.2f}",
                "DdCentralAgeRel": f"{100 * ddcentral['observables']['ageing_ratio']['relative_difference']:+.2f}",
                "DdCentralWorstMcse": f"{ddcentral['worst_difference_in_mcse_units']:.2f}",
                "DdCentralFine": str(ddcentral["substeps_compared"][-1]),
            }
            if ddcentral
            else {}
        ),
    }
    lines = ["% GENERATED by src/reproduce.py. Do not edit manually."]
    lines.extend(rf"\newcommand{{\{key}}}{{{value}}}" for key, value in sorted(macro.items()))
    (SECTIONS / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
