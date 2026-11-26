"""Q2 -- how well is the exponent identified, as a function of bandwidth?

A6 asks for the width of the exponent's interval as a property of the
experimental design, not of the estimator's optimism.  Here the design variable
is the measured bandwidth ``B`` in decades, and the answer is reported three
ways that must agree: the spread of the estimate across independent replicates,
the uncertainty each single fit reports for itself, and the profile-likelihood
half-width of one representative replicate.

Two further things are measured because the manuscript claims them:

* the correlation between the exponent and the amplitude is a *parametrisation*
  artefact.  Both parametrisations are reported from the same fits -- the
  conventional ``(alpha, log V)`` where ``V`` lives at 1 rad/s, and the pivot
  ``(alpha, log|G*|(omega_ref))`` at the centre of the band -- together with the
  frequency at which the correlation vanishes exactly;
* a locally-power-law material (2S2P1D) yields an *apparent* exponent that
  drifts as the analysis window slides, while a true springpot does not.  That
  drift is the discriminating signature of the confounder, and it costs nothing
  to compute from data already in hand.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .data import log_spaced_omega, master_curve_from_model
from .fitting import fit_springpot, profile_alpha
from .models import LinearViscoelasticModel, Springpot

DEFAULT_BANDS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
DEFAULT_ALPHAS = (0.3, 0.6, 0.8)
OMEGA_REF = 10.0
POINTS_PER_DECADE = 10
REL_SIGMA = 0.02


def replicate_fits(
    truth: LinearViscoelasticModel,
    bandwidth: float,
    rng: np.random.Generator,
    n_replicates: int,
    points_per_decade: int = POINTS_PER_DECADE,
    rel_sigma: float = REL_SIGMA,
    omega_ref: float = OMEGA_REF,
) -> dict:
    """Fit ``n_replicates`` independent noisy realisations over one bandwidth."""
    omega = log_spaced_omega(bandwidth, points_per_decade, omega_ref)
    exact = master_curve_from_model(truth, omega, rel_sigma=rel_sigma)
    alphas = np.empty(n_replicates)
    reported_sd = np.empty(n_replicates)
    log_amplitude_pivot = np.empty(n_replicates)
    log_amplitude_conventional = np.empty(n_replicates)
    correlation_pivot = np.empty(n_replicates)
    correlation_conventional = np.empty(n_replicates)
    decorrelating = np.empty(n_replicates)
    for index in range(n_replicates):
        fit = fit_springpot(exact.with_noise(rng))
        alphas[index] = fit.alpha
        reported_sd[index] = fit.sd_alpha
        log_amplitude_pivot[index] = fit.log_magnitude_ref
        log_amplitude_conventional[index] = fit.log_quasi_modulus
        correlation_pivot[index] = fit.correlation_pivot
        correlation_conventional[index] = fit.correlation_conventional
        decorrelating[index] = fit.decorrelating_omega_ref
    profile = profile_alpha(exact.with_noise(np.random.default_rng(rng.integers(1 << 32))))
    return {
        "n_points": int(omega.size),
        "omega_min_rad_s": float(omega[0]),
        "omega_max_rad_s": float(omega[-1]),
        "alpha_mean": float(np.mean(alphas)),
        "alpha_sd": float(np.std(alphas, ddof=1)),
        "reported_sd_mean": float(np.mean(reported_sd)),
        "sd_ratio_reported_to_empirical": float(
            np.mean(reported_sd) / max(np.std(alphas, ddof=1), 1e-300)
        ),
        "empirical_correlation_pivot": float(
            np.corrcoef(alphas, log_amplitude_pivot)[0, 1]
        ),
        "empirical_correlation_conventional": float(
            np.corrcoef(alphas, log_amplitude_conventional)[0, 1]
        ),
        "predicted_correlation_pivot": float(np.mean(correlation_pivot)),
        "predicted_correlation_conventional": float(np.mean(correlation_conventional)),
        "decorrelating_omega_ref_rad_s": float(np.median(decorrelating)),
        "profile_half_width": float(profile["half_width"]),
        "profile_alpha_hat": float(profile["alpha_hat"]),
    }


def sliding_window_exponent(
    truth: LinearViscoelasticModel,
    window_decades: float = 2.0,
    total_decades: float = 6.0,
    n_windows: int = 9,
    omega_centre: float = OMEGA_REF,
    points_per_decade: int = POINTS_PER_DECADE,
    rel_sigma: float = REL_SIGMA,
    rng: np.random.Generator | None = None,
) -> dict:
    """Apparent exponent as the analysis window slides across the spectrum.

    Flat within noise for a springpot; monotone for a 2S2P1D binder.  The drift
    is a discriminating signature that needs no model fit beyond the springpot
    itself, and it survives when the two models are indistinguishable inside any
    single window.
    """
    centres = np.geomspace(
        omega_centre * 10.0 ** (-(total_decades - window_decades) / 2.0),
        omega_centre * 10.0 ** ((total_decades - window_decades) / 2.0),
        n_windows,
    )
    alphas, sds, magnitudes = [], [], []
    for centre in centres:
        omega = log_spaced_omega(window_decades, points_per_decade, float(centre))
        curve = master_curve_from_model(truth, omega, rel_sigma=rel_sigma)
        if rng is not None:
            curve = curve.with_noise(rng)
        fit = fit_springpot(curve)
        alphas.append(float(fit.alpha))
        sds.append(float(fit.sd_alpha))
        magnitudes.append(float(math.exp(fit.log_magnitude_ref)))
    alphas_array = np.array(alphas)
    drift = float(alphas_array[-1] - alphas_array[0])
    typical_sd = float(np.mean(sds))
    return {
        "window_decades": float(window_decades),
        "omega_centres_rad_s": [float(value) for value in centres],
        "alpha_by_window": alphas,
        "sd_alpha_by_window": sds,
        "magnitude_ref_by_window_pa": magnitudes,
        "alpha_spread": float(alphas_array.max() - alphas_array.min()),
        "alpha_drift_high_minus_low": drift,
        "drift_in_sd_units": drift / typical_sd if typical_sd > 0 else float("nan"),
    }


def operator_identifiability_study(
    seed: int = 20260813,
    decades: float = 6.0,
    rel_sigma: float = REL_SIGMA,
    n_replicates: int = 100,
) -> dict:
    """Is the pavement-standard operator identifiable from the magnitude alone?

    Practitioners routinely fit 2S2P1D to a ``|E*|`` or ``|G*|`` master curve
    without using the phase angle.  This asks what that costs.  The same noisy
    binder curve is fitted twice -- magnitude only, and the full complex modulus
    -- and each fit is characterised two ways that must agree: the eigenstructure
    of ``J^T J``, which names the parameter combination that trades against
    itself, and the profile of every parameter with the other five refitted,
    which shows how far each one can move before the fit degrades.
    """
    from .data import master_curve_from_model
    from .fitting import fit_two_s2p1d, profile_two_s2p1d, two_s2p1d_conditioning
    from .synthetic import REFERENCE_BINDER

    started = time.perf_counter()
    truth = REFERENCE_BINDER
    omega = log_spaced_omega(decades, POINTS_PER_DECADE, OMEGA_REF)
    exact = master_curve_from_model(truth, omega, rel_sigma=rel_sigma)
    channels = {}
    for magnitude_only in (True, False):
        key = "magnitude_only" if magnitude_only else "complex_modulus"
        # Conditioning at the true parameters on the noise-free curve: a
        # property of the design, not of one noise draw.
        conditioning = two_s2p1d_conditioning(exact, magnitude_only=magnitude_only, at_model=truth)
        # Profiles on one representative noisy replicate, which is what a
        # practitioner would actually have.
        replicate = exact.with_noise(np.random.default_rng(seed + 5))
        profiles = profile_two_s2p1d(
            replicate, magnitude_only=magnitude_only, rng=np.random.default_rng(seed + 6)
        )
        open_parameters = [
            name for name, block in profiles["profiles"].items() if not block["closes_within_scan"]
        ]
        # Spread of the recovered parameters over independent replicates: the
        # sampling statement A6 actually asks for.
        recovered: dict[str, list[float]] = {name: [] for name in _RECOVERED_NAMES}
        rng = np.random.default_rng(seed + 7)
        for _ in range(n_replicates):
            fit = fit_two_s2p1d(exact.with_noise(rng), magnitude_only=magnitude_only, rng=rng)
            recovered["k"].append(float(fit.model.k))
            recovered["h"].append(float(fit.model.h))
            recovered["log10_tau"].append(float(math.log10(fit.model.tau)))
            recovered["log10_g_glassy"].append(float(math.log10(fit.model.g_glassy)))
            recovered["log10_delta"].append(float(math.log10(fit.model.delta)))
            recovered["log10_beta"].append(float(math.log10(fit.model.beta)))
        spread = {
            name: {
                "median": float(np.median(values)),
                "sd": float(np.std(values, ddof=1)),
                "p05": float(np.quantile(values, 0.05)),
                "p95": float(np.quantile(values, 0.95)),
            }
            for name, values in recovered.items()
        }
        channels[key] = {
            **conditioning,
            "profiles": profiles["profiles"],
            "chi_square_min": profiles["chi_square_min"],
            "n_parameters_not_closed": len(open_parameters),
            "parameters_not_closed": open_parameters,
            "recovered_spread": spread,
        }
    truth_values = {
        "k": truth.k,
        "h": truth.h,
        "log10_tau": math.log10(truth.tau),
        "log10_g_glassy": math.log10(truth.g_glassy),
        "log10_delta": math.log10(truth.delta),
        "log10_beta": math.log10(truth.beta),
    }
    return {
        "protocol": {
            "seed": seed,
            "truth": "2s2p1d_binder",
            "decades": float(decades),
            "rel_sigma": float(rel_sigma),
            "points_per_decade": POINTS_PER_DECADE,
            "n_replicates": n_replicates,
            "delta_chi_square": 1.0,
            "conditioning_evaluated_at": "true parameters, noise-free curve",
            "coordinates": "natural logs for the positive parameters; h = k + (1-k) s",
        },
        "truth_parameters": {
            "g_glassy_pa": truth.g_glassy,
            "k": truth.k,
            "h": truth.h,
            "delta": truth.delta,
            "tau_s": truth.tau,
            "beta": truth.beta,
            **{f"reference_{name}": value for name, value in truth_values.items()},
        },
        "channels": channels,
        "condition_number_ratio": (
            channels["magnitude_only"]["condition_number"]
            / channels["complex_modulus"]["condition_number"]
        ),
        "sd_ratio_log10_tau": (
            channels["magnitude_only"]["recovered_spread"]["log10_tau"]["sd"]
            / max(channels["complex_modulus"]["recovered_spread"]["log10_tau"]["sd"], 1e-300)
        ),
        "wall_clock_seconds": round(time.perf_counter() - started, 2),
    }


_RECOVERED_NAMES = ("k", "h", "log10_tau", "log10_g_glassy", "log10_delta", "log10_beta")


def run_study(
    seed: int = 20260813,
    bands: tuple[float, ...] = DEFAULT_BANDS,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    n_replicates: int = 400,
    trajectory_reference: dict | None = None,
    progress: bool = True,
) -> dict:
    """The full Q2 grid over exponents and bandwidths."""
    from .synthetic import REFERENCE_BINDER, REFERENCE_SPRINGPOT

    started = time.perf_counter()
    root = np.random.SeedSequence(seed + 1)
    children = root.spawn(len(alphas) * len(bands) + 4)
    index = 0
    by_alpha: dict[str, dict] = {}
    for alpha in alphas:
        truth = Springpot(
            V=REFERENCE_SPRINGPOT.magnitude_at(OMEGA_REF) / OMEGA_REF**alpha, alpha=alpha
        )
        cells = []
        for band in bands:
            rng = np.random.default_rng(children[index])
            index += 1
            cell = replicate_fits(truth, band, rng, n_replicates)
            cell["bandwidth_decades"] = float(band)
            cell["alpha_true"] = float(alpha)
            cell["alpha_bias"] = cell["alpha_mean"] - float(alpha)
            cells.append(cell)
            if progress:
                print(
                    f"  alpha={alpha:.2f} B={band:4.1f}: sd(alpha)={cell['alpha_sd']:.5f} "
                    f"bias={cell['alpha_bias']:+.5f} corr(pivot)={cell['empirical_correlation_pivot']:+.3f} "
                    f"corr(V)={cell['empirical_correlation_conventional']:+.3f}",
                    flush=True,
                )
        sd_values = np.array([cell["alpha_sd"] for cell in cells])
        log_fit = np.polyfit(np.log(np.array(bands)), np.log(sd_values), 1)
        by_alpha[f"{alpha:.2f}"] = {
            "cells": cells,
            "sd_by_band": sd_values.tolist(),
            "sd_bandwidth_exponent": float(log_fit[0]),
            "sd_ratio_narrow_to_wide": float(sd_values[0] / sd_values[-1]),
        }

    windows = {
        "springpot": sliding_window_exponent(
            REFERENCE_SPRINGPOT, rng=np.random.default_rng(children[index])
        ),
        "2s2p1d_binder": sliding_window_exponent(
            REFERENCE_BINDER, rng=np.random.default_rng(children[index + 1])
        ),
    }

    result = {
        "protocol": {
            "seed": seed,
            "bands_decades": list(bands),
            "alphas": list(alphas),
            "n_replicates": n_replicates,
            "omega_ref_rad_s": OMEGA_REF,
            "points_per_decade": POINTS_PER_DECADE,
            "rel_sigma": REL_SIGMA,
            "estimator": "weighted non-linear least squares on (G', G'') in pivot coordinates",
        },
        "by_alpha": by_alpha,
        "sliding_window": windows,
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }
    if trajectory_reference:
        result["trajectory_comparison"] = trajectory_reference
    return result


def trajectory_comparison(identifiability_json: dict, alpha_key: str = "0.60") -> dict:
    """Compare the spectroscopic sd(alpha) with the single-trajectory TAMSD sd.

    ``identifiability_json`` is the trajectory-domain result file; the quoted
    number is the noise-free, longest-trajectory cell, which is the most
    favourable case for the trajectory estimator.
    """
    summary = identifiability_json["noise_summary"]["0.0"]
    lengths = identifiability_json["lengths"]
    return {
        "trajectory_length": int(lengths[-1]),
        "trajectory_sd_alpha": float(summary["sd"][-1]),
        "trajectory_alpha_true": float(identifiability_json.get("alpha_true", 0.70)),
        "spectroscopy_alpha_key": alpha_key,
        "source": "results/identifiability.json",
    }


__all__ = [
    "run_study",
    "replicate_fits",
    "operator_identifiability_study",
    "sliding_window_exponent",
    "trajectory_comparison",
    "DEFAULT_BANDS",
    "DEFAULT_ALPHAS",
    "OMEGA_REF",
    "POINTS_PER_DECADE",
    "REL_SIGMA",
]
