"""End-to-end analysis of one material: A5, A6 and the falsifiers, in order.

This is the entry point a real DSR master curve goes through.  It does not know
whether the data are synthetic or measured -- it reports the provenance it was
given and runs the same steps either way:

1. **Provenance and passivity.**  Bandwidth, points per decade, and the
   model-free necessary conditions for a passive linear material.  A curve that
   fails these is an instrument problem, not a material one, and the run says so
   before anything is fitted.
2. **A5, admissibility.**  A non-negative (NNLS) spectrum fit and the same fit
   without the constraint.  Negative weight in the unconstrained fit is the
   detectable signature of an inadmissible measurement.
3. **A1/A6, identifiability.**  The springpot fit in pivot coordinates, its
   profile-likelihood interval, and the whole thing repeated on progressively
   trimmed bands -- so the identifiability claim is reported as a function of
   the bandwidth actually available, not of the widest band alone.
4. **Falsification.**  Kramers-Kronig/Booij-Thoone always; creep
   interconversion, time-temperature superposition and the ageing direction
   whenever the corresponding measurement was supplied.  A test that could not
   run is reported as ``not_run``, never as a pass.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .data import CreepCurve, IsothermSet, MasterCurve
from .falsifiers import (
    ageing_direction_test,
    creep_band_test_2s2p1d,
    creep_interconversion_test,
    kramers_kronig_band_test_2s2p1d,
    kramers_kronig_test,
    kramers_kronig_test_2s2p1d,
    tts_shift_consistency,
    van_gurp_palmen_test,
)
from .fitting import fit_springpot, fit_two_s2p1d, profile_alpha
from .spectra import (
    complete_monotonicity_report,
    default_tau_grid,
    fit_spectrum,
    passivity_report,
)

DEFAULT_TRIM_BANDS = (6.0, 5.0, 4.0, 3.0, 2.0, 1.5, 1.0)


def admissibility_block(curve: MasterCurve) -> dict:
    """A5: non-negative spectrum, its unconstrained counterpart, monotonicity."""
    tau = default_tau_grid(curve)
    constrained = fit_spectrum(curve, tau, constrained=True)
    unconstrained = fit_spectrum(curve, tau, constrained=False)
    times = np.geomspace(0.1 / curve.omega[-1], 10.0 / curve.omega[0], 60)
    return {
        "tau_grid_size": int(tau.size),
        "tau_min_s": float(tau.min()),
        "tau_max_s": float(tau.max()),
        "constrained": constrained.summary(),
        "unconstrained": unconstrained.summary(),
        "chi_square_ratio_constrained_to_unconstrained": float(
            constrained.chi_square / max(unconstrained.chi_square, 1e-300)
        ),
        "complete_monotonicity_constrained": complete_monotonicity_report(
            constrained.prony.relaxation, times
        ),
        "complete_monotonicity_unconstrained": complete_monotonicity_report(
            unconstrained.prony.relaxation, times
        ),
        "a5_violation_detected": bool(
            not unconstrained.prony.is_admissible
            or complete_monotonicity_report(unconstrained.prony.relaxation, times)["violated"]
        ),
    }


def bandwidth_profile(
    curve: MasterCurve, bands: tuple[float, ...] = DEFAULT_TRIM_BANDS
) -> dict:
    """Refit the springpot on progressively narrower centred bands.

    Two things are read off: how the reported uncertainty on ``alpha`` grows as
    the band is trimmed (A6 as a design property), and whether the point
    estimate *moves* (a springpot's should not; a locally-power-law material's
    does).
    """
    rows = []
    for band in bands:
        if band > curve.bandwidth_decades + 1e-9:
            continue
        trimmed = curve.centred_band(band)
        fit = fit_springpot(trimmed)
        profile = profile_alpha(trimmed)
        rows.append(
            {
                "bandwidth_decades": float(band),
                "n_points": trimmed.size,
                "alpha": float(fit.alpha),
                "sd_alpha": float(fit.sd_alpha),
                "profile_half_width": float(profile["half_width"]),
                "magnitude_ref_pa": float(math.exp(fit.log_magnitude_ref)),
                "omega_ref_rad_s": float(fit.omega_ref),
                "reduced_chi_square": float(fit.reduced_chi_square),
                "correlation_pivot": float(fit.correlation_pivot),
                "correlation_conventional": float(fit.correlation_conventional),
            }
        )
    alphas = np.array([row["alpha"] for row in rows])
    sds = np.array([row["sd_alpha"] for row in rows])
    widths = np.array([row["bandwidth_decades"] for row in rows])
    exponent = float(np.polyfit(np.log(widths), np.log(np.maximum(sds, 1e-300)), 1)[0]) if len(rows) > 2 else float("nan")
    return {
        "rows": rows,
        "alpha_spread_across_bands": float(alphas.max() - alphas.min()),
        "alpha_spread_in_sd_units": float((alphas.max() - alphas.min()) / np.mean(sds))
        if np.mean(sds) > 0
        else float("nan"),
        "sd_bandwidth_exponent": exponent,
    }


def analyse_material(
    curve: MasterCurve,
    creep: CreepCurve | None = None,
    isotherms: IsothermSet | None = None,
    aged: MasterCurve | None = None,
    bands: tuple[float, ...] = DEFAULT_TRIM_BANDS,
    label: str | None = None,
    compare_2s2p1d: bool = True,
    seed: int = 20260813,
    n_bootstrap: int = 200,
) -> dict:
    """Run the whole protocol on one material and return the JSON-ready record.

    With ``compare_2s2p1d`` the two fractional operators of the case study are
    carried side by side through the same falsifiers: the single springpot and
    the pavement-standard 2S2P1D, whose parabolic elements are springpots too.
    Reporting both is what keeps "this material is fractional" separate from
    "this material is one springpot".
    """
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    fit = fit_springpot(curve)
    profile = profile_alpha(curve)
    operators = {"springpot": fit.summary()}
    if compare_2s2p1d:
        operators["2s2p1d"] = fit_two_s2p1d(curve, rng=rng).summary()

    falsifiers: dict[str, dict] = {}
    kk = kramers_kronig_test(curve)
    falsifiers[kk.name] = kk.summary()
    if compare_2s2p1d:
        kk2 = kramers_kronig_test_2s2p1d(curve, rng=rng)
        falsifiers[kk2.name] = kk2.summary()
        # The point prediction above comes from an optimum the case study shows
        # to be badly determined by the magnitude channel, so it is scored again
        # with that uncertainty propagated.  Only the second version can settle
        # the operator's status; the first is kept because the difference
        # between them is itself the result.
        if n_bootstrap:
            band = kramers_kronig_band_test_2s2p1d(curve, n_bootstrap=n_bootstrap, rng=rng)
            falsifiers[band.name] = band.summary()
    if creep is not None:
        for operator in ("springpot", "2s2p1d") if compare_2s2p1d else ("springpot",):
            result = creep_interconversion_test(curve, creep, operator=operator, rng=rng)
            falsifiers[result.name] = {**result.summary(), "creep_source": creep.summary()}
        if compare_2s2p1d and n_bootstrap:
            band = creep_band_test_2s2p1d(
                curve, creep, n_bootstrap=max(n_bootstrap // 2, 20), rng=rng
            )
            falsifiers[band.name] = band.summary()
    else:
        falsifiers["creep_interconversion_springpot"] = {
            "passed": None,
            "status": "not_run",
            "reason": "no creep curve supplied",
        }
    if isotherms is not None:
        result = van_gurp_palmen_test(isotherms)
        falsifiers[result.name] = {
            **result.summary(),
            "shift_consistency": tts_shift_consistency(isotherms),
        }
    else:
        falsifiers["time_temperature_superposition_vgp"] = {
            "passed": None,
            "status": "not_run",
            "reason": "no isotherm set supplied",
        }
    if aged is not None:
        result = ageing_direction_test(curve, aged)
        falsifiers[result.name] = result.summary()
    else:
        falsifiers["ageing_direction"] = {"passed": None, "status": "not_run", "reason": "no aged curve supplied"}

    executed = [name for name, block in falsifiers.items() if block.get("passed") is not None]
    survived = [name for name in executed if falsifiers[name]["passed"]]
    return {
        "label": label or curve.label,
        "data": curve.summary(),
        "passivity": passivity_report(curve),
        "admissibility_a5": admissibility_block(curve),
        "operators": operators,
        "springpot_fit": fit.summary(),
        "profile_alpha": {
            "half_width": profile["half_width"],
            "alpha_hat": profile["alpha_hat"],
            "delta_chi_square": profile["delta_chi_square"],
            "sd_alpha_curvature": profile["sd_alpha_curvature"],
        },
        "bandwidth_profile_a6": bandwidth_profile(curve, bands),
        "falsifiers": falsifiers,
        "verdict": {
            "n_falsifiers_run": len(executed),
            "n_survived": len(survived),
            "rejected_by": [name for name in executed if not falsifiers[name]["passed"]],
            "not_run": [name for name, block in falsifiers.items() if block.get("passed") is None],
        },
        "wall_clock_seconds": round(time.perf_counter() - started, 2),
    }


__all__ = ["analyse_material", "admissibility_block", "bandwidth_profile", "DEFAULT_TRIM_BANDS"]
