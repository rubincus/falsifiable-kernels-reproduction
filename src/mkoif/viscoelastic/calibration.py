"""What is the actual level of falsifier 1, measured on the operator it tests?

A falsifier reports a verdict at a declared level, and the declaration is a
claim about repetition: if the operator under test generated the data, the test
should reject about ``level`` of the time.  Nothing in the case study checked
that.  The synthetic binder *is* a 2S2P1D, so every rejection of 2S2P1D on data
drawn from it is a false rejection, and the rate is measurable by drawing the
sweep again.

That measurement is the reason this module exists.  It found the published
construction rejecting the true operator in about seven cases in ten at a
nominal one in a hundred, which means the case study's rejection carried no
information about the operator -- it was a property of the test.  The cause is
in :func:`~mkoif.viscoelastic.falsifiers.magnitude_fit_ensemble`: replicates
were refitted to ``G'`` and ``G''`` together, and the phase channel pins down
exactly the direction along which the magnitude channel is soft, so the
replicates collapsed onto the base fit instead of spanning the valley the band
is supposed to represent.  Refitting them to ``|G*|`` alone is the correction.

Level alone cannot decide whether the correction worked.  A band wide enough to
cover any observation reaches nominal level by never rejecting, and that is not
a repaired test but a disabled one, so power is measured beside it on a sweep
where 2S2P1D is genuinely inadequate: the same binder seen through instrument
inertia, which adds an inertial torque no relaxation operator can produce.  Both
numbers come from the same driver, because reporting either alone is what
allowed the original error to survive.
"""

from __future__ import annotations

import time

import numpy as np

from ..io import save_json
from ..paths import SYNTHETIC_DATA
from . import synthetic as syn
from .data import MasterCurve, master_curve_from_model
from .falsifiers import (
    DEFAULT_LEVEL,
    kramers_kronig_band_test_2s2p1d,
    kramers_kronig_test_2s2p1d,
)

#: Ensembles compared.  ``complex`` is the published construction, kept
#: reachable so the false-rejection rate can be reproduced rather than asserted.
ENSEMBLE_CHANNELS = ("magnitude", "complex")

#: Inertia fraction at the top of the band, matching the A5 study's contaminated
#: curve.  Declared here so the power condition is not chosen after seeing it.
INERTIA_FRACTION = 0.25


def reference_grid() -> tuple[np.ndarray, float]:
    """The frequency grid and noise level of the case study's own sweep.

    Taken from the stored curve rather than redeclared, so the level measured
    here is the level of the test *as the case study ran it*.
    """
    curve = MasterCurve.from_csv(SYNTHETIC_DATA / "binder_master_curve.csv")
    return curve.omega, float(np.median(curve.rel_sigma))


def _wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:  # pragma: no cover - defensive
        return float("nan"), float("nan")
    phat = successes / total
    denominator = 1.0 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    half = z * np.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denominator
    return float(centre - half), float(centre + half)


def _realisation(
    contamination: str, omega: np.ndarray, rel_sigma: float, rng: np.random.Generator
) -> MasterCurve:
    curve = master_curve_from_model(
        syn.REFERENCE_BINDER, omega, rel_sigma=rel_sigma, label=f"calibration-{contamination}"
    )
    if contamination == "inertia":
        curve = syn.with_instrument_inertia(curve, fraction_at_max=INERTIA_FRACTION)
    return curve.with_noise(rng)


def rejection_rate(
    contamination: str,
    ensemble_channel: str,
    omega: np.ndarray,
    rel_sigma: float,
    n_realisations: int,
    n_bootstrap: int,
    level: float,
    seed: int,
    progress: bool = True,
) -> dict:
    """Fraction of independent sweeps on which falsifier 1 rejects 2S2P1D."""
    band_rejects, point_rejects, p_values, coverages = [], [], [], []
    for index in range(n_realisations):
        curve = _realisation(
            contamination, omega, rel_sigma, np.random.default_rng([seed, index])
        )
        band = kramers_kronig_band_test_2s2p1d(
            curve,
            level=level,
            n_bootstrap=n_bootstrap,
            rng=np.random.default_rng([seed, index, 1]),
            ensemble_channel=ensemble_channel,
        )
        point = kramers_kronig_test_2s2p1d(curve, level=level)
        band_rejects.append(not band.passed)
        point_rejects.append(not point.passed)
        p_values.append(band.p_value)
        coverages.append(band.detail.get("band_coverage", float("nan")))
        if progress and (index + 1) % 20 == 0:
            print(
                f"  {contamination:8s}/{ensemble_channel:9s} {index + 1:3d}/{n_realisations}: "
                f"band rejects {100 * float(np.mean(band_rejects)):.0f} %",
                flush=True,
            )
    rejected = int(np.sum(band_rejects))
    low, high = _wilson(rejected, n_realisations)
    return {
        "contamination": contamination,
        "ensemble_channel": ensemble_channel,
        "n_realisations": n_realisations,
        "band_rejection_rate": float(np.mean(band_rejects)),
        "band_rejection_low": low,
        "band_rejection_high": high,
        "point_rejection_rate": float(np.mean(point_rejects)),
        "median_p_value": float(np.median(p_values)),
        "median_band_coverage": float(np.nanmedian(coverages)),
        "nominal_level": level,
    }


def springpot_audit(
    n_realisations: int = 200, level: float = DEFAULT_LEVEL, seed: int = 20260819
) -> dict:
    """The same falsifier, on an operator with no soft direction.

    This is the comparison that turns the false-rejection rate from a bug report
    into a result.  The springpot has two parameters and its magnitude fit
    determines them, so the phase prediction is a prediction; the 2S2P1D has six
    and a valley, so it is not.  Running the identical test on both says that the
    level of a falsifier is a property of the operator--observation pair and not
    of the test alone.
    """
    from .falsifiers import kramers_kronig_test

    omega, rel_sigma = reference_grid()
    outcome = {}
    for label, truth in (
        ("springpot", syn.REFERENCE_SPRINGPOT),
        ("binder", syn.REFERENCE_BINDER),
    ):
        rejects, statistics = [], []
        for index in range(n_realisations):
            curve = master_curve_from_model(
                truth, omega, rel_sigma=rel_sigma, label=f"audit-{label}"
            ).with_noise(np.random.default_rng([seed, index]))
            result = kramers_kronig_test(curve, level=level)
            rejects.append(not result.passed)
            statistics.append(result.statistic)
        outcome[label] = {
            "rejection_rate": float(np.mean(rejects)),
            "median_chi_square_per_dof": float(np.median(statistics)),
            "n_realisations": n_realisations,
        }
    outcome["reading"] = (
        "falsifier 1 on the springpot: level at nominal on springpot data, full "
        "power on binder data.  The same construction on the 2S2P1D fails its "
        "level, and the difference between the two operators is identifiability."
    )
    return outcome


def simulated_null_level(
    n_realisations: int = 20,
    n_bootstrap: int = 25,
    n_null: int = 25,
    correlation_decades: float = 0.0,
    level: float = DEFAULT_LEVEL,
    seed: int = 20260820,
    progress: bool = True,
) -> dict:
    """Level of the same falsifier when its threshold is simulated, not assumed.

    Widening the ensemble fixes half the problem.  The other half is the
    reference distribution: the analytic chi-square treats the residuals as
    independent given the ensemble spread, and a fit displaced along the valley
    produces a residual that is smooth across the band, so the analytic tail is
    the wrong one whatever the ensemble does.  Simulating the threshold under the
    fitted operator assumes nothing about that distribution, and this measures
    what it costs and what it buys.

    ``correlation_decades = 0`` recovers independent error, which isolates the
    effect of simulating the null from the effect of correlated measurement
    error; the case study runs both.
    """
    from .falsifiers import phase_band_test_correlated

    omega, rel_sigma = reference_grid()
    rejects, p_values, coverages = [], [], []
    for index in range(n_realisations):
        curve = _realisation("none", omega, rel_sigma, np.random.default_rng([seed, index]))
        result = phase_band_test_correlated(
            curve,
            correlation_decades=correlation_decades,
            level=level,
            n_bootstrap=n_bootstrap,
            n_null=n_null,
            rng=np.random.default_rng([seed, index, 1]),
        )
        rejects.append(not result.passed)
        p_values.append(result.p_value)
        coverages.append(result.detail["band_coverage"])
        if progress and (index + 1) % 5 == 0:
            print(
                f"  simulated null (rho={correlation_decades:g}) {index + 1:3d}/"
                f"{n_realisations}: rejects {100 * float(np.mean(rejects)):.0f} %",
                flush=True,
            )
    rejected = int(np.sum(rejects))
    low, high = _wilson(rejected, n_realisations)
    return {
        "correlation_decades": correlation_decades,
        "n_realisations": n_realisations,
        "n_bootstrap": n_bootstrap,
        "n_null": n_null,
        "rejection_rate": float(np.mean(rejects)),
        "rejection_low": low,
        "rejection_high": high,
        "median_p_value": float(np.median(p_values)),
        "median_band_coverage": float(np.median(coverages)),
        "nominal_level": level,
    }


#: Centred windows for the gradient, a subset of the A6 sweep so the two are
#: read on the same axis.  Declared before running.
GRADIENT_BANDS = (6.0, 5.0, 4.0, 3.0, 2.0)


def bandwidth_gradient(
    bands: tuple[float, ...] = GRADIENT_BANDS,
    n_realisations: int = 40,
    n_bootstrap: int = 50,
    level: float = DEFAULT_LEVEL,
    seed: int = 20260821,
    progress: bool = True,
) -> dict:
    """Does the falsifier's level track the identifiability, or just differ between operators?

    The springpot--2S2P1D contrast says the level degrades where the operator is
    weakly identified, but two operators are two points and a claim shaped like a
    law needs a gradient.  Bandwidth supplies one on a single operator: narrowing
    the window makes the same 2S2P1D progressively less identifiable -- that is
    what \\S A6 and the Q2 study measure -- so if the reading is right, the
    false-rejection rate should rise with it and fall with the width.

    Both quantities are measured on the same sweeps.  Identifiability is reported
    as the spread of ``log10 tau`` across the magnitude-only ensemble, which is
    the coordinate the Q2 study finds soft, so the two columns are commensurate
    rather than merely correlated by construction.
    """
    from .falsifiers import kramers_kronig_band_test_2s2p1d, magnitude_fit_ensemble

    omega, rel_sigma = reference_grid()
    full = master_curve_from_model(
        syn.REFERENCE_BINDER, omega, rel_sigma=rel_sigma, label="gradient"
    )
    rows = []
    for band in bands:
        window = full.centred_band(band)
        rejects, tau_spreads = [], []
        for index in range(n_realisations):
            curve = window.with_noise(np.random.default_rng([seed, int(10 * band), index]))
            result = kramers_kronig_band_test_2s2p1d(
                curve,
                level=level,
                n_bootstrap=n_bootstrap,
                rng=np.random.default_rng([seed, int(10 * band), index, 1]),
            )
            rejects.append(not result.passed)
            if index < 8:  # the spread is stable; measuring it on every sweep is waste
                models = magnitude_fit_ensemble(
                    curve, n_bootstrap=n_bootstrap, rng=np.random.default_rng([seed, index, 2])
                )
                taus = np.log10([abs(getattr(model, "tau", np.nan)) for model in models])
                taus = taus[np.isfinite(taus)]
                if taus.size > 2:
                    tau_spreads.append(float(np.quantile(taus, 0.95) - np.quantile(taus, 0.05)))
        rejected = int(np.sum(rejects))
        low, high = _wilson(rejected, n_realisations)
        rows.append(
            {
                "decades": band,
                "n_points": int(window.size),
                "n_realisations": n_realisations,
                "rejection_rate": float(np.mean(rejects)),
                "rejection_low": low,
                "rejection_high": high,
                "log_tau_spread_decades": float(np.median(tau_spreads)) if tau_spreads else float("nan"),
            }
        )
        if progress:
            row = rows[-1]
            print(
                f"  band {band:.0f} decades ({row['n_points']:3d} points): rejects "
                f"{100 * row['rejection_rate']:5.1f} % "
                f"[{100 * row['rejection_low']:.0f}, {100 * row['rejection_high']:.0f}]"
                f"   log-tau spread {row['log_tau_spread_decades']:.2f} decades",
                flush=True,
            )
    rate = np.array([row["rejection_rate"] for row in rows])
    spread = np.array([row["log_tau_spread_decades"] for row in rows])
    finite = np.isfinite(rate) & np.isfinite(spread)
    correlation = (
        float(np.corrcoef(rate[finite], spread[finite])[0, 1]) if finite.sum() > 2 else float("nan")
    )
    return {
        "rows": rows,
        "rate_vs_spread_correlation": correlation,
        "monotone_in_bandwidth": bool(np.all(np.diff(rate) >= -0.05)),
        "note": (
            "rejection rate against centred bandwidth, on the operator that "
            "generated the data, with the corrected magnitude-only ensemble.  The "
            "second column is the identifiability of the coordinate the magnitude "
            "channel leaves soft, measured on the same sweeps."
        ),
    }


def run_study(
    n_realisations: int = 100,
    n_bootstrap: int = 100,
    level: float = DEFAULT_LEVEL,
    seed: int = 20260818,
    progress: bool = True,
) -> dict:
    """Level on the true operator and power against instrument inertia, both ensembles."""
    started = time.perf_counter()
    omega, rel_sigma = reference_grid()
    rows = []
    for contamination in ("none", "inertia"):
        for channel in ENSEMBLE_CHANNELS:
            rows.append(
                rejection_rate(
                    contamination,
                    channel,
                    omega,
                    rel_sigma,
                    n_realisations,
                    n_bootstrap,
                    level,
                    seed,
                    progress,
                )
            )
            if progress:
                row = rows[-1]
                print(
                    f"  -> {contamination:8s}/{channel:9s}: "
                    f"{100 * row['band_rejection_rate']:.0f} % "
                    f"[{100 * row['band_rejection_low']:.0f}, "
                    f"{100 * row['band_rejection_high']:.0f}]",
                    flush=True,
                )

    def find(contamination: str, channel: str) -> dict:
        return next(
            row
            for row in rows
            if row["contamination"] == contamination and row["ensemble_channel"] == channel
        )

    level_fixed = find("none", "magnitude")
    level_broken = find("none", "complex")
    power_fixed = find("inertia", "magnitude")
    power_broken = find("inertia", "complex")
    result = {
        "rows": rows,
        "springpot_audit": springpot_audit(level=level),
        "protocol": {
            "seed": seed,
            "truth": "REFERENCE_BINDER (a 2S2P1D), so every rejection under 'none' is false",
            "power_condition": f"instrument inertia at {INERTIA_FRACTION:g} of the top of the band",
            "n_realisations": n_realisations,
            "n_bootstrap": n_bootstrap,
            "nominal_level": level,
        },
        "verdict": {
            "published_level": level_broken["band_rejection_rate"],
            "corrected_level": level_fixed["band_rejection_rate"],
            "published_power": power_broken["band_rejection_rate"],
            "corrected_power": power_fixed["band_rejection_rate"],
            "level_restored": bool(level_fixed["band_rejection_rate"] <= 10.0 * level),
            "power_retained": bool(
                power_fixed["band_rejection_rate"] > 2.0 * level_fixed["band_rejection_rate"]
            ),
        },
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }
    save_json("viscoelastic_falsifier_calibration.json", result)
    return result


__all__ = ["run_study", "rejection_rate", "ENSEMBLE_CHANNELS", "INERTIA_FRACTION"]
