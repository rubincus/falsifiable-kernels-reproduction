"""What breaks if the measurement error is correlated along the frequency axis?

Every calibration in this package assumes independent errors between
frequencies.  A real sweep does not: thermal drift, gap setting and the shift
factors used to assemble a master curve all impose errors that vary smoothly
with frequency, and a geometry error moves the storage and loss channels
together.  This is the easiest technical objection to the whole approach, so it
is measured rather than argued about.

The experiment is deliberately unfair to the protocol.  Thresholds are
calibrated the way the pipeline calibrates them -- assuming independence -- and
are then applied to data whose errors are correlated, with the *same total
variance*.  Any change in the false-rejection rate is attributable to the error
structure alone, and it is the rate a practitioner would actually incur by
trusting the stated level.
"""

from __future__ import annotations

import time

import numpy as np

from .data import log_spaced_omega, master_curve_from_model
from .fitting import chi_square, fit_springpot
from .spectra import fit_k_modes

POINTS_PER_DECADE = 10
REL_SIGMA = 0.02
LEVEL = 0.01
DEFAULT_CORRELATIONS = (0.0, 0.25, 0.5, 1.0, 2.0)


def run_study(
    seed: int = 20260813,
    bands: tuple[float, ...] = (2.0, 4.0, 6.0),
    correlation_decades: tuple[float, ...] = DEFAULT_CORRELATIONS,
    n_replicates: int = 400,
    level: float = LEVEL,
    rel_sigma: float = REL_SIGMA,
    k_modes: int = 4,
    progress: bool = True,
) -> dict:
    """False-rejection rate under correlated error, at a threshold calibrated for none.

    Two nulls are exercised, because they are the two the case study relies on:
    the springpot fitted to springpot data, and the k-mode discrete spectrum
    fitted to its own best in-band approximation.  In both the model is *true*,
    so every rejection counted here is a false one and the nominal rate is
    ``level``.
    """
    from .synthetic import REFERENCE_SPRINGPOT

    started = time.perf_counter()
    root = np.random.SeedSequence(seed + 11)
    children = root.spawn(len(bands) * len(correlation_decades))
    index = 0
    rows: list[dict] = []
    for band in bands:
        omega = log_spaced_omega(band, POINTS_PER_DECADE, 10.0)
        exact = master_curve_from_model(REFERENCE_SPRINGPOT, omega, rel_sigma=rel_sigma)
        calibration_rng = np.random.default_rng(seed + 12)
        # Thresholds calibrated the way the pipeline does: independent errors.
        springpot_calibration = np.array(
            [
                chi_square(noisy := exact.with_noise(calibration_rng), fit_springpot(noisy).model)
                for _ in range(n_replicates)
            ]
        )
        springpot_threshold = float(np.quantile(springpot_calibration, 1.0 - level))
        null_k = fit_k_modes(
            exact, k_modes, free_tau=True, rng=np.random.default_rng(seed + 13), n_starts=3
        ).prony
        null_curve = master_curve_from_model(null_k, omega, rel_sigma=rel_sigma)
        k_calibration = np.array(
            [
                fit_k_modes(
                    null_curve.with_noise(calibration_rng),
                    k_modes,
                    free_tau=True,
                    rng=calibration_rng,
                    n_starts=1,
                ).chi_square
                for _ in range(n_replicates)
            ]
        )
        k_threshold = float(np.quantile(k_calibration, 1.0 - level))

        for correlation in correlation_decades:
            rng = np.random.default_rng(children[index])
            index += 1

            def draw(curve):
                return (
                    curve.with_noise(rng)
                    if correlation == 0.0
                    else curve.with_correlated_noise(rng, correlation)
                )

            springpot_statistics = np.array(
                [chi_square(noisy := draw(exact), fit_springpot(noisy).model) for _ in range(n_replicates)]
            )
            k_statistics = np.array(
                [
                    fit_k_modes(draw(null_curve), k_modes, free_tau=True, rng=rng, n_starts=1).chi_square
                    for _ in range(n_replicates)
                ]
            )
            row = {
                "bandwidth_decades": float(band),
                "correlation_decades": float(correlation),
                "springpot_false_rejection": float(np.mean(springpot_statistics > springpot_threshold)),
                "k_mode_false_rejection": float(np.mean(k_statistics > k_threshold)),
                "nominal_level": level,
                "springpot_median_chi_square": float(np.median(springpot_statistics)),
                "springpot_threshold": round(springpot_threshold, 3),
                "k_modes": k_modes,
            }
            rows.append(row)
            if progress:
                print(
                    f"  B={band:4.1f} dec, correlation {correlation:4.2f} dec: "
                    f"springpot false rejection {row['springpot_false_rejection']:5.3f}, "
                    f"{k_modes}-mode {row['k_mode_false_rejection']:5.3f} "
                    f"(nominal {level:.2f})",
                    flush=True,
                )

    worst = max(
        max(row["springpot_false_rejection"], row["k_mode_false_rejection"]) for row in rows
    )
    independent = [row for row in rows if row["correlation_decades"] == 0.0]
    return {
        "protocol": {
            "seed": seed,
            "bands_decades": list(bands),
            "correlation_decades": list(correlation_decades),
            "n_replicates": n_replicates,
            "level": level,
            "rel_sigma": rel_sigma,
            "points_per_decade": POINTS_PER_DECADE,
            "k_modes": k_modes,
            "noise_model": (
                "Ornstein-Uhlenbeck in log10 omega with half the variance shared between "
                "the storage and loss channels; total variance identical to the independent case"
            ),
            "thresholds": "calibrated assuming independent errors, as the pipeline does",
        },
        "rows": rows,
        "worst_false_rejection": worst,
        "false_rejection_at_independence": max(
            max(row["springpot_false_rejection"], row["k_mode_false_rejection"])
            for row in independent
        ),
        "inflation_factor": worst / level if level > 0 else float("nan"),
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }


__all__ = ["run_study", "DEFAULT_CORRELATIONS"]
