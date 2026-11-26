"""Can a measured band tell the field's fractional operators apart?

The response-function counterpart of the trajectory domain's MKOIF-Select study.
There the question was which mechanism generated a trajectory; here it is which
operator generated a master curve, over a catalogue the pavement literature
actually competes: springpot, Havriliak-Negami, Huet-Sayegh and 2S2P1D.

Every pair is run in both directions, so the output is a matrix of bandwidths:
the entry ``(truth, candidate)`` is the smallest band at which the candidate is
rejected in 90 % of replicates when the truth generated the data.  The diagonal
is the calibration check and must sit near ``1 - level``.

The band is anchored at its high-frequency end and extended downwards, which is
not cosmetic.  For the springpot-versus-discrete-spectrum question of
:mod:`mkoif.viscoelastic.degeneracy` the answer is scale invariant and only the
width matters.  Here it is not: Huet-Sayegh and 2S2P1D differ only in whether
the material flows, and that difference lives at the low-frequency end alone.
Reporting a width without saying how far down it reaches would hide the only
thing that matters for that pair -- and reaching further down is precisely what
costs a laboratory time and temperature.
"""

from __future__ import annotations

import time

import numpy as np

from .data import MasterCurve, master_curve_from_model
from .models import LinearViscoelasticModel
from .operators import CATALOGUE, OperatorSpec, fit_operator

POINTS_PER_DECADE = 10
REL_SIGMA = 0.02
LEVEL = 0.01
DEFAULT_BANDS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)


def anchored_band(omega_top: float, decades: float, points_per_decade: int = POINTS_PER_DECADE):
    """Frequencies from ``omega_top`` downwards, spanning ``decades``."""
    count = max(int(round(decades * points_per_decade)) + 1, 3)
    return np.geomspace(omega_top * 10.0**-decades, omega_top, count)


def run_cell(
    truth: LinearViscoelasticModel,
    candidate: OperatorSpec,
    omega_top: float,
    decades: float,
    rng: np.random.Generator,
    n_replicates: int,
    level: float = LEVEL,
    rel_sigma: float = REL_SIGMA,
    points_per_decade: int = POINTS_PER_DECADE,
) -> dict:
    """Rejection rate of one candidate operator against one truth, at one band."""
    omega = anchored_band(omega_top, decades, points_per_decade)
    exact = master_curve_from_model(truth, omega, rel_sigma=rel_sigma)

    # The null is the candidate's best in-band approximation of the truth.
    null_fit = fit_operator(exact, candidate, n_starts=6, rng=rng)
    null_curve = master_curve_from_model(null_fit.model, omega, rel_sigma=rel_sigma)

    def refit(curve: MasterCurve) -> float:
        return fit_operator(curve, candidate, theta0=null_fit.theta).chi_square

    calibration = np.array([refit(null_curve.with_noise(rng)) for _ in range(n_replicates)])
    threshold = float(np.quantile(calibration, 1.0 - level))
    statistics = np.array([refit(exact.with_noise(rng)) for _ in range(n_replicates)])
    return {
        "candidate": candidate.name,
        "bandwidth_decades": float(decades),
        "omega_top_rad_s": float(omega_top),
        "n_points": int(exact.size),
        "rejection_fraction": float(np.mean(statistics > threshold)),
        "threshold": round(threshold, 4),
        "noiseless_reduced_chi_square": round(null_fit.reduced_chi_square, 6),
        "n_parameters": candidate.n_parameters,
    }


def run_study(
    seed: int = 20260813,
    bands: tuple[float, ...] = DEFAULT_BANDS,
    n_replicates: int = 200,
    level: float = LEVEL,
    rel_sigma: float = REL_SIGMA,
    target: float = 0.9,
    progress: bool = True,
) -> dict:
    """The full truth-by-candidate matrix."""
    from .models import HavriliakNegami, HuetSayegh
    from .synthetic import REFERENCE_BINDER, REFERENCE_SPRINGPOT

    binder = REFERENCE_BINDER
    # All four truths share a characteristic time, so the anchored band means the
    # same thing for each of them.
    truths: dict[str, LinearViscoelasticModel] = {
        "springpot": REFERENCE_SPRINGPOT,
        "havriliak_negami": HavriliakNegami(
            g_glassy=binder.g_glassy, alpha=0.60, beta=0.45, tau=binder.tau
        ),
        "huet_sayegh": HuetSayegh(
            g_glassy=binder.g_glassy,
            k=binder.k,
            h=binder.h,
            delta=binder.delta,
            tau=binder.tau,
        ),
        "2s2p1d": binder,
    }
    # Anchor at the glassy end of the accessible range, three decades above 1/tau.
    omega_top = 1e3 / binder.tau

    started = time.perf_counter()
    root = np.random.SeedSequence(seed + 9)
    children = root.spawn(len(truths) * len(CATALOGUE) * len(bands))
    index = 0
    cells: list[dict] = []
    for truth_name, truth in truths.items():
        for candidate in CATALOGUE:
            for decades in bands:
                rng = np.random.default_rng(children[index])
                index += 1
                cell = run_cell(
                    truth,
                    candidate,
                    omega_top,
                    decades,
                    rng,
                    n_replicates=n_replicates,
                    level=level,
                    rel_sigma=rel_sigma,
                )
                cell["truth"] = truth_name
                cells.append(cell)
            if progress:
                fractions = [
                    cell["rejection_fraction"]
                    for cell in cells
                    if cell["truth"] == truth_name and cell["candidate"] == candidate.name
                ]
                print(
                    f"  truth {truth_name:18s} vs {candidate.name:18s}: "
                    + " ".join(f"{value:4.2f}" for value in fractions),
                    flush=True,
                )

    matrix: dict[str, dict[str, object]] = {}
    for truth_name in truths:
        matrix[truth_name] = {}
        for candidate in CATALOGUE:
            fractions = [
                cell["rejection_fraction"]
                for cell in cells
                if cell["truth"] == truth_name and cell["candidate"] == candidate.name
            ]
            resolved = next(
                (band for band, value in zip(bands, fractions) if value >= target), None
            )
            matrix[truth_name][candidate.name] = {
                "rejection_fraction_by_band": fractions,
                "min_band_reject": resolved,
                "retained_at_widest": 1.0 - fractions[-1],
            }

    diagonal = [
        1.0 - matrix[name][name]["rejection_fraction_by_band"][-1] for name in truths if name in {
            spec.name for spec in CATALOGUE
        }
    ]
    return {
        "protocol": {
            "seed": seed,
            "catalogue": [spec.name for spec in CATALOGUE],
            "n_parameters": {spec.name: spec.n_parameters for spec in CATALOGUE},
            "bands_decades": list(bands),
            "band_anchor": "high-frequency end fixed; the band extends downwards",
            "omega_top_rad_s": float(omega_top),
            "points_per_decade": POINTS_PER_DECADE,
            "rel_sigma": rel_sigma,
            "level": level,
            "power_target": target,
            "n_replicates": n_replicates,
            "calibration": "parametric bootstrap under the candidate's best in-band fit",
        },
        "cells": cells,
        "matrix": matrix,
        "diagonal_retention": diagonal,
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }


__all__ = ["run_study", "run_cell", "anchored_band", "DEFAULT_BANDS"]
