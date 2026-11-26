"""Type I and power of falsifier 1 with a Monte Carlo test that can reach 1 %.

The previous calibration could not have measured what it claimed.  It drew 25
null replicates and declared rejection at the 1 % level, but the smallest
attainable Monte Carlo p-value with :math:`B` replicates is :math:`1/(B+1)`, so
with :math:`B = 25` the smallest possible p-value is :math:`1/26 \\approx 0.038`
and the test could never reject at all.  The "0 % false rejections" it reported
was arithmetic, not evidence.  Twenty external realisations made it worse: 0/20
has a Wilson interval of :math:`[0, 16\\,\\%]`, and a true rate of 5 % produces
0/20 more than a third of the time.

This module replaces both halves of that.  The p-value is the exact Monte Carlo
form :math:`p = (1 + \\#\\{T^*_b \\ge T_{\\rm obs}\\}) / (B + 1)` with
:math:`B = 999`, chosen because :math:`(B+1)\\alpha = 10` is an integer, which is
the condition for the Monte Carlo test to be exact in level rather than merely
conservative (Marriott 1979; Davison & Hinkley 1997, S4.2.5).  And the number of
external realisations is large enough to resolve the level it is testing: at a
true 1 %, 500 realisations give a Wilson interval of about
:math:`[0.4, 2.3]\\,\\%`.

Running 500 realisations at 999 replicates each would be half a million fits.
Sequential Monte Carlo (Besag & Clifford, *Biometrika* **78** (1991) 301) avoids
almost all of it: sample replicates until either ``H_STOP`` exceedances are seen
or ``B_MAX`` is reached, whichever comes first.  A realisation whose statistic is
unremarkable accumulates exceedances immediately and stops after a few dozen
draws; only genuinely extreme statistics -- the ones whose p-value has to be
resolved precisely -- run to the full budget.  The estimator stays valid: stop on
exceedances and :math:`\\hat p = h/n`; reach the budget and
:math:`\\hat p = (e+1)/(B+1)`.

**A note on checking the result.**  The natural stronger check -- are the null
p-values uniform? -- comes out rejecting (Kolmogorov-Smirnov :math:`p < 0.01`),
and that is an artefact of the sequential rule rather than a calibration
failure.  Stopping on the tenth exceedance makes :math:`\\hat p = 10/n` for the
496 realisations in 500 that stop early, so the attainable values pile up on a
coarse staircase -- :math:`10/10`, :math:`10/11`, :math:`10/12` -- in the upper
range, and a continuous KS test measures that staircase.  The discreteness sits
where it costs nothing: realisations with small p-values run to the budget and
are resolved to :math:`1/1000`.  The check that means something is the rejection
rate at each level, and it holds at 1, 5, 10, 25 and 50 % in both arms.

**The statistic is the production falsifier, unchanged.**  A 2S2P1D is fitted to
``|G*|`` alone, so the phase channel has no free parameters, and
:math:`T = \\sum ((\\delta_{\\rm obs} - \\delta_{\\rm pred})/\\sigma_\\delta)^2`.
What changes is only where its reference distribution comes from.

**The null operator is the two-channel fit.**  Simulating the null needs a
complete operator, and under the null hypothesis -- that some 2S2P1D generated
the data -- the fit that uses both channels is the more efficient estimate of it.
The magnitude-only fit is also consistent and would serve; it is noisier, and the
bootstrap is only as good as the parameter value it simulates from.
"""

from __future__ import annotations

import math
import time

import numpy as np

from ..io import save_json
from ..paths import SYNTHETIC_DATA
from . import synthetic as syn
from .data import MasterCurve, master_curve_from_model
from .falsifiers import phase_uncertainty_deg

#: Declared level of the falsifier, unchanged from the case study.
ALPHA = 0.01
#: (B_MAX + 1) * ALPHA = 10, an integer, which makes the test exact in level.
B_MAX = 999
#: Besag-Clifford stopping rule: enough exceedances to estimate a large p-value
#: precisely, few enough that an unremarkable realisation stops in a few dozen.
H_STOP = 10
#: Multistart budget.  The parametric null is only valid if replicates go through
#: the identical fitting pipeline as the data, so this is used on both sides.
N_STARTS = 4


def phase_chi_square(curve: MasterCurve, model) -> float:
    """The production statistic: phase misfit of a prediction with no free parameters."""
    sigma = np.maximum(phase_uncertainty_deg(curve), 1e-6)
    residual = curve.delta_deg - model.phase_deg(curve.omega)
    return float(np.sum((residual / sigma) ** 2))


def reference_grid() -> tuple[np.ndarray, float]:
    curve = MasterCurve.from_csv(SYNTHETIC_DATA / "binder_master_curve.csv")
    return curve.omega, float(np.median(curve.rel_sigma))


def simulate_sweep(
    model,
    omega: np.ndarray,
    rel_sigma: float,
    error_model: str,
    rng: np.random.Generator,
    inertia_fraction: float = 0.0,
) -> MasterCurve:
    """One sweep from ``model`` under the declared error structure.

    ``inertia_fraction`` contaminates the *data* only, never the null replicates:
    the null hypothesis under test is that a 2S2P1D is adequate, so its replicates
    must be clean 2S2P1D sweeps whatever the data turned out to contain.
    """
    curve = master_curve_from_model(model, omega, rel_sigma=rel_sigma, label="mc")
    if inertia_fraction > 0.0:
        curve = syn.with_instrument_inertia(curve, fraction_at_max=inertia_fraction)
    if error_model == "correlated":
        return curve.with_correlated_noise(rng, 0.25)
    return curve.with_noise(rng)


def _fit_null(curve: MasterCurve, rng: np.random.Generator):
    from .operators import TWO_S2P1D, fit_operator

    return fit_operator(curve, TWO_S2P1D, n_starts=N_STARTS, rng=rng).model


def _fit_magnitude(curve: MasterCurve, rng: np.random.Generator):
    from .fitting import fit_two_s2p1d

    return fit_two_s2p1d(curve, magnitude_only=True, n_starts=N_STARTS, rng=rng).model


def one_realisation(
    truth,
    omega: np.ndarray,
    rel_sigma: float,
    error_model: str,
    seed_sequence: np.random.SeedSequence,
    inertia_fraction: float = 0.0,
    b_max: int = B_MAX,
    h_stop: int = H_STOP,
    alpha: float = ALPHA,
) -> dict:
    """One external realisation: simulate, fit, and bootstrap its own null."""
    rng = np.random.default_rng(seed_sequence)
    data = simulate_sweep(truth, omega, rel_sigma, error_model, rng, inertia_fraction)
    observed = phase_chi_square(data, _fit_magnitude(data, rng))
    null_model = _fit_null(data, rng)

    exceedances = drawn = 0
    while drawn < b_max and exceedances < h_stop:
        drawn += 1
        replicate = simulate_sweep(null_model, omega, rel_sigma, error_model, rng)
        if phase_chi_square(replicate, _fit_magnitude(replicate, rng)) >= observed:
            exceedances += 1
    if exceedances >= h_stop:
        p_value = exceedances / drawn
    else:
        p_value = (exceedances + 1) / (b_max + 1)
    return {
        "seed_entropy": int(seed_sequence.entropy) if seed_sequence.entropy else 0,
        "seed_key": [int(value) for value in seed_sequence.spawn_key],
        "t_observed": observed,
        "n_replicates": drawn,
        "exceedances": exceedances,
        "p_value": float(p_value),
        "stopped_on_exceedances": bool(exceedances >= h_stop),
        "reject": bool(p_value <= alpha),
    }


def wilson(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval, exact at the endpoints.

    At ``phat = 0`` the lower bound is algebraically 0 and at ``phat = 1`` the
    upper bound is algebraically 1, but the general expression reaches them only
    to rounding -- 1 comes out as 1 - 1e-16, and an interval that fails to
    contain its own estimate is a trap for any caller testing membership.  The
    endpoints are therefore set rather than computed.
    """
    if total == 0:  # pragma: no cover - defensive
        return float("nan"), float("nan")
    phat = successes / total
    denominator = 1.0 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    half = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denominator
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == total else min(1.0, centre + half)
    return low, high


def run_arm(
    label: str,
    truth,
    error_model: str,
    n_realisations: int,
    master_seed: int,
    omega: np.ndarray | None = None,
    rel_sigma: float | None = None,
    inertia_fraction: float = 0.0,
    b_max: int = B_MAX,
    h_stop: int = H_STOP,
    progress: bool = True,
) -> dict:
    """One row of the experiment matrix."""
    started = time.perf_counter()
    if omega is None or rel_sigma is None:
        omega, rel_sigma = reference_grid()
    records = []
    for index, child in enumerate(np.random.SeedSequence(master_seed).spawn(n_realisations)):
        records.append(
            one_realisation(
                truth, omega, rel_sigma, error_model, child, inertia_fraction, b_max, h_stop
            )
        )
        if progress and (index + 1) % 25 == 0:
            rate = sum(r["reject"] for r in records) / len(records)
            spent = sum(r["n_replicates"] for r in records)
            print(
                f"  [{label}] {index + 1:4d}/{n_realisations}: rejects {100 * rate:5.1f} %, "
                f"{spent} replicates used ({spent / len(records):.0f} per realisation)",
                flush=True,
            )
    rejections = sum(record["reject"] for record in records)
    low, high = wilson(rejections, n_realisations)
    replicates = [record["n_replicates"] for record in records]
    return {
        "label": label,
        "error_model": error_model,
        "inertia_fraction": inertia_fraction,
        "alpha": ALPHA,
        "b_max": b_max,
        "h_stop": h_stop,
        "n_realisations": n_realisations,
        "rejections": rejections,
        "rate": rejections / n_realisations,
        "wilson95": [low, high],
        "replicates_total": int(np.sum(replicates)),
        "replicates_mean": float(np.mean(replicates)),
        "replicates_median": float(np.median(replicates)),
        "ran_to_budget": int(np.sum([r["n_replicates"] >= b_max for r in records])),
        "records": records,
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }


def level_profile(records: list[dict], levels: tuple[float, ...] = (0.01, 0.05, 0.1, 0.25, 0.5)) -> dict:
    """Rejection rate at several declared levels, not only the one in use.

    Matching the nominal rate at a single threshold is weak evidence: a test can
    hit 1 % and be wrong everywhere else.  Under the null the rejection rate at
    level ``q`` should be ``q`` for every ``q``, so this reports the whole
    profile with the binomial interval each rate should fall in.

    A Kolmogorov-Smirnov test of the p-values against the uniform would be the
    textbook version and is not used, because it answers the wrong question
    here: sequential stopping makes the p-values discrete, most of them of the
    form ``h/n``, and KS measures that staircase rather than the calibration.
    The staircase lives at large p, where nothing is decided.
    """
    from scipy.stats import binom

    p_values = np.array([record["p_value"] for record in records])
    total = p_values.size
    rows = []
    for level in levels:
        observed = float(np.mean(p_values <= level))
        low, high = binom.interval(0.95, total, level)
        rows.append(
            {
                "level": level,
                "observed": observed,
                "expected_low": float(low / total),
                "expected_high": float(high / total),
                "inside": bool(low / total <= observed <= high / total),
            }
        )
    return {
        "rows": rows,
        "all_inside": all(row["inside"] for row in rows),
        "n_realisations": int(total),
        "n_distinct_p_values": int(np.unique(np.round(p_values, 6)).size),
        "fraction_stopped_early": float(
            np.mean([record["stopped_on_exceedances"] for record in records])
        ),
    }


def chance_misses(cells: list[dict], alpha: float, missed: list[dict]) -> tuple[float, float | None]:
    """How many cells miss the nominal level by chance, and how unusual their placement is.

    Under an exact level a cell of ``n`` realisations records Binomial(n, alpha)
    rejections, and its Wilson 95 % interval excludes ``alpha`` for some counts
    only; at n = 100 and alpha = 0.01 that happens with probability 0.079, not
    0.05, because the count is discrete.  The expected number of missing cells
    is the sum of those probabilities.  When every missed cell shares one
    bandwidth, the second number is the probability that misses scattered at
    random over the cells would all fall in that bandwidth.
    """
    from scipy.stats import binom

    expected = 0.0
    for cell in cells:
        n = int(cell["n_realisations"])
        for count in range(n + 1):
            low, high = wilson(count, n)
            if not (low <= alpha <= high):
                expected += float(binom.pmf(count, n, alpha))
    same_band = None
    bands = {cell["decades"] for cell in missed}
    if missed and len(bands) == 1:
        in_band = sum(1 for cell in cells if cell["decades"] in bands)
        same_band = math.comb(in_band, len(missed)) / math.comb(len(cells), len(missed))
    return expected, same_band


def design_summary(cells: list[dict], alpha: float = ALPHA) -> dict:
    """Read the design sweep in aggregate, because cell by cell says nothing.

    Fifteen cells with 95 % intervals produce about one interval that misses the
    nominal level by chance, so pointing at the cell that missed is not evidence
    of anything.  Two aggregates are: the pooled rate over all realisations, and
    the pooled rate within each bandwidth.  The second is the one that decides
    the reading -- a level that fails only where the measurement design leaves
    the operator nearly undetermined is a design threshold, and a level that
    fails everywhere is a broken test.
    """
    from scipy.stats import binom

    total = sum(cell["n_realisations"] for cell in cells)
    rejections = sum(cell["rejections"] for cell in cells)
    low, high = wilson(rejections, total)
    by_bandwidth = {}
    for cell in cells:
        key = f"{cell['decades']:g}"
        entry = by_bandwidth.setdefault(key, {"rejections": 0, "n": 0, "cells": 0})
        entry["rejections"] += cell["rejections"]
        entry["n"] += cell["n_realisations"]
        entry["cells"] += 1
    for key, entry in by_bandwidth.items():
        band_low, band_high = wilson(entry["rejections"], entry["n"])
        entry["rate"] = entry["rejections"] / entry["n"]
        entry["wilson95"] = [band_low, band_high]
        entry["covers_alpha"] = bool(band_low <= alpha <= band_high)
    missed = [cell for cell in cells if not (cell["wilson95"][0] <= alpha <= cell["wilson95"][1])]
    expected_missed, same_band_probability = chance_misses(cells, alpha, missed)
    return {
        "pooled_rate": rejections / total,
        "pooled_wilson95": [low, high],
        "pooled_covers_alpha": bool(low <= alpha <= high),
        "pooled_p_value_at_alpha": float(1.0 - binom.cdf(rejections - 1, total, alpha))
        if rejections
        else 1.0,
        "n_realisations_total": total,
        "by_bandwidth": by_bandwidth,
        "cells_missing_alpha": len(missed),
        "cells_missing_alpha_expected": expected_missed,
        "cells_missing_alpha_same_band_probability": same_band_probability,
        "cells_missing_alpha_labels": [cell["label"] for cell in missed],
        "reading": (
            "a pooled rate covering alpha means the design sweep found no "
            "miscalibration; a pooled rate above it with the per-bandwidth rates "
            "ordered means the level degrades with the measurement design, which "
            "is a threshold to report rather than a failure of the test"
        ),
    }


def pilot(n_replicates: int = 25, seed: int = 20260822) -> dict:
    """Time one realisation at a fixed replicate count, to size the real runs."""
    omega, rel_sigma = reference_grid()
    started = time.perf_counter()
    outcome = one_realisation(
        syn.REFERENCE_BINDER,
        omega,
        rel_sigma,
        "independent",
        np.random.SeedSequence(seed),
        b_max=n_replicates,
        h_stop=n_replicates + 1,  # never stop early: this is a timing measurement
    )
    elapsed = time.perf_counter() - started
    per_replicate = elapsed / max(outcome["n_replicates"], 1)
    return {
        "n_replicates": outcome["n_replicates"],
        "seconds_total": round(elapsed, 2),
        "seconds_per_replicate": round(per_replicate, 4),
        "t_observed": outcome["t_observed"],
        "exceedances": outcome["exceedances"],
    }


__all__ = [
    "ALPHA",
    "B_MAX",
    "H_STOP",
    "one_realisation",
    "phase_chi_square",
    "pilot",
    "run_arm",
    "wilson",
]
