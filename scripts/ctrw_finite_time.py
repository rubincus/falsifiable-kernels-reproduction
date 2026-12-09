"""Finite-time counting function of the Pareto CTRW (manuscript Sec. 4.1).

    python scripts/ctrw_finite_time.py
    python scripts/ctrw_finite_time.py --macros   # from the stored results

The CTRW generator of this package (``ctrw_paths``) draws waiting times from
the unit-scale Pareto law psi(tau) = alpha tau^(-1-alpha), tau >= 1 step, and
unit-variance jumps, so its ensemble MSD is E[n(t)], the mean number of
renewals in [0, t].  The scaling limit gives E[n(t)] ~ t^alpha, but the
corrections decay slowly, and this script measures what they do to the
exponent seen over the window of the simulations:

* a Monte Carlo estimate of E[n(t)] at every integer t <= 2048, from 40 000
  renewal paths per alpha drawn with the generator's waiting law;
* its log-log slope over t = 32..2048, fitted exactly as the sensitivity sweep
  (``robustness_sweep``) fits the ensemble MSD -- least squares over every
  integer time -- with a jackknife standard error over 20 batches of paths;
* the same slope for the asymptotic series of the manuscript,

      E[n(t)] = sum_k [alpha/(1-alpha)]^(k-1) t^(1-k(1-alpha))
                      / (Gamma(1-alpha)^k Gamma(2-k(1-alpha))) - 1 + o(1),

  summed over its non-vanishing terms, k(1-alpha) <= 1, and for its first two
  terms and the constant alone;
* all slopes also on 25 log-spaced fitting times, as a measure of how much the
  choice of fitting points moves them.

Batches use independent child seeds (``SeedSequence(SEED).spawn``), so the
result does not depend on the order in which they run.  About ten seconds.
Writes ``results/ctrw_finite_time.json`` and
``paper/sections/numbers_ctrw_finite_time.tex``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, load_json, save_json, write_macros  # noqa: E402
from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.trajectories.config import N_SWEEP_STEP, SWEEP_ALPHAS  # noqa: E402
from mkoif.trajectories.generators import slope  # noqa: E402

SEED = 20261210
N_PATHS = 40_000
N_BATCHES = 20
FIT_START = 32  # first fitting time of the sensitivity sweep
N_LOG_TIMES = 25
RESULT = "ctrw_finite_time.json"
SCRIPT = "scripts/ctrw_finite_time.py"


def renewal_count_sums(n_steps: int, count: int, rng: np.random.Generator, alpha: float,
                       block: int = 64) -> np.ndarray:
    """Sum over ``count`` renewal paths of n(t), for t = 0, 1, ..., n_steps.

    Waiting times are ``1 + rng.pareto(alpha)``, the law used by ``ctrw_paths``.
    A renewal at time s enters n(t) for every integer t >= s, so binning the
    renewals by ceil(s) and accumulating gives n(t) on the integer grid, as
    ``searchsorted(..., side="right")`` does in the generator.
    """
    per_bin = np.zeros(n_steps + 1, dtype=np.int64)
    clock = np.zeros(count)
    active = np.arange(count)
    while active.size:
        waits = 1.0 + rng.pareto(alpha, size=(active.size, block))
        epochs = clock[active, None] + np.cumsum(waits, axis=1)
        inside = epochs <= n_steps
        per_bin += np.bincount(np.ceil(epochs[inside]).astype(np.int64), minlength=n_steps + 1)
        clock[active] = epochs[:, -1]
        active = active[epochs[:, -1] <= n_steps]
    return np.cumsum(per_bin)


def series_terms(alpha: float) -> list[dict]:
    """Exponent and coefficient of each non-vanishing term of the series (tau0 = 1)."""
    ratio = alpha / (1.0 - alpha)
    gamma = math.gamma(1.0 - alpha)
    terms = []
    k = 1
    while k * (1.0 - alpha) <= 1.0 + 1e-12:
        exponent = 1.0 - k * (1.0 - alpha)
        coefficient = ratio ** (k - 1) / (gamma**k * math.gamma(2.0 - k * (1.0 - alpha)))
        terms.append({"k": k, "exponent": exponent, "coefficient": coefficient})
        k += 1
    return terms


def series_value(times: np.ndarray, terms: list[dict], n_terms: int | None = None) -> np.ndarray:
    """The series truncated to its first ``n_terms`` terms, minus 1."""
    chosen = terms if n_terms is None else terms[:n_terms]
    return sum(t["coefficient"] * times ** t["exponent"] for t in chosen) - 1.0


def _slopes(times_all: np.ndarray, values: np.ndarray, log_times: np.ndarray) -> dict:
    """Least-squares log-log slope on every integer time and on log-spaced times."""
    return {
        "all_integer_times": slope(times_all, values[times_all]),
        "log_spaced_times": slope(log_times, values[log_times]),
    }


def study(alpha: float, children: list[np.random.SeedSequence]) -> dict:
    n_steps = N_SWEEP_STEP
    per_batch = N_PATHS // N_BATCHES
    batch_sums = np.array([
        renewal_count_sums(n_steps, per_batch, np.random.default_rng(child), alpha)
        for child in children
    ], dtype=float)
    mean_count = batch_sums.sum(axis=0) / N_PATHS
    times_all = np.arange(FIT_START, n_steps + 1)
    log_times = np.unique(np.geomspace(FIT_START, n_steps, N_LOG_TIMES).round().astype(int))
    monte_carlo = _slopes(times_all, mean_count, log_times)
    # Jackknife over batches: leave one batch out, refit, combine.
    leave_one_out = np.array([
        slope(times_all, ((batch_sums.sum(axis=0) - batch_sums[b]) / (N_PATHS - per_batch))[times_all])
        for b in range(N_BATCHES)
    ])
    jackknife_se = float(math.sqrt((N_BATCHES - 1) / N_BATCHES
                                   * np.sum((leave_one_out - leave_one_out.mean()) ** 2)))
    terms = series_terms(alpha)
    grid = np.arange(n_steps + 1, dtype=float)
    grid[0] = np.nan  # t = 0 is never fitted; avoids 0 ** negative
    full = series_value(grid, terms)
    leading = series_value(grid, terms, n_terms=2)
    return {
        "alpha": alpha,
        "n_paths": N_PATHS,
        "n_batches": N_BATCHES,
        "fit_window": [FIT_START, n_steps],
        "log_spaced_fit_times": log_times.tolist(),
        "mean_count": {str(t): float(mean_count[t]) for t in (FIT_START, 64, 128, 256, 512, 1024, n_steps)},
        "monte_carlo_slope": monte_carlo,
        "monte_carlo_slope_jackknife_se": jackknife_se,
        "series_terms": terms,
        "series_slope_nonvanishing_terms": _slopes(times_all, full, log_times),
        "series_slope_two_terms_and_constant": _slopes(times_all, leading, log_times),
        "series_minus_monte_carlo_at": {
            str(t): float(full[t] - mean_count[t]) for t in (FIT_START, 256, n_steps)
        },
    }


def macros(payload: dict) -> dict[str, str]:
    tags = {"0.50": "Lo", "0.70": "Mid", "0.85": "Hi"}
    largest_se = max(row["monte_carlo_slope_jackknife_se"] for row in payload["rows"])
    out = {
        "CtrwFtNPaths": f"{payload['n_paths']:,}".replace(",", r"\,"),
        "CtrwFtSeed": str(payload["environment"]["seed"]),
        # Rounded up, so that "standard error at most ..." stays true.
        "CtrwFtSeMax": f"{math.ceil(1000.0 * largest_se) / 1000.0:.3f}",
    }
    for row in payload["rows"]:
        tag = tags[f"{row['alpha']:.2f}"]
        out[f"CtrwFtSlope{tag}"] = f"{row['monte_carlo_slope']['all_integer_times']:.3f}"
        out[f"CtrwFtSeriesSlope{tag}"] = f"{row['series_slope_nonvanishing_terms']['all_integer_times']:.3f}"
        out[f"CtrwFtLeadSlope{tag}"] = f"{row['series_slope_two_terms_and_constant']['all_integer_times']:.3f}"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--macros", action="store_true", help="rewrite the macros from the stored results")
    args = parser.parse_args()
    ensure_output_dirs()
    if args.macros:
        payload = load_json(RESULT)
    else:
        children = np.random.SeedSequence(SEED).spawn(len(SWEEP_ALPHAS) * N_BATCHES)
        rows = [
            study(alpha, children[i * N_BATCHES:(i + 1) * N_BATCHES])
            for i, alpha in enumerate(SWEEP_ALPHAS)
        ]
        payload = {
            "description": (
                "Mean number of renewals of the unit-scale Pareto CTRW and its log-log slope over "
                "the window of the sensitivity sweep, against the asymptotic series"
            ),
            "n_paths": N_PATHS,
            "rows": rows,
            "environment": environment_record(seed=SEED),
        }
        save_json(RESULT, payload)
        for row in rows:
            mc = row["monte_carlo_slope"]
            print(
                f"alpha={row['alpha']:.2f}: Monte Carlo slope {mc['all_integer_times']:.4f} "
                f"(jackknife SE {row['monte_carlo_slope_jackknife_se']:.4f}; log-spaced "
                f"{mc['log_spaced_times']:.4f}); series {row['series_slope_nonvanishing_terms']['all_integer_times']:.4f} "
                f"({row['series_slope_nonvanishing_terms']['log_spaced_times']:.4f}); "
                f"two terms + constant {row['series_slope_two_terms_and_constant']['all_integer_times']:.4f} "
                f"({row['series_slope_two_terms_and_constant']['log_spaced_times']:.4f})"
            )
    path = write_macros("numbers_ctrw_finite_time.tex", macros(payload), SCRIPT)
    print(f"wrote results/{RESULT} and {path.name}" if not args.macros else f"wrote {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
