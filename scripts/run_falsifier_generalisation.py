"""Falsifier 1 beyond one generator: level across 2S2P1D generators, power by degree.

    python scripts/run_falsifier_generalisation.py              # identification, arms (e) and (f)
    python scripts/run_falsifier_generalisation.py --arm e      # level across generators
    python scripts/run_falsifier_generalisation.py --arm f      # power against inertia, by degree
    python scripts/run_falsifier_generalisation.py --macros     # numbers + table for the paper
    python scripts/run_falsifier_generalisation.py --workers 8

Arm (a) of ``run_sequential_mc.py`` measured the level of falsifier 1 at one
generator, the reference 70/100 binder, which the reference design identifies
well.  The null of a parametric bootstrap is estimated from the data, so its
level depends on the generator and on the design; it does not travel from one
material to another by itself.  Arm (e) repeats arm (a), same budget and
stopping rule, at three further 2S2P1D generators chosen to span
identification under the reference design:

* ``aged``    -- the constructed aged binder of the package (well identified);
* ``foamed``  -- the published shape of the water-foamed binder F 70/100
  (Table 5 of Iwanski et al. 2021, doi:10.3390/ma14112803: delta 1.7,
  k 0.13, h 0.26, beta 172.3), with the same declared scales as the reference;
  its characteristic time and beta are weakly identified -- only their product,
  the zero-shear viscosity, is;
* ``shifted`` -- the reference shape with its characteristic time moved three
  decades down, so the band sees only the low-frequency side of the
  transition and the glassy side is unobserved (weakly identified by design).

Identification is measured, not asserted: the 2S2P1D null is fitted to
``N_IDENT`` simulated sweeps of each generator, reference included, and the
spread of the fitted log10 parameters is recorded.

Arm (f) measures power at six degrees of instrument inertia below the 25 % of
arm (c), on the reference binder, so that the level of arm (a) and the power of
arm (c) become the two ends of one curve.

Realisations are independent, so they run in a process pool.  Each receives the
child seed it would receive serially (``SeedSequence(master).spawn(n)``) and
results are stored in that order, so the output does not depend on the number
of workers.  Workers opt out of Windows execution-speed throttling (EcoQoS),
which otherwise moves background processes to efficiency cores.
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, write_macros  # noqa: E402
from mkoif.paths import RESULTS, SECTIONS, ensure_output_dirs  # noqa: E402
from mkoif.viscoelastic import synthetic as syn  # noqa: E402
from mkoif.viscoelastic.sequential_mc import (  # noqa: E402
    ALPHA,
    _fit_null,
    level_profile,
    one_realisation,
    reference_grid,
    simulate_sweep,
    wilson,
)

#: Generators of arm (e), declared before running.  The reference itself is
#: arm (a) of run_sequential_mc.py and is not rerun here.
GENERATORS = {
    "aged": (syn.AGED_BINDER, "constructed aged binder"),
    "foamed": (
        replace(syn.REFERENCE_BINDER, k=0.13, h=0.26, delta=1.7, beta=172.3),
        "published shape of the foamed binder F 70/100",
    ),
    "shifted": (
        replace(syn.REFERENCE_BINDER, tau=syn.REFERENCE_BINDER.tau * 1.0e-3),
        "reference shape, characteristic time three decades lower",
    ),
}
IDENT_GENERATORS = {"reference": (syn.REFERENCE_BINDER, "reference 70/100"), **GENERATORS}
PARAMETERS = ("g_glassy", "k", "h", "delta", "tau", "beta")

N_LEVEL = 200
N_POWER = 100
N_IDENT = 200
INERTIA_FRACTIONS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20)

SEED = 20261123


def _path(arm: str) -> Path:
    return RESULTS / f"sequential_mc_{arm}.json"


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


def _realisation(task: tuple) -> dict:
    truth, omega, rel_sigma, error_model, child, inertia, b_max, h_stop = task
    return one_realisation(truth, omega, rel_sigma, error_model, child, inertia, b_max, h_stop)


def _identify(task: tuple) -> list[float]:
    truth, omega, rel_sigma, child = task
    rng = np.random.default_rng(child)
    model = _fit_null(simulate_sweep(truth, omega, rel_sigma, "independent", rng), rng)
    return [float(getattr(model, name)) for name in PARAMETERS]


def _cell(pool, label, truth, n, master_seed, inertia=0.0, b_max=999, h_stop=10) -> dict:
    started = time.perf_counter()
    omega, rel_sigma = reference_grid()
    children = np.random.SeedSequence(master_seed).spawn(n)
    tasks = [(truth, omega, rel_sigma, "independent", c, inertia, b_max, h_stop) for c in children]
    records = list(pool.map(_realisation, tasks, chunksize=1))
    rejections = sum(record["reject"] for record in records)
    low, high = wilson(rejections, n)
    replicates = [record["n_replicates"] for record in records]
    outcome = {
        "label": label,
        "error_model": "independent",
        "inertia_fraction": inertia,
        "alpha": ALPHA,
        "b_max": b_max,
        "h_stop": h_stop,
        "master_seed": master_seed,
        "n_realisations": n,
        "rejections": rejections,
        "rate": rejections / n,
        "wilson95": [low, high],
        "replicates_total": int(np.sum(replicates)),
        "replicates_mean": float(np.mean(replicates)),
        "replicates_median": float(np.median(replicates)),
        "ran_to_budget": int(np.sum([r["n_replicates"] >= b_max for r in records])),
        "records": records,
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }
    print(
        f"  {label}: {100 * outcome['rate']:5.1f} % [{100 * low:.1f}, {100 * high:.1f}] of {n}, "
        f"{outcome['replicates_mean']:.0f} replicates each, {outcome['wall_clock_seconds'] / 60:.1f} min",
        flush=True,
    )
    return outcome


def identification(pool) -> dict:
    omega, rel_sigma = reference_grid()
    out = {}
    for index, (name, (truth, description)) in enumerate(IDENT_GENERATORS.items()):
        children = np.random.SeedSequence(SEED + 500 + index).spawn(N_IDENT)
        fitted = np.array(list(pool.map(_identify, [(truth, omega, rel_sigma, c) for c in children])))
        logs = np.log10(np.abs(fitted))
        true = np.log10(np.abs(np.array([getattr(truth, p) for p in PARAMETERS])))
        out[name] = {
            "description": description,
            "truth": {p: float(getattr(truth, p)) for p in PARAMETERS},
            "n_fits": N_IDENT,
            "sd_log10": {p: float(s) for p, s in zip(PARAMETERS, logs.std(axis=0, ddof=1))},
            "median_bias_log10": {p: float(b) for p, b in zip(PARAMETERS, np.median(logs, axis=0) - true)},
            "sd_log10_viscosity": float(np.std(logs[:, 0] + logs[:, 4] + logs[:, 5], ddof=1)),
        }
        sd = out[name]["sd_log10"]
        print(
            f"  identification {name:9s}: sd log10 tau {sd['tau']:.2f}, beta {sd['beta']:.2f}, "
            f"viscosity {out[name]['sd_log10_viscosity']:.2f} decades",
            flush=True,
        )
    return out


def run_e(pool) -> dict:
    started = time.perf_counter()
    cells = []
    for index, (name, (truth, description)) in enumerate(GENERATORS.items()):
        cell = _cell(pool, f"(e) {name}", truth, N_LEVEL, SEED + index)
        cell["generator"] = name
        cell["description"] = description
        cell["truth"] = {p: float(getattr(truth, p)) for p in PARAMETERS}
        cell["level_profile"] = level_profile(cell["records"])
        cells.append(cell)
    return {
        "label": "(e) level across generators",
        "alpha": ALPHA,
        "cells": cells,
        "identification": identification(pool),
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }


def run_f(pool) -> dict:
    started = time.perf_counter()
    cells = []
    for index, fraction in enumerate(INERTIA_FRACTIONS):
        cell = _cell(
            pool, f"(f) inertia {100 * fraction:g} %", syn.REFERENCE_BINDER, N_POWER,
            SEED + 100 + index, inertia=fraction, b_max=499, h_stop=5,
        )
        cells.append(cell)
    return {
        "label": "(f) power against inertia, by degree",
        "alpha": ALPHA,
        "cells": cells,
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
    }


def _load(arm: str) -> dict | None:
    path = _path(arm)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _pct(value: float) -> str:
    return f"{100 * value:.1f}"


TAGS = {"aged": "Aged", "foamed": "Foamed", "shifted": "Shifted", "reference": "Ref"}
WORDS = {1: "One", 2: "Two", 5: "Five", 10: "Ten", 15: "Fifteen", 20: "Twenty", 25: "TwentyFive"}


def macros() -> dict[str, str]:
    out: dict[str, str] = {}
    e, f = _load("e"), _load("f")
    if e is not None:
        out["VeGenN"] = str(N_LEVEL)
        out["VeGenIdentN"] = str(N_IDENT)
        covering = 0
        for cell in e["cells"]:
            tag = TAGS[cell["generator"]]
            out[f"VeGen{tag}Rate"] = _pct(cell["rate"])
            out[f"VeGen{tag}Lo"] = _pct(cell["wilson95"][0])
            out[f"VeGen{tag}Hi"] = _pct(cell["wilson95"][1])
            covering += cell["wilson95"][0] <= ALPHA <= cell["wilson95"][1]
        a = _load("a")
        if a is not None:
            covering += a["wilson95"][0] <= ALPHA <= a["wilson95"][1]
            out["VeGenCovering"] = str(covering)
            out["VeGenCount"] = str(len(e["cells"]) + 1)
            pooled_rej = a["rejections"] + sum(cell["rejections"] for cell in e["cells"])
            pooled_n = a["n_realisations"] + sum(cell["n_realisations"] for cell in e["cells"])
            low, high = wilson(pooled_rej, pooled_n)
            out["VeGenPooledRate"] = _pct(pooled_rej / pooled_n)
            out["VeGenPooledLo"] = _pct(low)
            out["VeGenPooledHi"] = _pct(high)
            out["VeGenPooledN"] = str(pooled_n)
        for name, entry in e["identification"].items():
            tag = TAGS[name]
            out[f"VeGen{tag}SdTau"] = f"{entry['sd_log10']['tau']:.2f}"
            out[f"VeGen{tag}SdBeta"] = f"{entry['sd_log10']['beta']:.2f}"
            out[f"VeGen{tag}SdVisc"] = f"{entry['sd_log10_viscosity']:.2f}"
    if f is not None:
        out["VePowN"] = str(N_POWER)
        for cell in f["cells"]:
            tag = WORDS[round(100 * cell["inertia_fraction"])]
            out[f"VePow{tag}Rate"] = _pct(cell["rate"])
            out[f"VePow{tag}Lo"] = _pct(cell["wilson95"][0])
            out[f"VePow{tag}Hi"] = _pct(cell["wilson95"][1])
        above = [c["inertia_fraction"] for c in f["cells"] if c["wilson95"][0] >= 0.9]
        out["VePowNinetyAt"] = f"{100 * min(above):g}" if above else "none"
        # The power curve runs on a smaller Monte Carlo budget than the level.
        out["VePowB"] = str(f["cells"][0]["b_max"])
        out["VePowStop"] = str(f["cells"][0]["h_stop"])
    # The bandwidth check of the corrected analytic construction
    # (run_falsifier_calibration.py --gradient), quoted in the same paragraph.
    gradient_path = RESULTS / "viscoelastic_falsifier_gradient.json"
    if gradient_path.exists():
        gradient = json.loads(gradient_path.read_text(encoding="utf-8"))
        names = {6: "Six", 5: "Five", 4: "Four", 3: "Three", 2: "Two"}
        for row in gradient["rows"]:
            out[f"VeGrad{names[round(row['decades'])]}"] = f"{100 * row['rejection_rate']:g}"
        out["VeGradN"] = str(gradient["rows"][0]["n_realisations"])
        out["VeGradCorr"] = f"{gradient['rate_vs_spread_correlation']:.2f}"
    return out


def table() -> str | None:
    """Rows of the level-and-power table, generated so no number is typed by hand."""
    e, f, a, c = _load("e"), _load("f"), _load("a"), _load("c")
    if e is None or a is None:
        return None
    ident = e["identification"]
    lines = [
        "% GENERATED by scripts/run_falsifier_generalisation.py. Do not edit manually.",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"\textbf{Data generated by} & \textbf{Contamination} & \textbf{sd $\log_{10}\hat\tau$} & "
        r"\textbf{sd $\log_{10}\hat\beta$} & \textbf{Rejection rate (\%)} \\",
        r"\midrule",
    ]

    def row(label, contamination, name, cell):
        sd = ident[name]["sd_log10"] if name else None
        sd_tau = f"{sd['tau']:.2f}" if sd else "--"
        sd_beta = f"{sd['beta']:.2f}" if sd else "--"
        # Wilson intervals in parentheses, as in the text: with numbered
        # citations, a bracketed pair reads as two references.
        rate = f"{_pct(cell['rate'])} ({_pct(cell['wilson95'][0])}--{_pct(cell['wilson95'][1])})"
        lines.append(f"{label} & {contamination} & {sd_tau} & {sd_beta} & {rate} \\\\")

    row(r"Reference 70/100, $n={}$".format(a["n_realisations"]), "none", "reference", a)
    labels = {
        "aged": "Aged (constructed)",
        "foamed": "Foamed F 70/100 shape",
        "shifted": r"Reference, $\tau/10^{3}$",
    }
    for cell in e["cells"]:
        row(f"{labels[cell['generator']]}, $n={cell['n_realisations']}$", "none", cell["generator"], cell)
    if f is not None:
        lines.append(r"\midrule")
        for cell in f["cells"]:
            row(
                r"Reference 70/100, $n={}$".format(cell["n_realisations"]),
                f"inertia {100 * cell['inertia_fraction']:g}\\,\\%", None, cell,
            )
        if c is not None:
            row(
                r"Reference 70/100, $n={}$".format(c["n_realisations"]),
                f"inertia {100 * c['inertia_fraction']:g}\\,\\%", None, c,
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("e", "f"), action="append")
    parser.add_argument("--macros", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 8))
    args = parser.parse_args()
    ensure_output_dirs()

    if args.macros:
        path = write_macros(
            "numbers_falsifier_generalisation.tex", macros(), "scripts/run_falsifier_generalisation.py"
        )
        print(f"wrote {path.name}")
        rows = table()
        if rows is not None:
            target = SECTIONS / "table_falsifier_generalisation.tex"
            target.write_text(rows, encoding="utf-8", newline="\n")
            print(f"wrote {target.name}")
        return 0

    _exclude_from_throttling()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_exclude_from_throttling) as pool:
        for arm in args.arm or ("e", "f"):
            print(f"=== arm ({arm}), {args.workers} workers ===", flush=True)
            outcome = run_e(pool) if arm == "e" else run_f(pool)
            outcome["environment"] = environment_record(seed=SEED, workers=args.workers)
            _path(arm).write_text(json.dumps(outcome, indent=1, sort_keys=True), encoding="utf-8")
            print(f"wrote results/sequential_mc_{arm}.json ({outcome['wall_clock_seconds'] / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
