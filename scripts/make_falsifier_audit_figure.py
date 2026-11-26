"""Main figure for the falsifier audit: repair cascade, design threshold,
and the cost of the sequential Monte Carlo calibration.

Usage::

    python scripts/make_falsifier_audit_figure.py

Requires ``results/viscoelastic_falsifier_calibration.json`` and
``results/sequential_mc_{a,d}.json``.  Writes
``paper/figures/fig10_falsifier_audit.pdf``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mkoif.style import COLORS, plt, setup_style  # noqa: E402


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def load(name: str) -> dict:
    with open(ROOT / "results" / name, encoding="utf8") as fh:
        return json.load(fh)


def main() -> int:
    setup_style()
    cal = load("viscoelastic_falsifier_calibration.json")
    seq_a = load("sequential_mc_a.json")
    seq_d = load("sequential_mc_d.json")

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.55))

    # ------------------------------------------------------------- (a)
    # The repair cascade, all rates on the operator that generated the data.
    rows = {(r["ensemble_channel"], r["contamination"]): r for r in cal["rows"]}
    complex_row = rows[("complex", "none")]
    magnitude_row = rows[("magnitude", "none")]

    def stage(rate: float, n: int) -> tuple[float, float, float]:
        """Rate in percent with the Wilson interval (fractions) of its count."""
        return (100 * rate, *wilson(round(rate * n), n))

    # The point test uses no ensemble: both uncontaminated rows carry its rate.
    point = stage(complex_row["point_rejection_rate"], complex_row["n_realisations"])
    band_complex = stage(complex_row["band_rejection_rate"], complex_row["n_realisations"])
    band_mag = stage(magnitude_row["band_rejection_rate"], magnitude_row["n_realisations"])
    null_rate = 100 * seq_a["level_profile"]["rows"][0]["observed"]
    k_null = round(null_rate * seq_a["level_profile"]["n_realisations"] / 100)
    null = (null_rate, *wilson(k_null, seq_a["level_profile"]["n_realisations"]))
    stages = [point, band_complex, band_mag, null]
    labels = ["point", "band\n$(G',G'')$", "band\n$(|G^*|)$", "simulated\nnull"]
    cols = [COLORS["model"], COLORS["model"], COLORS["warn"], COLORS["alt"]]
    ax = axes[0]
    for i, ((rate, lo, hi), c) in enumerate(zip(stages, cols)):
        lo = max(100 * lo, 0.12)
        ax.errorbar(i, rate, yerr=[[rate - lo], [100 * hi - rate]], fmt="o",
                    ms=4.5, color=c, capsize=2.5, lw=1.1)
    ax.axhline(1.0, color=COLORS["grey"], lw=0.8, ls="--")
    ax.text(-0.32, 1.28, "declared 1%", fontsize=6.5, color=COLORS["grey"])
    ax.set_yscale("log")
    ax.set_ylim(0.1, 160)
    ax.set_xticks(range(4), labels, fontsize=6.8)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylabel("false-rejection rate (%)")
    ax.set_title("(a) repairing the falsifier", fontsize=9)

    # ------------------------------------------------------------- (b)
    # Level of the simulated-null test against measurement bandwidth.
    by_bw = seq_d["summary"]["by_bandwidth"]
    bws = sorted(int(b) for b in by_bw)
    ax = axes[1]
    ax.axvspan(1.5, 2.5, color=COLORS["light"], zorder=0)
    for b in bws:
        row = by_bw[str(b)]
        rate = 100 * row["rate"]
        lo, hi = (100 * v for v in row["wilson95"])
        c = COLORS["model"] if not row["covers_alpha"] else COLORS["truth"]
        # Drawn at the observed rate even when it is zero (no rejection at six
        # decades): the marker sits on the axis, unclipped, and the whisker
        # runs from 0 to the upper Wilson limit.
        ax.errorbar(b, rate, yerr=[[max(rate - lo, 0)], [hi - rate]],
                    fmt="s", ms=4, color=c, capsize=2.5, lw=1.1, clip_on=False)
    ax.axhline(1.0, color=COLORS["grey"], lw=0.8, ls="--")
    ax.set_ylim(0, 6)
    ax.set_xticks(bws)
    ax.text(2.0, 5.45, "excess false\nrejection", fontsize=6.5, ha="center",
            color=COLORS["model"])
    ax.set_xlabel("centred bandwidth (decades)")
    ax.set_ylabel("false-rejection rate (%)")
    ax.set_title("(b) level across bandwidths", fontsize=9)

    # ------------------------------------------------------------- (c)
    # What sequential stopping costs, against the fixed budget.
    reps = [r["n_replicates"] for r in seq_a["records"]]
    ax = axes[2]
    ax.hist(reps, bins=40, color=COLORS["truth"], alpha=0.85)
    ax.axvline(seq_a["b_max"], color=COLORS["model"], lw=1.1, ls="--")
    mean_r = sum(reps) / len(reps)
    med_r = sorted(reps)[len(reps) // 2]
    # R is the number of bootstrap replicates; B is reserved for bandwidth.
    ax.text(seq_a["b_max"] * 0.96, ax.get_ylim()[1] * 0.42,
            f"fixed budget\n$R={seq_a['b_max']}$", fontsize=6.5, ha="right",
            color=COLORS["model"])
    ax.text(0.30, 0.93,
            f"mean {mean_r:.0f}, median {med_r}\n"
            f"{seq_a['b_max'] / mean_r:.0f}-fold saving",
            fontsize=6.8, transform=ax.transAxes, va="top")
    ax.set_xlabel("replicates per realisation")
    ax.set_ylabel("realisations")
    ax.set_title("(c) sequential stopping", fontsize=9)

    fig.tight_layout(pad=0.4)
    out = ROOT / "paper" / "figures" / "fig10_falsifier_audit.pdf"
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
