"""The six manuscript figures of the trajectory domain.

From the original reproduction script, with the output directory taken from
:mod:`mkoif.paths`.  The degeneracy and identifiability figures are laid out
in two rows sized for a full-width figure in the MDPI layout; their data are
the stored results, so ``scripts/make_trajectory_figures.py`` redraws them
without rerunning the simulations.
"""

from __future__ import annotations

import math

import numpy as np
from matplotlib.patches import FancyBboxPatch

from ..io import save_json
from ..paths import FIGURES as FIG
from ..style import plt, setup_style
from .config import ALPHA, FIXED_LAGS, N_STEP, N_TRAJ
from .generators import slope, tamsd


BOX_PAD = 0.012


def box(ax, x, y, w, h, text, face="#f2f4f7", edge="#222222", bold=False, size=8, hatch=None, inset=False):
    # inset=True keeps the drawn outline, rounded padding included, inside
    # (x, y, w, h), so that boxes laid out on a grid with gaps do not overlap.
    pad = BOX_PAD if inset else 0.0
    patch = FancyBboxPatch(
        (x + pad, y + pad), w - 2 * pad, h - 2 * pad, boxstyle=f"round,pad={BOX_PAD},rounding_size={BOX_PAD}",
        linewidth=0.8, edgecolor=edge, facecolor=face, hatch=hatch
    )
    ax.add_patch(patch)
    # On a hatched box the hatch would cross the glyphs: the text gets a
    # backing in the box colour so that it stays legible at print size.
    backing = dict(boxstyle="round,pad=0.25", facecolor=face, edgecolor="none") if hatch else None
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=size, weight="bold" if bold else "normal", bbox=backing)


def figure_mkoif() -> None:
    columns = ["Mechanism", "Memory kernel", "Representation", "Observable", "Falsification test"]
    rows = [
        ("Heavy-tailed waiting\ntimes (CTRW)", r"$\kappa(t)\propto t^{-\alpha}$", "Caputo / RL", "Ageing; EB;\npropagator", "Renewal predictions\nfail?", "normal"),
        ("Power-law friction\n(generalized Langevin)", r"$\gamma(t)\propto t^{-\beta}$", "fractional GLE", "Response and noise\ncorrelations", "Fluctuation–dissipation\ncompatible?", "normal"),
        ("Broad relaxation\nspectrum", "Mittag-Leffler /\nPrabhakar kernel", "Prabhakar-type", "Relaxation\nspectrum", "Spectrum\nnon-negative?", "normal"),
        ("Hamiltonian chaos\n(sticking and recurrence)", "Algebraic recurrence /\neffective memory", "Fractional kinetic\nlimit", "Recurrence; Lévy-walk\nscaling", "Recurrence and coupling\npredictions fail?", "blue"),
        ("Single exponential\nrelaxation", r"$K(t)=e^{-\lambda t}$", "Caputo–Fabrizio\nlabel contested", "One relaxation\ntime", "Finite-state embedding\nsucceeds?", "red"),
        ("Quenched\nheterogeneity", "No temporal kernel:\nmixture of rates", "No temporal\nfractional operator", "Non-Gaussianity;\nstationarity", "Conditioning removes\nanomaly?", "amber"),
    ]
    fig, ax = plt.subplots(figsize=(12.0, 5.7))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    gap = 0.012; left = 0.015; width = (0.97 - 4 * gap) / 5; header_h = 0.075
    for j, title in enumerate(columns):
        x = left + j * (width + gap)
        box(ax, x, 0.905, width, header_h, title, face="#dce4ef", bold=True, size=8.6, inset=True)
        if j < 4:
            ax.annotate("", xy=(x + width + gap * 0.85, 0.943), xytext=(x + width, 0.943), arrowprops=dict(arrowstyle="-|>", lw=0.8))
    row_h = 0.105
    for i, row in enumerate(rows):
        y = 0.775 - i * 0.128
        for j, value in enumerate(row[:5]):
            x = left + j * (width + gap)
            face, edge = "#f2f4f7", "#222222"
            if row[5] == "red" and j >= 2: face, edge = "#fff0ef", "#c73b2e"
            if row[5] == "amber" and j >= 2: face, edge = "#fff7df", "#c98500"
            hatch = "///" if row[5] == "red" and j >= 2 else (".." if row[5] == "amber" and j >= 2 else None)
            box(ax, x, y, width, row_h, value, face=face, edge=edge, size=7.2, hatch=hatch, inset=True)
            if j < 4:
                ax.annotate("", xy=(x + width + gap * 0.85, y + row_h / 2), xytext=(x + width, y + row_h / 2), arrowprops=dict(arrowstyle="-|>", color="#7c8796", lw=0.7))
    fig.savefig(FIG / "fig01_mkoif.pdf", bbox_inches="tight")
    plt.close(fig)


def figure_taxonomy() -> None:
    headers = ["Kernel / family", "Short-time behaviour", "Sonine inverse", "Composition law", "Interpretive status"]
    rows = [
        ["Power-law Caputo / RL", "singular", "yes (standard pair)", "conditional for derivatives", "standard fractional"],
        ["Tempered", "singular", "definition-dependent", "conditional", "truncated power-law"],
        ["Prabhakar", "parameter-dependent", "on stated ranges", "generalized / conditional", "broad relaxation"],
        ["Distributed order", "weight-dependent", "conditional", "no single order", "multiscale memory"],
        ["Variable order", "definition-dependent", "not generally convolutional", "generally absent", "evolving memory"],
        ["Caputo–Fabrizio", "bounded exponential", "no classical Sonine pair", "no general index law", "finite-time fading memory"],
        ["Atangana–Baleanu", "bounded Mittag-Leffler kernel", "no classical Sonine pair", "no general index law", "bounded-kernel memory"],
    ]
    fig, ax = plt.subplots(figsize=(11.7, 5.1)); ax.axis("off")
    # The second column is wide enough for "bounded Mittag-Leffler kernel".
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="center", loc="center", colWidths=[0.18,0.21,0.21,0.20,0.20])
    table.auto_set_font_size(False); table.set_fontsize(7.8); table.scale(1, 1.65)
    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0.7)
        if r == 0:
            cell.set_facecolor("#dce4ef"); cell.set_text_props(weight="bold")
        elif r in (6, 7):
            cell.set_facecolor("#fff0ef" if c >= 2 else "#f2f4f7")
            if c >= 2: cell.set_hatch("///")
        elif r == 5:
            cell.set_facecolor("#fff7df" if c >= 2 else "#f2f4f7")
            if c >= 2: cell.set_hatch("..")
        else:
            cell.set_facecolor("#eef7f2" if c == 4 else "#f2f4f7")
        if cell.get_hatch():
            # Backing in the cell colour so that the hatch does not cross the text.
            cell.get_text().set_bbox(dict(boxstyle="round,pad=0.25", facecolor=cell.get_facecolor(), edgecolor="none"))
    fig.savefig(FIG / "fig02_taxonomy.pdf", bbox_inches="tight")
    plt.close(fig)


def figure_degeneracy(data: dict) -> None:
    colors = {"CTRW":"#0072B2", "fBm":"#D55E00", "SBM":"#009E73", "DD":"#CC79A7"}
    # Two rows sized for a full-width journal figure (about 18 cm): the two
    # curve panels on top, the three bar panels below.
    fig = plt.figure(figsize=(7.2, 5.4))
    grid = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0])
    axes = [
        fig.add_subplot(grid[0, 0:3]), fig.add_subplot(grid[0, 3:6]),
        fig.add_subplot(grid[1, 0:2]), fig.add_subplot(grid[1, 2:4]),
        fig.add_subplot(grid[1, 4:6]),
    ]
    processes = data["processes"]
    t = np.arange(N_STEP + 1)
    for name in ("CTRW", "fBm", "SBM", "DD"):
        curve = np.asarray(processes[name]["eam"])
        curve = curve / curve[N_STEP // 2]
        # A CTRW walker has not jumped yet at the first times, so its MSD is
        # exactly zero there; on log axes that draws a spurious vertical drop.
        positive = curve[1:] > 0
        axes[0].loglog(t[1:][positive], curve[1:][positive], label=name, color=colors[name], lw=1.4)
    guide = (t[1:] / (N_STEP / 2)) ** ALPHA
    axes[0].loglog(t[1:], guide, color="#666666", lw=0.8, label=r"$t^{0.7}$ guide")
    axes[0].set(title="(a) Normalized ensemble MSD", xlabel=r"$t$", ylabel=r"$\langle x^2(t)\rangle/\langle x^2(T/2)\rangle$")
    axes[0].legend(frameon=False)
    for name in ("CTRW", "fBm", "SBM", "DD"):
        lags = np.asarray(processes[name]["lags"])
        samples = np.asarray(processes[name]["sample_tamsd"])
        mean_ta = np.asarray(processes[name]["mean_tamsd"])
        norm = mean_ta[-1]
        for sample in samples[:12]: axes[1].loglog(lags, sample / norm, color=colors[name], alpha=0.08, lw=0.5)
        axes[1].loglog(lags, mean_ta / norm, color=colors[name], lw=1.5, label=name)
    axes[1].set(title="(b) Per-trajectory TAMSD", xlabel=r"$\Delta$", ylabel=r"$\overline{\delta^2}(\Delta)$")
    axes[1].legend(frameon=False)
    names = ["CTRW","fBm","SBM","DD"]; x = np.arange(4)
    axes[2].bar(x, [processes[n]["ergodicity_breaking"] for n in names], yerr=[processes[n]["mcse"]["ergodicity_breaking"] for n in names], capsize=2, color=[colors[n] for n in names])
    axes[2].set(title="(c) Ergodicity breaking", ylabel="EB", xticks=x, xticklabels=names)
    axes[3].bar(x, [processes[n]["kurtosis"] for n in names], yerr=[processes[n]["mcse"]["kurtosis"] for n in names], capsize=2, color=[colors[n] for n in names])
    axes[3].axhline(3, ls="--", lw=0.8, color="black"); axes[3].set(title="(d) Displacement kurtosis", ylabel="kurtosis", xticks=x, xticklabels=names)
    axes[4].bar(x, [processes[n]["ageing_ratio"] for n in names], yerr=[processes[n]["mcse"]["ageing_ratio"] for n in names], capsize=2, color=[colors[n] for n in names])
    axes[4].axhline(1, ls="--", lw=0.8, color="black"); axes[4].set(title="(e) Ageing ratio", xticks=x, xticklabels=names)
    for ax in axes: ax.tick_params(direction="in", top=True, right=True)
    fig.tight_layout(); fig.savefig(FIG / "fig03_degeneracy.pdf", bbox_inches="tight"); plt.close(fig)


def figure_signature_matrix() -> None:
    rows = ["EAMSD exponent", "TAMSD exponent", "Long-time EB", "Ageing", "Gaussian displacement", "Stationary increments"]
    cols = ["CTRW", "fBm", "SBM", "Diffusing diffusivity"]
    cells = [
        [r"$\alpha$", r"$\alpha$", r"$\alpha$", "1"],
        ["1", r"$\alpha$", "1", "1"],
        ["> 0", "0", r"$\to 0$", r"$\to 0$"],
        ["yes", "no", "yes", "no"],
        ["no", "yes", "yes", "no (finite lag)"],
        ["no", "yes", "no", "yes"],
    ]
    save_json("signature_matrix.json", {"rows": rows, "columns": cols, "entries": cells, "note": "Qualitative asymptotic/finite-window signatures; not classifier scores."})
    fig, ax = plt.subplots(figsize=(8.5, 4.1)); ax.axis("off")
    table = ax.table(cellText=cells, rowLabels=rows, colLabels=cols, cellLoc="center", rowLoc="right", loc="center", colWidths=[0.18,0.18,0.18,0.25])
    table.auto_set_font_size(False); table.set_fontsize(8.2); table.scale(1, 1.55)
    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0.6)
        if r == 0: cell.set_facecolor("#dce4ef"); cell.set_text_props(weight="bold")
        elif c == -1: cell.set_facecolor("#f2f4f7")
        else: cell.set_facecolor("#eef4f8" if (r+c) % 2 else "#f8fafb")
    ax.set_title("Complementary signatures: no single diagnostic identifies all mechanisms", fontsize=11, pad=12)
    ax.text(0.0, 0.01, "Qualitative guide; experimental thresholds depend on record length and noise.", transform=ax.transAxes, fontsize=7.5, style="italic", color="#657080")
    fig.savefig(FIG / "fig04_discriminant.pdf", bbox_inches="tight"); plt.close(fig)


def figure_identifiability(data: dict) -> None:
    # 2 x 2 panels sized for a full-width journal figure (about 18 cm).
    fig, grid = plt.subplots(2, 2, figsize=(7.2, 5.6))
    axes = grid.ravel()
    lengths = np.asarray(data["lengths"])
    colors = {"0.0":"#0072B2", "0.05":"#E69F00", "0.2":"#D55E00"}
    for noise, values in data["noise_summary"].items():
        mean = np.asarray(values["mean"]); sd = np.asarray(values["sd"])
        axes[0].errorbar(lengths, mean, yerr=sd, marker="o", ms=3, lw=1, capsize=2, label=rf"$\sigma={noise}$", color=colors[noise])
        axes[1].loglog(lengths, sd, marker="o", ms=3, lw=1, color=colors[noise], label=rf"$\sigma={noise}$")
    axes[0].axhline(ALPHA, ls="--", lw=0.8, color="black"); axes[0].set_xscale("log", base=2)
    axes[0].set(title="(a) Finite-record estimates", xlabel="trajectory length $T$", ylabel=r"$\hat{\alpha}$")
    axes[0].legend(frameon=False)
    axes[1].set(title="(b) Sampling precision", xlabel="$T$", ylabel=r"sd$(\hat{\alpha})$")
    surf = data["surface"]; a = np.asarray(surf["alpha_grid"]); d = np.asarray(surf["amplitude_grid"]); z = np.asarray(surf["delta_weighted_misfit"])
    cf = axes[2].contourf(a, d, np.minimum(z, 18), levels=np.linspace(0,18,13), cmap="viridis")
    axes[2].contour(a, d, z, levels=[2.0, 8.0], colors="white", linewidths=1.0)
    axes[2].set(title=r"(c) Misfit geometry, pivot coordinates", xlabel=r"$\alpha$", ylabel=r"$\log a_{\star}$")
    fig.colorbar(cf, ax=axes[2], fraction=0.046, pad=0.03, label=r"$Q(\alpha,\log a_{\star})-Q_{\min}$")
    miss = data["misspecification"]
    bins = np.linspace(-0.05, 1.55, 35)
    axes[3].hist(miss["fbm_samples"], bins=bins, alpha=0.75, label="fBm", color="#E69F00")
    axes[3].hist(miss["ctrw_samples"], bins=bins, alpha=0.70, label="CTRW", color="#0072B2")
    axes[3].axvline(ALPHA, ls="--", lw=0.9, color="black", label=r"ensemble $\alpha$")
    axes[3].set(title="(d) Estimand depends on model", xlabel=r"TAMSD slope $\hat{\alpha}$", ylabel="count")
    axes[3].legend(frameon=False)
    for ax in axes: ax.tick_params(direction="in", top=True, right=True)
    fig.tight_layout(); fig.savefig(FIG / "fig05_identifiability.pdf", bbox_inches="tight"); plt.close(fig)


def figure_protocol() -> None:
    questions = [
        ("A1", "Dimensions and scaling\nconsistent?", "Repair units or redefine\nanomalous coefficients"),
        ("A2", "Kernel, inverse and limits\nexplicitly defined?", "Narrow the operator label;\nstate missing properties"),
        ("A3", "Prehistory and initialization\nphysically specified?", "Treat preparation as part\nof the model"),
        ("A4", "Conservation, positivity and\nstochastic realization checked?", "Restrict parameters or\nrevise the flux model"),
        ("A5", "Applicable thermodynamic /\nresponse constraints satisfied?", "No admissible-relaxation or\nequilibrium reading"),
        ("A6", "Kernel parameters identifiable\nand alternatives tested?", "Report phenomenology only;\nwithhold mechanism claim"),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 7.2)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    # Same bold size as the closing box: at 9 pt the title ran past its box.
    box(ax, 0.15, 0.925, 0.43, 0.06, "Model claims a memory mechanism", face="#dce4ef", bold=True, size=8)
    y = 0.81
    for i, (tag, question, consequence) in enumerate(questions):
        ax.text(0.08, y+0.035, tag, ha="center", va="center", weight="bold", color="#526074")
        box(ax, 0.12, y, 0.46, 0.085, question, size=8)
        box(ax, 0.66, y, 0.31, 0.085, consequence, face="#fff0ef", edge="#c73b2e", size=7.5)
        ax.annotate("", xy=(0.66,y+0.043), xytext=(0.58,y+0.043), arrowprops=dict(arrowstyle="-|>", color="#c73b2e", lw=0.8))
        ax.text(0.615,y+0.054,"no",color="#c73b2e",fontsize=7,ha="center")
        if i < len(questions)-1:
            ax.annotate("", xy=(0.35,y-0.025), xytext=(0.35,y), arrowprops=dict(arrowstyle="-|>", color="#16834a", lw=0.8))
            ax.text(0.375,y-0.017,"yes",color="#16834a",fontsize=7)
        y -= 0.13
    box(ax, 0.15, 0.015, 0.43, 0.07, "Supported within the stated scope:\nmechanism claim may be tested", face="#e8f5ee", edge="#16834a", bold=True, size=8)
    ax.annotate("", xy=(0.35,0.085), xytext=(0.35,0.105), arrowprops=dict(arrowstyle="-|>", color="#16834a", lw=0.8))
    fig.savefig(FIG / "fig06_protocol.pdf", bbox_inches="tight"); plt.close(fig)
