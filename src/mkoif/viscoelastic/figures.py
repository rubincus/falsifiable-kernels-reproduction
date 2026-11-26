"""The two case-study figures, drawn from the JSON results only.

Nothing is recomputed here that a study did not already record, except the
smooth model curves used as visual guides.  If a panel disagrees with the text,
one of the two is stale and re-running the study fixes both.
"""

from __future__ import annotations

import numpy as np

from ..paths import FIGURES
from ..style import COLORS, plt, setup_style
from .data import CreepCurve, IsothermSet, MasterCurve
from .falsifiers import local_log_slope
from .fitting import fit_magnitude_power_law, fit_springpot, fit_two_s2p1d

MODE_COLORS = {2: "#1b3a6b", 3: "#c1121f", 4: "#16834a", 5: "#e08a00"}


def _panel_label(ax, text: str) -> None:
    ax.text(
        -0.16,
        1.06,
        text,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def figure_identifiability(
    degeneracy: dict,
    identifiability: dict,
    curve: MasterCurve,
    filename: str = "fig07_viscoelastic_identifiability.pdf",
) -> str:
    """Master curve, Q1 rejection curves, Q2 precision, window drift."""
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))

    # (a) the measured object.
    ax = axes[0, 0]
    ax.loglog(curve.omega, curve.magnitude, "o", ms=2.6, color=COLORS["truth"], label=r"$|G^*|$ data")
    springpot = fit_springpot(curve).model
    ax.loglog(
        curve.omega,
        springpot.magnitude(curve.omega),
        "--",
        lw=1.0,
        color=COLORS["model"],
        label=rf"springpot $\alpha={springpot.alpha:.3f}$",
    )
    two = fit_two_s2p1d(curve, rng=np.random.default_rng(0)).model
    ax.loglog(curve.omega, two.magnitude(curve.omega), "-", lw=1.0, color=COLORS["alt"], label="2S2P1D")
    ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
    ax.set_ylabel(r"$|G^*|$ (Pa)")
    # The rising modulus and the falling phase angle (twin axis) cross the
    # whole panel, so no corner is free: the legend sits above the axes.
    ax.legend(
        frameon=False,
        fontsize=7,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=0.9,
        borderaxespad=0.1,
    )
    twin = ax.twinx()
    twin.semilogx(curve.omega, curve.delta_deg, ".", ms=2.0, color=COLORS["grey"])
    twin.set_ylabel(r"$\delta$ (deg)", color=COLORS["grey"])
    twin.tick_params(axis="y", colors=COLORS["grey"])
    twin.set_ylim(0, 90)
    ax.set_title("Master curve and two fractional operators", fontsize=9, pad=17)
    _panel_label(ax, "(a)")

    # (b) Q1: rejection versus bandwidth.
    ax = axes[0, 1]
    bands = degeneracy["protocol"]["bands_decades"]
    available = {name.split("|")[0] for name in degeneracy["rollup"]}
    alpha_key = (
        "springpot_alpha_0.60"
        if "springpot_alpha_0.60" in available
        else f"springpot_alpha_{degeneracy['protocol']['alphas'][0]:.2f}"
    )
    for mode, style in (("fixed", "--"), ("free", "-")):
        block = degeneracy["rollup"].get(f"{alpha_key}|{mode}")
        if not block:
            continue
        for k in degeneracy["protocol"]["k_modes"]:
            ax.plot(
                bands,
                block[str(k)]["rejection_fraction_by_band"],
                style,
                color=MODE_COLORS.get(k, COLORS["grey"]),
                lw=1.1,
                marker="o" if mode == "free" else None,
                ms=2.5,
                label=f"$k={k}$" if mode == "free" else None,
            )
    ax.axhline(0.9, color=COLORS["grey"], lw=0.6, ls=":")
    ax.set_xlabel("measured bandwidth $B$ (decades)")
    ax.set_ylabel("rejection fraction")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, ncol=2, fontsize=7, loc="lower right")
    ax.set_title("Rejecting a $k$-mode spectrum\n(solid: free $\\tau$; dashed: fixed $\\tau$)", fontsize=9)
    _panel_label(ax, "(b)")

    # (c) Q2: precision versus bandwidth.
    ax = axes[1, 0]
    for index, (alpha, block) in enumerate(sorted(identifiability["by_alpha"].items())):
        widths = [cell["bandwidth_decades"] for cell in block["cells"]]
        ax.loglog(
            widths,
            block["sd_by_band"],
            "o-",
            ms=2.6,
            lw=1.0,
            color=list(MODE_COLORS.values())[index % 4],
            label=rf"$\alpha={alpha}$ ($B^{{{block['sd_bandwidth_exponent']:.2f}}}$)",
        )
    comparison = identifiability.get("trajectory_comparison")
    if comparison:
        ax.axhline(comparison["trajectory_sd_alpha"], color=COLORS["model"], lw=1.0, ls="--")
        ax.text(
            widths[-1],
            comparison["trajectory_sd_alpha"] * 0.72,
            f"single trajectory, $T={comparison['trajectory_length']}$",
            fontsize=7,
            color=COLORS["model"],
            ha="right",
        )
    ax.set_xlabel("measured bandwidth $B$ (decades)")
    ax.set_ylabel(r"sd($\hat\alpha$)")
    # Plain decade labels: a log axis auto-ticked over one decade of B prints
    # "2 x 10^0", which is unreadable for a quantity measured in decades.
    ax.set_xticks(widths)
    ax.set_xticklabels([f"{value:g}" for value in widths])
    ax.minorticks_off()
    # Between the curves and the single-trajectory reference the panel is
    # empty; the lower left corner is where the curves start.
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.6))
    ax.set_title("Identifiability is a design property", fontsize=9)
    _panel_label(ax, "(c)")

    # (d) sliding-window exponent.
    ax = axes[1, 1]
    for name, colour, label in (
        ("springpot", COLORS["truth"], "springpot"),
        ("2s2p1d_binder", COLORS["alt"], "2S2P1D binder"),
    ):
        window = identifiability["sliding_window"][name]
        centres = window["omega_centres_rad_s"]
        values = np.array(window["alpha_by_window"])
        errors = np.array(window["sd_alpha_by_window"])
        ax.errorbar(centres, values, yerr=10 * errors, fmt="o-", ms=2.6, lw=1.0, color=colour, label=label)
    ax.set_xscale("log")
    ax.set_xlabel(r"window centre $\omega_c$ (rad s$^{-1}$)")
    ax.set_ylabel(r"apparent $\hat\alpha$")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(
        f"Apparent exponent over a "
        f"{identifiability['sliding_window']['springpot']['window_decades']:.0f}-decade window\n"
        r"(error bars $\times 10$)",
        fontsize=9,
    )
    _panel_label(ax, "(d)")

    fig.tight_layout()
    path = FIGURES / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def figure_falsifiers(
    pipeline: dict,
    curve: MasterCurve,
    creep: CreepCurve,
    isotherms_simple: IsothermSet,
    isotherms_complex: IsothermSet,
    control_curve: MasterCurve,
    filename: str = "fig08_viscoelastic_falsifiers.pdf",
) -> str:
    """The three falsifiers plus the A5 detection curve."""
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))

    # (a) phase prediction from the magnitude channel alone.
    ax = axes[0, 0]
    ax.semilogx(curve.omega, curve.delta_deg, "o", ms=2.6, color=COLORS["truth"], label="measured $\\delta$")
    magnitude_fit = fit_magnitude_power_law(curve)
    ax.semilogx(
        curve.omega,
        np.full(curve.size, 90.0 * magnitude_fit.alpha),
        "--",
        lw=1.1,
        color=COLORS["model"],
        label="springpot prediction",
    )
    two = fit_two_s2p1d(curve, magnitude_only=True, rng=np.random.default_rng(0)).model
    ax.semilogx(curve.omega, two.phase_deg(curve.omega), "-", lw=1.1, color=COLORS["alt"], label="2S2P1D prediction")
    ax.semilogx(
        curve.omega,
        90.0 * local_log_slope(curve),
        ":",
        lw=1.0,
        color=COLORS["grey"],
        label="Booij–Thoone (local)",
    )
    ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
    ax.set_ylabel(r"$\delta$ (deg)")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_title("Falsifier 1: phase from magnitude only", fontsize=9)
    _panel_label(ax, "(a)")

    # (b) creep predicted from the oscillatory fit.
    ax = axes[0, 1]
    ax.loglog(creep.t, creep.compliance, "o", ms=2.6, color=COLORS["truth"], label="measured $J(t)$")
    springpot = fit_springpot(curve).model
    ax.loglog(creep.t, springpot.creep(creep.t), "--", lw=1.1, color=COLORS["model"], label="springpot")
    from .spectra import dense_prony

    two_full = fit_two_s2p1d(curve, rng=np.random.default_rng(0)).model
    prony, _ = dense_prony(two_full, curve.omega[0], curve.omega[-1], modes_per_decade=6.0, pad_decades=5.0)
    ax.loglog(creep.t, prony.creep(creep.t), "-", lw=1.1, color=COLORS["alt"], label="2S2P1D")
    ax.set_xlabel(r"$t$ (s)")
    ax.set_ylabel(r"$J(t)$ (Pa$^{-1}$)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title("Falsifier 2: creep from an oscillatory fit", fontsize=9)
    _panel_label(ax, "(b)")

    # (c) van Gurp-Palmen collapse.
    ax = axes[1, 0]
    for isotherms, colour, label in (
        (isotherms_simple, COLORS["truth"], "unmodified"),
        (isotherms_complex, COLORS["model"], "polymer-modified"),
    ):
        for index, sub in enumerate(isotherms.curves):
            ax.semilogx(
                sub.magnitude,
                sub.delta_deg,
                "o",
                ms=2.0,
                color=colour,
                alpha=0.75,
                label=label if index == 0 else None,
            )
    ax.set_xlabel(r"$|G^*|$ (Pa)")
    ax.set_ylabel(r"$\delta$ (deg)")
    # Both binders sit at 90 deg below 10^4 Pa; the lower left is empty.
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.set_title("Falsifier 3: van Gurp–Palmen (no shift factors)", fontsize=9)
    _panel_label(ax, "(c)")

    # (d) A5 detection versus instrument artefact size: the power of the two
    # calibrated detectors against the declared false-alarm level, and the
    # artefact sizes at which the raw curve already fails the passivity
    # sign checks (no calibration needed).
    ax = axes[1, 1]
    sweep = pipeline["instrument_inertia_sweep"]
    rows = sweep["rows"]
    level = sweep["calibration"]["false_positive_rate"]
    fractions = [100 * row["inertia_fraction_at_max_frequency"] for row in rows]
    negative_power = [100 * row["negative_weight_power"] for row in rows]
    monotone_power = [100 * row["monotonicity_power"] for row in rows]
    ax.plot(
        fractions, negative_power, "o-", ms=3.0, lw=1.1, color=COLORS["truth"],
        label="negative-weight detector (calibrated)",
    )
    ax.plot(
        fractions, monotone_power, "s-", ms=3.0, lw=1.1, color=COLORS["model"],
        label="complete monotonicity (calibrated)",
    )
    ax.axhline(
        100 * level, color=COLORS["grey"], lw=0.8, ls="--", zorder=1,
        label=f"declared level ({100 * level:g}%)",
    )
    failed = [(x, y) for row, x, y in zip(rows, fractions, negative_power) if not row["passive"]]
    if failed:
        ax.plot(
            [x for x, _ in failed], [y for _, y in failed], "^", ms=7.5, mfc="none", mew=1.1,
            color=COLORS["warn"], clip_on=False, label="sign checks fail",
        )
    ax.set_xlabel(r"instrument inertia, % of $|G^*|$ at $\omega_{\max}$")
    ax.set_ylabel("detection rate (%)")
    ax.set_ylim(-4, 104)
    # Below the steep rise between 5 and 10 % and above the curves at the
    # level, the lower right of the panel is empty.
    ax.legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 0.07), handlelength=1.6)
    ax.set_title("A5: a detectable, graded failure", fontsize=9)
    _panel_label(ax, "(d)")

    fig.tight_layout()
    path = FIGURES / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


OPERATOR_LABELS = {
    "springpot": "springpot",
    "havriliak_negami": "Havriliak–Negami",
    "huet_sayegh": "Huet–Sayegh",
    "2s2p1d": "2S2P1D",
}


def figure_operators(
    discrimination: dict,
    robustness: dict,
    filename: str = "fig09_viscoelastic_operators.pdf",
) -> str:
    """Which operator distinctions a band supports, and what correlated error costs."""
    from .models import HavriliakNegami, HuetSayegh
    from .synthetic import REFERENCE_BINDER, REFERENCE_SPRINGPOT

    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    binder = REFERENCE_BINDER
    models = {
        "springpot": REFERENCE_SPRINGPOT,
        "havriliak_negami": HavriliakNegami(
            g_glassy=binder.g_glassy, alpha=0.60, beta=0.45, tau=binder.tau
        ),
        "huet_sayegh": HuetSayegh(
            g_glassy=binder.g_glassy, k=binder.k, h=binder.h, delta=binder.delta, tau=binder.tau
        ),
        "2s2p1d": binder,
    }
    colours = dict(zip(models, (COLORS["grey"], COLORS["warn"], COLORS["alt"], COLORS["truth"])))

    # (a) where the operators differ: the terminal slope.
    ax = axes[0, 0]
    omega = np.geomspace(1e-8, 1e8, 400)
    for name, model in models.items():
        # The springpot is dashed: its constant slope coincides with the
        # low-frequency limit of Havriliak-Negami and would otherwise hide.
        ax.semilogx(
            omega,
            model.local_slope(omega),
            lw=1.4 if name == "springpot" else 1.1,
            ls="--" if name == "springpot" else "-",
            color=colours[name],
            label=OPERATOR_LABELS[name],
        )
    ax.axhline(1.0, color=COLORS["model"], lw=0.7, ls=":")
    ax.text(1e-7, 1.03, "Newtonian: finite $\\eta_0$", fontsize=6.5, color=COLORS["model"])
    ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
    ax.set_ylabel(r"$\mathrm{d}\log|G^*| / \mathrm{d}\log\omega$")
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    ax.set_title("Where the operators differ", fontsize=9)
    _panel_label(ax, "(a)")

    # (b) the discrimination matrix.
    ax = axes[0, 1]
    names = discrimination["protocol"]["catalogue"]
    bands = discrimination["protocol"]["bands_decades"]
    grid = np.full((len(names), len(names)), np.nan)
    for row, truth in enumerate(names):
        for column, candidate in enumerate(names):
            if truth == candidate:
                continue
            value = discrimination["matrix"][truth][candidate]["min_band_reject"]
            grid[row, column] = value if value is not None else np.nan
    image = ax.imshow(grid, cmap="viridis_r", vmin=0, vmax=max(bands))
    for row in range(len(names)):
        for column in range(len(names)):
            if row == column:
                ax.text(column, row, "–", ha="center", va="center", fontsize=8, color=COLORS["grey"])
            elif np.isnan(grid[row, column]):
                ax.text(column, row, "n/a", ha="center", va="center", fontsize=6.5, color="0.35")
            else:
                ax.text(
                    column, row, f"{grid[row, column]:.0f}", ha="center", va="center",
                    fontsize=8, color="white" if grid[row, column] > 4 else "black",
                )
    short = ["sp", "HN", "HS", "2S"]
    ax.set_xticks(range(len(names)), short)
    ax.set_yticks(range(len(names)), short)
    ax.set_xlabel("candidate rejected")
    ax.set_ylabel("truth")
    fig.colorbar(image, ax=ax, fraction=0.046, label="decades needed")
    ax.set_title("Bandwidth to reject,\nat 90 % power", fontsize=9)
    _panel_label(ax, "(b)")

    # (c) the pair that differs only in the zero-shear viscosity.
    ax = axes[1, 0]
    for truth, candidate, style, label in (
        ("2s2p1d", "huet_sayegh", "-", "truth 2S2P1D, reject Huet–Sayegh"),
        ("huet_sayegh", "2s2p1d", "--", "truth Huet–Sayegh, reject 2S2P1D"),
        ("2s2p1d", "havriliak_negami", ":", "truth 2S2P1D, reject Havriliak–Negami"),
    ):
        ax.plot(
            bands,
            discrimination["matrix"][truth][candidate]["rejection_fraction_by_band"],
            style, marker="o", ms=2.6, lw=1.1,
            color=COLORS["truth"] if candidate == "huet_sayegh" else COLORS["alt"],
            label=label,
        )
    ax.axhline(0.9, color=COLORS["grey"], lw=0.6, ls=":")
    ax.set_xlabel("decades measured below $10^6$ rad s$^{-1}$")
    ax.set_ylabel("rejection fraction")
    # The two rejection curves rise in the middle of the band, so the legend
    # goes in a strip above the data rather than across the rises.
    ax.set_ylim(-0.03, 1.5)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.set_title("Nesting is visible in the asymmetry", fontsize=9)
    _panel_label(ax, "(c)")

    # (d) what correlated measurement error costs the calibration.
    ax = axes[1, 1]
    level = robustness["protocol"]["level"]
    for band, colour in zip(robustness["protocol"]["bands_decades"], (COLORS["grey"], COLORS["alt"], COLORS["truth"])):
        rows = [row for row in robustness["rows"] if row["bandwidth_decades"] == band]
        correlations = [row["correlation_decades"] for row in rows]
        ax.plot(
            correlations, [100 * row["springpot_false_rejection"] for row in rows],
            "o-", ms=2.6, lw=1.1, color=colour, label=f"springpot, $B={band:.0f}$",
        )
        ax.plot(
            correlations, [100 * row["k_mode_false_rejection"] for row in rows],
            "s--", ms=2.6, lw=0.9, color=colour, alpha=0.55,
        )
    # The nominal level is named in the legend: a label on the line itself
    # would sit on the curves, which all start between 1 and 2.5 %.
    ax.axhline(100 * level, color=COLORS["model"], lw=1.0, ls=":", label="nominal level")
    ax.set_xlabel("error correlation length (decades)")
    ax.set_ylabel("false rejection (%)")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    ax.set_title("Correlated error\n(solid: springpot; dashed: $k$-mode)", fontsize=9)
    _panel_label(ax, "(d)")

    fig.tight_layout()
    path = FIGURES / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


__all__ = ["figure_identifiability", "figure_falsifiers", "figure_operators"]
