"""Shared Matplotlib style for the manuscript figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

# Colour-blind-safe sequence used across both domains.
COLORS = {
    "truth": "#1b3a6b",
    "model": "#c1121f",
    "alt": "#16834a",
    "warn": "#e08a00",
    "grey": "#555555",
    "light": "#f2f4f7",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": True,
            "axes.spines.right": True,
        }
    )


__all__ = ["setup_style", "COLORS", "plt"]
