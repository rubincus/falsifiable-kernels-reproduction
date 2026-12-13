"""Q1 (degeneracy) and Q2 (identifiability) of the viscoelastic case study.

    python scripts/run_viscoelastic_synthetic.py            # full grid
    python scripts/run_viscoelastic_synthetic.py --quick    # smoke-test sizes

Writes ``results/viscoelastic_degeneracy.json``,
``results/viscoelastic_identifiability.json`` and the generated macros in
``paper/sections/numbers_viscoelastic.tex``.  The full grid takes tens of
minutes, almost all of it in the free-position spectrum fits.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, save_json, write_macros  # noqa: E402
from mkoif.paths import RESULTS, ensure_output_dirs  # noqa: E402
from mkoif.viscoelastic import degeneracy, identifiability  # noqa: E402


def macros(
    deg: dict,
    ident: dict,
    power: dict | None = None,
    operator: dict | None = None,
    spacing: dict | None = None,
    multistart: dict | None = None,
) -> dict[str, str]:
    """The numbers the case-study section quotes, as LaTeX macros."""
    protocol = deg["protocol"]
    reference_alpha = "0.60" if "0.60" in ident["by_alpha"] else next(iter(ident["by_alpha"]))
    reference = ident["by_alpha"][reference_alpha]
    cells = reference["cells"]
    narrow, wide = cells[0], cells[-1]
    springpot_key = f"springpot_alpha_{reference_alpha}"

    out: dict[str, str] = {
        "VeAlphaRef": reference_alpha,
        "VeNoisePercent": f"{100 * protocol['rel_sigma']:.0f}",
        "VePtsPerDecade": str(protocol["points_per_decade"]),
        "VeOmegaRef": f"{protocol['omega_ref_rad_s']:.0f}",
        "VeLevelPercent": f"{100 * protocol['level']:.0f}",
        "VeNRepFixed": str(protocol["n_replicates_fixed_tau"]),
        "VeNRepFree": str(protocol["n_replicates_free_tau"]),
        "VeBandNarrow": f"{narrow['bandwidth_decades']:.0f}",
        "VeBandWide": f"{wide['bandwidth_decades']:.0f}",
        "VeSdNarrow": f"{narrow['alpha_sd']:.5f}",
        "VeSdWide": f"{wide['alpha_sd']:.5f}",
        "VeSdRatio": f"{reference['sd_ratio_narrow_to_wide']:.1f}",
        "VeSdExponent": f"{reference['sd_bandwidth_exponent']:.2f}",
        "VeCorrPivot": f"{narrow['empirical_correlation_pivot']:+.3f}",
        "VeCorrConventional": f"{narrow['empirical_correlation_conventional']:+.3f}",
        "VeCorrPivotWide": f"{wide['empirical_correlation_pivot']:+.3f}",
        "VeCorrConventionalWide": f"{wide['empirical_correlation_conventional']:+.3f}",
        "VeSdHonesty": f"{narrow['sd_ratio_reported_to_empirical']:.2f}",
        "VeNRepIdent": str(ident["protocol"]["n_replicates"]),
    }

    words = {2: "Two", 3: "Three", 4: "Four", 5: "Five"}
    beyond = r"$>$" + f"{protocol['bands_decades'][-1]:.0f}"
    for mode in ("fixed", "free"):
        block = deg["rollup"].get(f"{springpot_key}|{mode}")
        if not block:
            continue
        name = mode.capitalize()
        for k in protocol["k_modes"]:
            entry = block[str(k)]
            value = entry["min_band_reject_90pct"]
            crossing = entry.get("crossing_band_reject_90pct")
            out[f"VeQoneMinBand{name}K{words.get(k, k)}"] = (
                f"{value:.1f}" if value is not None else beyond
            )
            out[f"VeQoneCross{name}K{words.get(k, k)}"] = (
                f"{crossing:.2f}" if crossing is not None else beyond
            )
        out[f"VeQoneSpringpotKept{name}"] = f"{min(block['springpot_retained_by_band']):.3f}"
        out[f"VeQoneSpringpotKeptMean{name}"] = (
            f"{sum(block['springpot_retained_by_band']) / len(block['springpot_retained_by_band']):.3f}"
        )

    # The interpolated crossing barely moves across exponents or across the two
    # kinds of power-law-like truth; that spread is the claim worth quoting.
    for k in protocol["k_modes"]:
        crossings = [
            deg["rollup"][key][str(k)]["crossing_band_reject_90pct"]
            for key in deg["rollup"]
            if key.endswith("|free")
            and deg["rollup"][key][str(k)].get("crossing_band_reject_90pct") is not None
        ]
        if crossings:
            out[f"VeQoneCrossAllK{words.get(k, k)}Lo"] = f"{min(crossings):.2f}"
            out[f"VeQoneCrossAllK{words.get(k, k)}Hi"] = f"{max(crossings):.2f}"

    binder = deg["rollup"].get("2s2p1d_binder|free")
    if binder:
        kept = binder["springpot_retained_by_band"]
        bands = protocol["bands_decades"]
        rejected = [band for band, keep in zip(bands, kept) if keep < 0.1]
        out["VeQoneBinderSpringpotKeptNarrow"] = f"{kept[0]:.3f}"
        out["VeQoneBinderSpringpotKeptWide"] = f"{kept[-1]:.3f}"
        out["VeQoneBinderRejectBand"] = f"{rejected[0]:.1f}" if rejected else "none"

    windows = ident["sliding_window"]
    out["VeWindowDecades"] = f"{windows['springpot']['window_decades']:.0f}"
    out["VeDriftSpringpot"] = f"{windows['springpot']['alpha_drift_high_minus_low']:+.3f}"
    out["VeDriftSpringpotSd"] = f"{windows['springpot']['drift_in_sd_units']:+.1f}"
    out["VeDriftBinder"] = f"{windows['2s2p1d_binder']['alpha_drift_high_minus_low']:+.3f}"
    out["VeDriftBinderSd"] = f"{windows['2s2p1d_binder']['drift_in_sd_units']:+.0f}"

    comparison = ident.get("trajectory_comparison")
    if comparison:
        out["VeTamsdLength"] = str(comparison["trajectory_length"])
        out["VeTamsdSd"] = f"{comparison['trajectory_sd_alpha']:.3f}"
        out["VeSpectroscopyGain"] = f"{comparison['trajectory_sd_alpha'] / narrow['alpha_sd']:.0f}"

    if power:
        requirement = power["largest_usable_rel_sigma_by_band"]
        words = {"1.0": "OneDecade", "2.0": "TwoDecades", "3.0": "ThreeDecades"}
        for key, value in requirement.items():
            name = words.get(key)
            if name is None:
                continue
            out[f"VeNoiseLimit{name}"] = (
                f"{100 * value:.0f}" if value is not None
                else f"$<${100 * min(power['protocol']['noise_levels']):.0f}"
            )
        for row in power["rows"]:
            key = f"{row['bandwidth_decades']:.1f}"
            if key in words and row["rel_sigma"] == power["protocol"]["noise_levels"][0]:
                out[f"VeMisfit{words[key]}"] = f"{100 * row['systematic_misfit_fraction']:.1f}"
        out["VeNoisePowerTarget"] = f"{100 * power['protocol']['power_target']:.0f}"
        out["VeNoisePowerNRep"] = str(power["protocol"]["n_replicates"])
        levels = sorted(power["protocol"]["noise_levels"])
        # The grid ceiling: a limit equal to it means "every level tested".
        out["VeNoiseMaxTested"] = f"{100 * levels[-1]:.0f}"
        # Over one decade, the first tested error above the usable limit and the
        # power left there, so the text can say where power is lost.
        limit_one = requirement.get("1.0")
        above = [level for level in levels if limit_one is not None and level > limit_one]
        if above:
            row = next(
                row
                for row in power["rows"]
                if row["bandwidth_decades"] == 1.0 and row["rel_sigma"] == above[0]
            )
            out["VeNoiseNextOneDecade"] = f"{100 * above[0]:.0f}"
            out["VeNoisePowerNextOneDecade"] = f"{100 * (1.0 - row['springpot_retained_fraction']):.0f}"

    if operator:
        truth = operator["truth_parameters"]
        out["VeBinderK"] = f"{truth['k']:.2f}"
        out["VeBinderH"] = f"{truth['h']:.2f}"
        out["VeBinderDelta"] = f"{truth['delta']:.2f}"
        out["VeBinderBeta"] = f"{truth['beta']:.1f}"
        magnitude = operator["channels"]["magnitude_only"]
        complex_channel = operator["channels"]["complex_modulus"]
        out["VeOpCondMagnitude"] = _exponent_macro(magnitude["condition_number"])
        out["VeOpCondComplex"] = _exponent_macro(complex_channel["condition_number"])
        out["VeOpCondRatio"] = _exponent_macro(operator["condition_number_ratio"])
        out["VeOpOpenMagnitude"] = str(magnitude["n_parameters_not_closed"])
        out["VeOpOpenComplex"] = str(complex_channel["n_parameters_not_closed"])
        out["VeOpSoftMagnitude"] = f"{magnitude['softest_eigenvalue']:.2f}"
        out["VeOpSoftComplex"] = f"{complex_channel['softest_eigenvalue']:.2f}"
        out["VeOpSoftRatio"] = (
            f"{complex_channel['softest_eigenvalue'] / magnitude['softest_eigenvalue']:.0f}"
        )
        direction = magnitude["softest_direction"]
        for name, key in (
            ("VeOpDirTau", "log_tau"),
            ("VeOpDirGlassy", "log_g_glassy"),
            ("VeOpDirDelta", "log_delta"),
            ("VeOpDirBeta", "log_beta"),
        ):
            out[name] = f"{direction[key]:+.2f}"
        # First-order change of log eta_0 = log(G_g beta tau) per unit step along
        # the soft direction (G_e = 0): the sum of three unrounded components.
        out["VeOpDirViscositySum"] = (
            f"{direction['log_tau'] + direction['log_beta'] + direction['log_g_glassy']:+.3f}"
        )

        out["VeOpNRep"] = str(operator["protocol"]["n_replicates"])
        out["VeOpDecades"] = f"{operator['protocol']['decades']:.0f}"
        for tag, channel in (("Magnitude", magnitude), ("Complex", complex_channel)):
            tau = channel["recovered_spread"]["log10_tau"]
            out[f"VeOpTauSd{tag}"] = f"{tau['sd']:.2f}"
            out[f"VeOpTauRange{tag}"] = f"{tau['p95'] - tau['p05']:.1f}"
            out[f"VeOpTauBias{tag}"] = (
                f"{tau['median'] - operator['truth_parameters']['reference_log10_tau']:+.2f}"
            )
            out[f"VeOpKSd{tag}"] = f"{channel['recovered_spread']['k']['sd']:.3f}"
        out["VeOpTauSdRatio"] = f"{operator['sd_ratio_log10_tau']:.1f}"
        out["VeOpKSdRatio"] = (
            f"{magnitude['recovered_spread']['k']['sd'] / complex_channel['recovered_spread']['k']['sd']:.1f}"
        )
        # How much adding the phase tightens every parameter other than tau.
        factors = [
            magnitude["recovered_spread"][name]["sd"] / complex_channel["recovered_spread"][name]["sd"]
            for name in magnitude["recovered_spread"]
            if name != "log10_tau"
        ]
        out["VeOpTightenMin"] = f"{min(factors):.1f}"
        out["VeOpTightenMax"] = f"{max(factors):.0f}"

    if spacing:
        words = {"0.01": "One", "0.02": "Two", "0.05": "Five", "0.10": "Ten"}
        for key, entry in spacing["by_noise"].items():
            name = words.get(key)
            if name is None:
                continue
            out[f"VeSpacingAt{name}Percent"] = f"{entry['mean_spacing_decades']:.2f}"
            out[f"VeSpacingRange{name}Percent"] = (
                f"{entry['min_spacing_decades']:.2f}--{entry['max_spacing_decades']:.2f}"
            )
        out["VeSpacingNoiseExponent"] = f"{spacing['spacing_noise_exponent']:.2f}"
        out["VeSpacingSpread"] = f"{spacing['spacing_spread_at_fixed_noise']:.2f}"
        out["VeSpacingEdgeShare"] = f"{100 * spacing['edge_share_mean']:.0f}"
        out["VeSpacingEdgeUniform"] = f"{100 * spacing['edge_share_uniform']:.0f}"
        out["VeSpacingNCells"] = str(len(spacing["rows"]))
        overhangs = [row["overhang_decades"] for row in spacing["rows"]]
        out["VeSpacingOverhang"] = f"{sum(overhangs) / len(overhangs):.2f}" if overhangs else "0"

    if multistart:
        out["VeMultiCells"] = str(multistart["n_cells"])
        out["VeMultiImproved"] = str(multistart["n_improved"])
        out["VeMultiStartsFew"] = str(multistart["protocol"]["n_starts_few"])
        out["VeMultiStartsMany"] = str(multistart["protocol"]["n_starts_many"])
        out["VeMultiWorstGain"] = f"{100 * multistart['worst_relative_gain']:.2f}"
        out["VeMultiDenseModes"] = str(multistart["protocol"]["dense_grid_modes"])
        protocol = multistart["protocol"]
        truths = protocol.get("truths") or sorted({row["truth"] for row in multistart["rows"]})
        out["VeMultiTruths"] = str(len(truths))
        out["VeMultiKLow"] = str(min(protocol["k_modes"]))
        out["VeMultiKHigh"] = str(max(protocol["k_modes"]))
        bands = [f"{band:g}" for band in protocol["bands_decades"]]
        out["VeMultiBandList"] = ", ".join(bands[:-1]) + " and " + bands[-1]
    return out


def _exponent_macro(value: float) -> str:
    """Render a large number as ``10^{n}`` for the text."""
    if not math.isfinite(value) or value <= 0:
        return r"\infty"
    return f"10^{{{math.log10(value):.0f}}}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="small grid for smoke tests")
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--skip-degeneracy", action="store_true")
    parser.add_argument("--skip-identifiability", action="store_true")
    parser.add_argument("--skip-noise-power", action="store_true")
    parser.add_argument("--skip-operator", action="store_true")
    parser.add_argument("--skip-spacing", action="store_true")
    parser.add_argument("--skip-multistart", action="store_true")
    args = parser.parse_args()

    ensure_output_dirs()
    if args.quick:
        degeneracy_kwargs = dict(
            bands=(1.0, 2.0, 3.0),
            modes=(2, 5),
            alphas=(0.6,),
            n_replicates_fixed=40,
            n_replicates_free=20,
        )
        identifiability_kwargs = dict(bands=(1.0, 2.0, 3.0), alphas=(0.6,), n_replicates=60)
    else:
        degeneracy_kwargs = {}
        identifiability_kwargs = {}

    if not args.skip_degeneracy:
        print("Q1: bandwidth needed to reject a k-mode discrete spectrum", flush=True)
        deg = degeneracy.run_study(seed=args.seed, **degeneracy_kwargs)
        deg["environment"] = environment_record(seed=args.seed, quick=args.quick)
        save_json("viscoelastic_degeneracy.json", deg)
    else:
        deg = json_or_die("viscoelastic_degeneracy.json")

    trajectory = None
    trajectory_path = RESULTS / "identifiability.json"
    if trajectory_path.exists():
        import json

        trajectory = identifiability.trajectory_comparison(
            json.loads(trajectory_path.read_text(encoding="utf-8"))
        )

    if not args.skip_identifiability:
        print("Q2: sd(alpha) versus bandwidth, in pivot coordinates", flush=True)
        ident = identifiability.run_study(
            seed=args.seed, trajectory_reference=trajectory, **identifiability_kwargs
        )
        ident["environment"] = environment_record(seed=args.seed, quick=args.quick)
        save_json("viscoelastic_identifiability.json", ident)
    else:
        ident = json_or_die("viscoelastic_identifiability.json")

    if not args.skip_noise_power:
        print("Measurement quality needed for the operator test to have power", flush=True)
        power = degeneracy.noise_power_study(
            seed=args.seed, **({"n_replicates": 60} if args.quick else {})
        )
        power["environment"] = environment_record(seed=args.seed, quick=args.quick)
        save_json("viscoelastic_operator_power.json", power)
    else:
        power = json_or_die("viscoelastic_operator_power.json")

    if not args.skip_multistart:
        print("Is the free-position search finding the global optimum?", flush=True)
        multistart = degeneracy.multistart_verification(
            seed=args.seed, **({"bands": (1.5, 3.0), "modes": (3, 5)} if args.quick else {})
        )
        multistart["environment"] = environment_record(seed=args.seed, quick=args.quick)
        save_json("viscoelastic_multistart.json", multistart)
        print(
            f"  {multistart['n_improved']}/{multistart['n_cells']} cells improved; "
            f"worst gain {100 * multistart['worst_relative_gain']:+.2f} %",
            flush=True,
        )
    else:
        multistart = json_or_die("viscoelastic_multistart.json")

    if not args.skip_spacing:
        print("Why the Q1 thresholds do not depend on the material", flush=True)
        spacing = degeneracy.mode_spacing_study(
            seed=args.seed,
            **({"noise_levels": (0.02, 0.10), "modes": (3, 5)} if args.quick else {}),
        )
        spacing["environment"] = environment_record(seed=args.seed, quick=args.quick)
        save_json("viscoelastic_mode_spacing.json", spacing)
    else:
        spacing = json_or_die("viscoelastic_mode_spacing.json")

    if not args.skip_operator:
        print("Is 2S2P1D identifiable from the magnitude channel alone?", flush=True)
        operator = identifiability.operator_identifiability_study(seed=args.seed)
        operator["environment"] = environment_record(seed=args.seed, quick=args.quick)
        save_json("viscoelastic_operator_identifiability.json", operator)
        for name, block in operator["channels"].items():
            print(
                f"  {name:16s} condition number {block['condition_number']:.2e}, "
                f"{block['n_parameters_not_closed']} of 6 profiles do not close",
                flush=True,
            )
    else:
        operator = json_or_die("viscoelastic_operator_identifiability.json")

    path = write_macros(
        "numbers_viscoelastic.tex",
        macros(deg, ident, power, operator, spacing, multistart),
        "scripts/run_viscoelastic_synthetic.py",
    )
    print(f"wrote {path.relative_to(path.parents[2])}")
    return 0


def json_or_die(name: str) -> dict:
    import json

    path = RESULTS / name
    if not path.exists():
        raise SystemExit(f"{name} not found; run without the corresponding --skip flag first")
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
