"""Run the full material protocol: A5, A6 and the falsifiers, on one material.

    python scripts/run_viscoelastic_pipeline.py                      # synthetic reference set
    python scripts/run_viscoelastic_pipeline.py --master-curve data/my_binder.csv \
        --creep data/my_creep.csv --isotherms data/my_isotherms --aged data/my_aged.csv

Writes ``results/viscoelastic_pipeline.json`` and the generated macros in
``paper/sections/numbers_viscoelastic_pipeline.tex``.  With no arguments it
analyses the synthetic reference dataset, which includes the two controls that
give the run its meaning: a pure springpot every falsifier must pass, and a
thermorheologically complex binder the superposition test must reject.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, load_json, save_json, write_macros  # noqa: E402
from mkoif.paths import SYNTHETIC_DATA, ensure_output_dirs  # noqa: E402
from mkoif.viscoelastic import synthetic as syn  # noqa: E402
from mkoif.viscoelastic.data import CreepCurve, IsothermSet, MasterCurve  # noqa: E402
from mkoif.viscoelastic.falsifiers import van_gurp_palmen_test  # noqa: E402
from mkoif.viscoelastic.sequential_mc import wilson  # noqa: E402
from mkoif.viscoelastic.pipeline import analyse_material  # noqa: E402
from mkoif.viscoelastic.spectra import (  # noqa: E402
    complete_monotonicity_report,
    default_tau_grid,
    fit_spectrum,
    passivity_report,
)

INERTIA_FRACTIONS = (0.0, 0.02, 0.05, 0.10, 0.20, 0.40)


def inertia_sweep(
    curve: MasterCurve,
    fractions=INERTIA_FRACTIONS,
    n_null: int = 500,
    n_power: int = 200,
    false_positive_rate: float = 0.01,
    power_target: float = 0.9,
    seed: int = 20260813,
) -> dict:
    """How large an instrument artefact has to be before A5 catches it.

    The unconstrained spectrum fit is the detector: negative weight has no
    thermodynamic reading, so its appearance dates the failure.  But "negative"
    is not a usable decision rule.  An unconstrained least-squares solve on a
    collinear mode grid returns tiny negative weights from rounding alone, so a
    bare ``> 0`` test fires at zero contamination -- which is what the earlier
    version of this study did, reporting an onset of 0 % that meant nothing.

    The detector is therefore calibrated.  The null distribution of the negative
    weight is estimated on ``n_null`` noise replicates of the *clean* curve, the
    threshold is its ``1 - false_positive_rate`` quantile, and the onset is the
    first artefact level detected in at least ``power_target`` of replicates.
    Complete monotonicity is calibrated the same way and for the same reason.
    Passivity needs no calibration: it is a sign test on the data, not on a fit.
    """
    rng = np.random.default_rng(seed)
    times = np.geomspace(0.1 / curve.omega[-1], 10.0 / curve.omega[0], 60)
    tau = default_tau_grid(curve)

    def statistics(sample: MasterCurve) -> tuple[float, float]:
        unconstrained = fit_spectrum(sample, tau, constrained=False)
        monotonicity = complete_monotonicity_report(unconstrained.prony.relaxation, times)
        worst = min(entry["worst_relative"] for entry in monotonicity["orders"].values())
        return float(unconstrained.prony.negative_weight_fraction), float(-worst)

    null_weight, null_monotonicity = zip(
        *(statistics(curve.with_noise(rng)) for _ in range(n_null))
    )
    weight_threshold = float(np.quantile(null_weight, 1.0 - false_positive_rate))
    monotonicity_threshold = float(np.quantile(null_monotonicity, 1.0 - false_positive_rate))

    rows = []
    for fraction in fractions:
        contaminated = (
            curve if fraction == 0.0 else syn.with_instrument_inertia(curve, fraction_at_max=fraction)
        )
        draws = [statistics(contaminated.with_noise(rng)) for _ in range(n_power)]
        weights = np.array([value for value, _ in draws])
        monotonicities = np.array([value for _, value in draws])
        passivity = passivity_report(contaminated)
        point = fit_spectrum(contaminated, tau, constrained=False)
        constrained = fit_spectrum(contaminated, tau, constrained=True)
        rows.append(
            {
                "inertia_fraction_at_max_frequency": float(fraction),
                "negative_weight_fraction": float(point.prony.negative_weight_fraction),
                "negative_weight_power": float(np.mean(weights > weight_threshold)),
                "monotonicity_power": float(np.mean(monotonicities > monotonicity_threshold)),
                "passive": bool(passivity["passive"]),
                "min_local_slope": float(passivity["min_local_slope"]),
                "chi_square_constrained": float(constrained.chi_square),
                "chi_square_unconstrained": float(point.chi_square),
                "chi_square_penalty_of_admissibility": float(
                    constrained.chi_square / max(point.chi_square, 1e-300)
                ),
            }
        )

    def onset(key: str):
        hits = [row for row in rows if row[key] >= power_target]
        return hits[0]["inertia_fraction_at_max_frequency"] if hits else None

    return {
        "rows": rows,
        "calibration": {
            "n_null_replicates": n_null,
            "n_power_replicates": n_power,
            "false_positive_rate": false_positive_rate,
            "power_target": power_target,
            "negative_weight_threshold": weight_threshold,
            "monotonicity_threshold": monotonicity_threshold,
            "null_negative_weight_median": float(np.median(null_weight)),
            "note": (
                "thresholds are the 1-alpha quantiles of the statistics on noise "
                "replicates of the uncontaminated curve; an uncalibrated 'any negative "
                "weight' rule fires at zero artefact"
            ),
        },
        "smallest_detected_fraction": onset("negative_weight_power"),
        "smallest_monotonicity_fraction": onset("monotonicity_power"),
        "smallest_passivity_fraction": next(
            (
                row["inertia_fraction_at_max_frequency"]
                for row in rows
                if not row["passive"]
            ),
            None,
        ),
    }


def macros(record: dict, controls: dict, sweep: dict) -> dict[str, str]:
    falsifiers = record["falsifiers"]
    fit = record["springpot_fit"]
    profile = record["bandwidth_profile_a6"]
    widest, narrowest = profile["rows"][0], profile["rows"][-1]
    out = {
        "VePipeLabel": record["label"].replace("_", "-"),
        "VePipeBandwidth": f"{record['data']['bandwidth_decades']:.1f}",
        "VePipePoints": str(record["data"]["n_points"]),
        "VePipeAlpha": f"{fit['alpha']:.4f}",
        "VePipeSdAlpha": f"{fit['sd_alpha']:.4f}",
        "VePipeRedChi": f"{fit['reduced_chi_square']:.1f}",
        "VePipeAlphaWide": f"{widest['alpha']:.4f}",
        "VePipeAlphaNarrow": f"{narrowest['alpha']:.4f}",
        "VePipeAlphaSpread": f"{profile['alpha_spread_across_bands']:.3f}",
        "VePipeAlphaSpreadSd": f"{profile['alpha_spread_in_sd_units']:.0f}",
        "VePipeSdExponent": f"{profile['sd_bandwidth_exponent']:.2f}",
        "VeAFiveNegFrac": f"{record['admissibility_a5']['unconstrained']['negative_weight_fraction']:.3f}",
        "VeAFiveDetectFraction": (
            f"{100 * sweep['smallest_detected_fraction']:.0f}"
            if sweep["smallest_detected_fraction"] is not None
            else "none"
        ),
        "VeAFiveMonotonicityFraction": (
            f"{100 * sweep['smallest_monotonicity_fraction']:.0f}"
            if sweep["smallest_monotonicity_fraction"] is not None
            else "none"
        ),
        "VeAFivePassivityFraction": (
            f"{100 * sweep['smallest_passivity_fraction']:.0f}"
            if sweep["smallest_passivity_fraction"] is not None
            else "none"
        ),
        "VeAFiveFpr": f"{100 * sweep['calibration']['false_positive_rate']:.0f}",
        "VeAFivePower": f"{100 * sweep['calibration']['power_target']:.0f}",
        "VeAFiveNullRep": str(sweep["calibration"]["n_null_replicates"]),
        # The observed rate at zero artefact is the calibration check, and it is
        # reported rather than assumed: the quantile that sets the threshold is
        # itself estimated, so the effective level exceeds the nominal one.
        "VeAFiveObservedFpr": f"{100 * sweep['rows'][0]['negative_weight_power']:.0f}",
        "VeAFiveHalfPower": next(
            (
                f"{100 * row['inertia_fraction_at_max_frequency']:.0f}"
                for row in sweep["rows"]
                if row["negative_weight_power"] >= 0.5
            ),
            "none",
        ),
        "VeKKRms": f"{falsifiers['kramers_kronig_booij_thoone']['delta_rms_deviation_deg']:.2f}",
        "VeKKChi": f"{falsifiers['kramers_kronig_booij_thoone']['statistic']:.1f}",
        "VeKKBTRms": (
            f"{falsifiers['kramers_kronig_booij_thoone']['delta_rms_deviation_booij_thoone_deg']:.2f}"
        ),
    }
    if "kramers_kronig_2s2p1d" in falsifiers:
        block = falsifiers["kramers_kronig_2s2p1d"]
        out["VeKKTwoSRms"] = f"{block['delta_rms_deviation_deg']:.2f}"
        out["VeKKTwoSChi"] = f"{block['statistic']:.1f}"
        out["VeKKTwoSk"] = f"{block['k']:.3f}"
        out["VeKKTwoSh"] = f"{block['h']:.3f}"
    for key, tag in (
        ("kramers_kronig_2s2p1d_band", "KKTwoSBand"),
        ("creep_interconversion_2s2p1d_band", "CreepTwoSBand"),
    ):
        if key in falsifiers and falsifiers[key].get("passed") is not None:
            block = falsifiers[key]
            out[f"Ve{tag}Cover"] = f"{100 * block['band_coverage']:.0f}"
            out[f"Ve{tag}Nominal"] = f"{100 * block['nominal_coverage']:.0f}"
            out[f"Ve{tag}Chi"] = f"{block['statistic']:.2f}"
            out[f"Ve{tag}Width"] = f"{block['band_to_noise_ratio']:.1f}"
            out[f"Ve{tag}N"] = str(block["n_ensemble"])
            out[f"Ve{tag}Verdict"] = "consistent" if block["passed"] else "rejected"
    for operator in ("springpot", "2s2p1d"):
        key = f"creep_interconversion_{operator}"
        if key in falsifiers and falsifiers[key].get("passed") is not None:
            tag = "Springpot" if operator == "springpot" else "TwoS"
            out[f"VeCreep{tag}Rms"] = f"{100 * falsifiers[key]['rms_relative_deviation']:.1f}"
            out[f"VeCreep{tag}Chi"] = f"{falsifiers[key]['statistic']:.1f}"
            out["VeCreepDecades"] = f"{falsifiers[key]['creep_time_decades']:.1f}"
    tts = falsifiers.get("time_temperature_superposition_vgp", {})
    if tts.get("passed") is not None:
        out["VeVgpChi"] = f"{tts['statistic']:.2f}"
        out["VeVgpMaxSep"] = f"{tts['max_delta_separation_deg']:.2f}"
        out["VeVgpPairs"] = str(tts["n_pairs"])
        shift = tts["shift_consistency"]
        out["VeTtsSpan"] = f"{shift['master_curve_span_decades']:.1f}"
        out["VeTtsScatterRatio"] = f"{shift['scatter_to_noise_ratio']:.2f}"
        out["VeTtsWlfCOne"] = f"{shift['wlf_c1']:.1f}"
        out["VeTtsWlfCTwo"] = f"{shift['wlf_c2']:.0f}"
        out["VeTtsWlfResid"] = f"{shift['wlf_residual_rms_decades']:.3f}"
    ageing = falsifiers.get("ageing_direction", {})
    if ageing.get("passed") is not None:
        out["VeAgeAlphaFresh"] = f"{ageing['alpha_fresh']:.4f}"
        out["VeAgeAlphaAged"] = f"{ageing['alpha_aged']:.4f}"
        out["VeAgeZ"] = f"{ageing['z']:.0f}"
    control = controls.get("springpot_control", {})
    if control:
        out["VeControlSurvived"] = str(control["verdict"]["n_survived"])
        out["VeControlRun"] = str(control["verdict"]["n_falsifiers_run"])
        out["VeControlKKRms"] = (
            f"{control['falsifiers']['kramers_kronig_booij_thoone']['delta_rms_deviation_deg']:.2f}"
        )
        band = control["falsifiers"].get("kramers_kronig_2s2p1d_band", {})
        if band.get("passed") is not None:
            out["VeControlBandCover"] = f"{100 * band['band_coverage']:.0f}"
    complex_tts = controls.get("modified_binder_tts", {})
    if complex_tts:
        out["VeVgpComplexChi"] = f"{complex_tts['statistic']:.1f}"
        out["VeVgpComplexMaxSep"] = f"{complex_tts['max_delta_separation_deg']:.2f}"
    # The A5 false-alarm rate as a count with its Wilson interval, over the fresh
    # null sweeps of the power study, so that its level is judged as every other
    # level of the article is (added in the first round of review).
    fresh = sweep["calibration"]["n_power_replicates"]
    alarms = round(sweep["rows"][0]["negative_weight_power"] * fresh)
    low, high = wilson(alarms, fresh)
    out["VeAFiveNullFresh"] = str(fresh)
    out["VeAFiveObservedFprCount"] = str(alarms)
    out["VeAFiveObservedFprLo"] = f"{100 * low:.1f}"
    out["VeAFiveObservedFprHi"] = f"{100 * high:.1f}"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master-curve", type=Path, default=None)
    parser.add_argument("--creep", type=Path, default=None)
    parser.add_argument("--isotherms", type=Path, default=None)
    parser.add_argument("--aged", type=Path, default=None)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument(
        "--no-controls",
        action="store_true",
        help="skip the synthetic positive/negative controls (implied for real data)",
    )
    parser.add_argument(
        "--macros",
        action="store_true",
        help="rewrite the macros from the stored results/viscoelastic_pipeline.json without rerunning",
    )
    args = parser.parse_args()
    ensure_output_dirs()
    if args.macros:
        stored = load_json("viscoelastic_pipeline.json")
        path = write_macros(
            "numbers_viscoelastic_pipeline.tex",
            macros(stored["material"], stored["controls"], stored["instrument_inertia_sweep"]),
            "scripts/run_viscoelastic_pipeline.py",
        )
        print(f"wrote {path.name} from the stored results")
        return 0

    synthetic_run = args.master_curve is None
    if synthetic_run:
        if not (SYNTHETIC_DATA / "binder_master_curve.csv").exists():
            raise SystemExit("synthetic dataset missing; run scripts/make_synthetic_data.py first")
        curve = MasterCurve.from_csv(SYNTHETIC_DATA / "binder_master_curve.csv")
        creep = CreepCurve.from_csv(SYNTHETIC_DATA / "binder_creep.csv")
        isotherms = IsothermSet.from_directory(SYNTHETIC_DATA / "binder_isotherms")
        aged = MasterCurve.from_csv(SYNTHETIC_DATA / "binder_aged_master_curve.csv")
    else:
        curve = MasterCurve.from_csv(args.master_curve, label=args.label)
        creep = CreepCurve.from_csv(args.creep) if args.creep else None
        isotherms = IsothermSet.from_directory(args.isotherms) if args.isotherms else None
        aged = MasterCurve.from_csv(args.aged) if args.aged else None

    print(f"analysing {curve.label}: {curve.size} points over {curve.bandwidth_decades:.2f} decades", flush=True)
    record = analyse_material(
        curve, creep=creep, isotherms=isotherms, aged=aged, label=args.label, seed=args.seed
    )
    sweep = inertia_sweep(curve)

    controls: dict = {}
    if synthetic_run and not args.no_controls:
        print("controls: springpot (must pass) and modified binder (superposition must fail)", flush=True)
        control_curve = MasterCurve.from_csv(SYNTHETIC_DATA / "springpot_master_curve.csv")
        control_creep, _ = syn.creep_measurement(
            syn.REFERENCE_SPRINGPOT,
            creep.t,
            (float(curve.omega[0]), float(curve.omega[-1])),
            rng=np.random.default_rng(args.seed + 1),
        )
        controls["springpot_control"] = analyse_material(
            control_curve,
            creep=control_creep,
            isotherms=isotherms,
            label="springpot-control",
            seed=args.seed,
        )
        controls["modified_binder_tts"] = van_gurp_palmen_test(
            IsothermSet.from_directory(SYNTHETIC_DATA / "modified_isotherms")
        ).summary()

    payload = {
        "material": record,
        "instrument_inertia_sweep": sweep,
        "controls": controls,
        "environment": environment_record(seed=args.seed, synthetic_reference_dataset=synthetic_run),
    }
    save_json("viscoelastic_pipeline.json", payload)
    path = write_macros(
        "numbers_viscoelastic_pipeline.tex",
        macros(record, controls, sweep),
        "scripts/run_viscoelastic_pipeline.py",
    )
    verdict = record["verdict"]
    print(
        f"falsifiers run {verdict['n_falsifiers_run']}, survived {verdict['n_survived']}, "
        f"rejected by {verdict['rejected_by'] or 'nothing'}"
    )
    if controls:
        control_verdict = controls["springpot_control"]["verdict"]
        print(
            f"control (springpot): run {control_verdict['n_falsifiers_run']}, "
            f"survived {control_verdict['n_survived']}, rejected by {control_verdict['rejected_by'] or 'nothing'}"
        )
    print(f"wrote results/viscoelastic_pipeline.json and {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
