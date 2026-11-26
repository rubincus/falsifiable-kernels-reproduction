"""Can a measured band tell the field's fractional operators apart?

    python scripts/run_viscoelastic_operators.py            # full matrix
    python scripts/run_viscoelastic_operators.py --quick    # smoke-test sizes

Writes ``results/viscoelastic_discrimination.json`` and the generated macros in
``paper/sections/numbers_viscoelastic_operators.tex``.  Complements the
degeneracy study: that one asks whether a fractional reading survives against a
discrete spectrum, this one asks whether the *fractional* operators the pavement
literature competes can be told from each other over a real window.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.io import environment_record, load_json, save_json, write_macros  # noqa: E402
from mkoif.paths import ensure_output_dirs  # noqa: E402
from mkoif.viscoelastic import discrimination  # noqa: E402

WORDS = {
    "springpot": "Springpot",
    "havriliak_negami": "Hn",
    "huet_sayegh": "Hs",
    "2s2p1d": "TwoS",
}


def macros(study: dict) -> dict[str, str]:
    protocol = study["protocol"]
    bands = protocol["bands_decades"]
    beyond = r"$>$" + f"{bands[-1]:.0f}"
    out: dict[str, str] = {
        "VeDiscBands": f"{bands[0]:.0f}--{bands[-1]:.0f}",
        "VeDiscNRep": str(protocol["n_replicates"]),
        "VeDiscLevel": f"{100 * protocol['level']:.0f}",
        "VeDiscTarget": f"{100 * protocol['power_target']:.0f}",
        "VeDiscNoise": f"{100 * protocol['rel_sigma']:.0f}",
        "VeDiscRetentionWorst": f"{min(study['diagonal_retention']):.3f}",
    }
    for truth, row in study["matrix"].items():
        for candidate, entry in row.items():
            if truth == candidate:
                continue
            value = entry["min_band_reject"]
            key = f"VeDisc{WORDS[truth]}Rejects{WORDS[candidate]}"
            out[key] = f"{value:.0f}" if value is not None else beyond
    # The headline pair: the two models that differ only in whether it flows.
    entry = study["matrix"]["2s2p1d"]["huet_sayegh"]
    out["VeDiscFlowBand"] = (
        f"{entry['min_band_reject']:.0f}" if entry["min_band_reject"] is not None else beyond
    )
    out["VeDiscFlowRetained"] = f"{entry['retained_at_widest']:.2f}"
    widest = next(
        cell
        for cell in study["cells"]
        if cell["truth"] == "2s2p1d"
        and cell["candidate"] == "huet_sayegh"
        and cell["bandwidth_decades"] == bands[-1]
    )
    out["VeDiscFlowChi"] = f"{widest['noiseless_reduced_chi_square']:.2f}"
    # How the systematic 2S2P1D-HS difference grows with bandwidth below and at
    # the threshold: noise-free reduced chi-square of the best HS fit.
    by_band = {
        cell["bandwidth_decades"]: cell["noiseless_reduced_chi_square"]
        for cell in study["cells"]
        if cell["truth"] == "2s2p1d" and cell["candidate"] == "huet_sayegh"
    }
    names = {4.0: "Four", 5.0: "Five", 6.0: "Six"}
    for band, name in names.items():
        if band in by_band:
            value = by_band[band]
            out[f"VeDiscFlowChi{name}"] = f"{value:.3f}" if value < 0.1 else f"{value:.2f}"
    negligible = [band for band in sorted(by_band) if by_band[band] < 1e-3]
    if negligible:
        out["VeDiscFlowNegligibleUpTo"] = f"{max(negligible):.0f}"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument(
        "--macros",
        action="store_true",
        help="rewrite the macros from the stored results/viscoelastic_discrimination.json without rerunning",
    )
    args = parser.parse_args()
    ensure_output_dirs()

    if args.macros:
        path = write_macros(
            "numbers_viscoelastic_operators.tex",
            macros(load_json("viscoelastic_discrimination.json")),
            "scripts/run_viscoelastic_operators.py",
        )
        print(f"wrote {path.name} from the stored results")
        return 0

    kwargs = dict(bands=(1.0, 3.0, 6.0), n_replicates=40) if args.quick else {}
    print("Operator discrimination: which distinctions does the band support?", flush=True)
    study = discrimination.run_study(seed=args.seed, **kwargs)
    study["environment"] = environment_record(seed=args.seed, quick=args.quick)
    save_json("viscoelastic_discrimination.json", study)
    path = write_macros(
        "numbers_viscoelastic_operators.tex",
        macros(study),
        "scripts/run_viscoelastic_operators.py",
    )
    print(f"wrote results/viscoelastic_discrimination.json and {path.name}")
    print(f"worst diagonal retention {min(study['diagonal_retention']):.3f} (nominal 0.99)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
