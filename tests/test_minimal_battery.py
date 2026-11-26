"""Proposition 2 (minimal discriminating batteries) against the signature matrix.

``results/signature_matrix.json`` is written by the figure code from the same
asymptotic signatures that Table 2 of the manuscript lists.  The proposition
is a finite statement about that matrix, so it is checked here exhaustively:
no single signature separates the four families; while the displacement of the
diffusing-diffusivity family is non-Gaussian, the minimal batteries have two
signatures and are exactly {ageing, Gaussianity} and {Gaussianity, stationary
increments}; once it is Gaussian, no pair separates them and the minimal size
is three.

Run:  python tests/test_minimal_battery.py   (or pytest)
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX = json.loads((ROOT / "results" / "signature_matrix.json").read_text(encoding="utf-8"))
GAUSSIAN = MATRIX["rows"].index("Gaussian displacement")
DD = len(MATRIX["columns"]) - 1


def _normalise(value: str) -> str:
    value = value.replace("$", "").replace("\\to ", "->").strip()
    if value.startswith("->") and value.endswith("0"):
        return "0"  # vanishing and zero coincide in the long-time limit
    if value.startswith("no ("):
        return "no"
    return value


def _table(dd_gaussian: bool) -> list[list[str]]:
    table = [[_normalise(v) for v in row] for row in MATRIX["entries"]]
    table[GAUSSIAN][DD] = "yes" if dd_gaussian else "no"
    return table


def _discriminating(table: list[list[str]], rows: tuple[int, ...]) -> bool:
    signatures = [tuple(table[r][c] for r in rows) for c in range(len(MATRIX["columns"]))]
    return len(set(signatures)) == len(signatures)


def _minimal(table: list[list[str]]) -> tuple[int, list[set[str]]]:
    for size in range(1, len(table) + 1):
        found = [
            {MATRIX["rows"][r] for r in rows}
            for rows in itertools.combinations(range(len(table)), size)
            if _discriminating(table, rows)
        ]
        if found:
            return size, found
    raise AssertionError("no discriminating battery at all")


def test_no_single_signature_discriminates() -> None:
    for dd_gaussian in (False, True):
        table = _table(dd_gaussian)
        assert not any(_discriminating(table, (r,)) for r in range(len(table)))
    print("no single signature discriminates     OK")


def test_two_signatures_while_dd_is_non_gaussian() -> None:
    size, batteries = _minimal(_table(dd_gaussian=False))
    assert size == 2, size
    expected = [
        {"Ageing", "Gaussian displacement"},
        {"Gaussian displacement", "Stationary increments"},
    ]
    assert sorted(map(sorted, batteries)) == sorted(map(sorted, expected)), batteries
    print("two signatures, transient regime      OK")


def test_three_signatures_once_dd_is_gaussian() -> None:
    size, batteries = _minimal(_table(dd_gaussian=True))
    assert size == 3, size
    assert {"EAMSD exponent", "Ageing", "Gaussian displacement"} in batteries, batteries
    print("three signatures, long windows        OK")


if __name__ == "__main__":
    test_no_single_signature_discriminates()
    test_two_signatures_while_dd_is_non_gaussian()
    test_three_signatures_once_dd_is_gaussian()
    print("all minimal-battery tests passed")
