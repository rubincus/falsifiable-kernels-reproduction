"""The stored reference audit belongs to the bibliography it claims to audit.

``results/reference_audit.json`` is written online by
``scripts/verify_references.py``, and the reference counts of the
Supplementary Materials are read from it.  Offline, this checks that the audit
lists every record of ``paper/references.bib`` -- same key, entry type, DOI
and title, in order -- that every record with a DOI is verified, and that each
stored similarity is the one the script's comparison gives for the stored
Crossref title.  A bibliography edited without re-running the audit fails here.

Run:  python tests/test_reference_audit.py   (or pytest)
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("verify_references", ROOT / "scripts" / "verify_references.py")
audit_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit_script)


def _audit() -> dict:
    return json.loads((ROOT / "results" / "reference_audit.json").read_text(encoding="utf-8"))


def test_audit_lists_the_bibliography() -> None:
    records = audit_script.read_bibliography(ROOT / "paper" / "references.bib")
    items = _audit()["items"]
    assert [r["key"] for r in records] == [i["key"] for i in items]
    for record, item in zip(records, items):
        for field in ("type", "doi", "title"):
            assert record[field] == item[field], (record["key"], field, record[field], item[field])
    print(f"audit lists the bibliography         OK ({len(items)} records)")


def test_every_doi_is_verified_and_counts_add_up() -> None:
    audit = _audit()
    items = audit["items"]
    with_doi = [i for i in items if i["doi"]]
    assert audit["records"] == len(items)
    assert audit["with_doi"] == len(with_doi)
    assert audit["verified"] == sum(i["status"] == "verified" for i in items) == len(with_doi)
    assert audit["failures"] == 0
    assert all(i["status"] == "no_doi" for i in items if not i["doi"])
    print(f"every DOI verified                   OK ({len(with_doi)} of {len(items)})")


def test_stored_similarities_follow_the_comparison() -> None:
    audit = _audit()
    for item in audit["items"]:
        if item["status"] != "verified":
            continue
        assert audit_script.similarity(item["title"], item["crossref_title"]) == item["similarity"], item["key"]
        assert item["similarity"] >= audit_script.THRESHOLD, item["key"]
    print("stored similarities reproduced       OK")


if __name__ == "__main__":
    test_audit_lists_the_bibliography()
    test_every_doi_is_verified_and_counts_add_up()
    test_stored_similarities_follow_the_comparison()
    print("all reference-audit tests passed")
