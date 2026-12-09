"""Online audit of the bibliography against Crossref (Supplementary Section S1.9).

    python scripts/verify_references.py

Every record of ``paper/references.bib`` that carries a DOI is looked up at
``https://api.crossref.org/works/<doi>``.  A record is verified when the DOI
resolves and the Crossref title matches the title of the bibliography with a
similarity of at least ``THRESHOLD``.  Records without a DOI are listed with
status ``no_doi``; their metadata are checked by hand against publisher pages
or library records, as the Supplementary Materials describe.

The similarity is the ``difflib`` ratio, rounded to three decimals, of the two
titles after normalisation: HTML entities decoded and LaTeX command names
dropped, accents folded to ASCII (other non-ASCII characters dropped), LaTeX
dashes ``--`` read as a hyphen, LaTeX quotes, braces, backslashes, math
delimiters, angle brackets, colons and spaced dashes removed, whitespace
collapsed and case folded.

The script that produced the audit of Software S1 v9.0-mathematics was not
distributed.  This one reconstructs it: its comparison reproduces the stored
similarity of all 115 DOI records of that audit, and its threshold, 0.90, lies
below the lowest of them (0.939), so every record keeps the status it had.
Decoding entities and dropping command names changes none of those 115 values;
it was added for a title that Crossref stores with mathematical markup
(``\\mathbf``, ``&gt;``), which the earlier records never contained.

Writes ``results/reference_audit.json`` (UTF-8, records in bibliography
order); ``python scripts/run_trajectory_study.py --macros`` then rewrites the
reference counts quoted in the Supplementary Materials.  Needs network access;
about a minute for the current bibliography.
"""

from __future__ import annotations

import datetime as dt
import difflib
import html
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mkoif.paths import PAPER, RESULTS  # noqa: E402

THRESHOLD = 0.90
CROSSREF = "https://api.crossref.org/works/"
USER_AGENT = "reference-audit/1.0 (python urllib)"
PAUSE_SECONDS = 0.2
RESULT = "reference_audit.json"


def _braced(text: str, start: int) -> tuple[str, int]:
    """Content of the brace group opening at ``text[start]``, and the index after it."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:index], index + 1
    raise ValueError(f"unbalanced braces from offset {start}")


def read_bibliography(path: Path) -> list[dict]:
    """Key, entry type, title and DOI of every record, in file order."""
    text = path.read_text(encoding="utf-8")
    records = []
    for match in re.finditer(r"(?m)^@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        body, _ = _braced(text, text.index("{", match.start()))
        fields = {}
        for field in re.finditer(r"(?i)\b(title|doi)\s*=\s*\{", body):
            value, _ = _braced(body, field.end() - 1)
            fields.setdefault(field.group(1).lower(), " ".join(value.split()))
        records.append({
            "key": match.group(2),
            "type": match.group(1).lower(),
            "doi": fields.get("doi"),
            "title": fields.get("title", ""),
        })
    return records


def normalise(title: str) -> str:
    text = html.unescape(title)
    text = re.sub(r"\\[A-Za-z]+", "", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.replace("--", "-").replace("``", "").replace("''", "")
    text = re.sub(r"\s+-\s+", " ", text).replace(":", " ")
    text = re.sub(r"[{}\\<>$]", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def similarity(bibliography_title: str, crossref_title: str) -> float:
    ratio = difflib.SequenceMatcher(None, normalise(bibliography_title), normalise(crossref_title)).ratio()
    return round(ratio, 3)


def crossref_record(doi: str, attempts: int = 3) -> dict | None:
    """The Crossref ``message`` for a DOI, or None when the DOI does not resolve."""
    request = urllib.request.Request(CROSSREF + urllib.parse.quote(doi, safe="/"),
                                     headers={"User-Agent": USER_AGENT})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)["message"]
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if attempt == attempts - 1:
                raise
        except urllib.error.URLError:
            if attempt == attempts - 1:
                raise
        time.sleep(2.0 * (attempt + 1))
    return None


def audit(records: list[dict]) -> list[dict]:
    items = []
    for record in records:
        item = dict(record)
        if not record["doi"]:
            item.update({"status": "no_doi", "similarity": None, "crossref_title": None})
        else:
            message = crossref_record(record["doi"])
            time.sleep(PAUSE_SECONDS)
            if message is None:
                item.update({"status": "doi_not_found", "similarity": None, "crossref_title": None})
            else:
                titles = message.get("title") or [""]
                score = similarity(record["title"], titles[0])
                item.update({
                    "status": "verified" if score >= THRESHOLD else "title_mismatch",
                    "similarity": score,
                    "crossref_title": titles[0],
                    "crossref_type": message.get("type"),
                })
        items.append(item)
        print(f"{item['key']:24s} {item['status']:15s} {item['similarity']}", flush=True)
    return items


def main() -> int:
    records = read_bibliography(PAPER / "references.bib")
    items = audit(records)
    with_doi = sum(1 for item in items if item["doi"])
    verified = sum(1 for item in items if item["status"] == "verified")
    payload = {
        "bibliography": "paper/references.bib",
        "records": len(items),
        "with_doi": with_doi,
        "verified": verified,
        "failures": with_doi - verified,
        "threshold": THRESHOLD,
        "audit_date": dt.date.today().isoformat(),
        "items": items,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / RESULT).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                                  encoding="utf-8", newline="\n")
    print(f"{len(items)} records, {with_doi} with a DOI, {verified} verified, "
          f"{with_doi - verified} failures; wrote results/{RESULT}")
    return 0 if verified == with_doi else 1


if __name__ == "__main__":
    raise SystemExit(main())
