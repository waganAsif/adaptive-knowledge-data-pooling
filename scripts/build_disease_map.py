"""Propose the pathology-to-Disease-Ontology mapping used by the treatment illustration.

    python scripts/build_disease_map.py

Every pathology of the corpus carries an ICD-10 code. The Disease Ontology
records ICD-10 cross-references for its terms, so each code is resolved to the
DO identifiers that cite it, first on the full code and then on its three
character stem. Only identifiers that PharmacotherapyDB actually contains are
kept, since a match to a disease outside the catalogue carries no utility.

The result is written to data/reference/disease_to_doid.candidates.csv with a
``review`` column marking every row that has no candidate or more than one.
Those rows need a decision; copy the file to disease_to_doid.csv once the
decisions are recorded there. The reviewed file, not this script, is what the
analysis reads, so the mapping can be inspected without running anything.
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kbfusion import data, treatment  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "reference" / "disease_to_doid.candidates.csv"
_ICD10 = re.compile(r"ICD10(?:CM)?:([A-Z]\d{2}(?:\.\d+)?)", re.IGNORECASE)


def icd10_index(obo: Path) -> dict[str, set[str]]:
    """ICD-10 code -> DO identifiers citing it, read from a doid.obo release."""
    index: dict[str, set[str]] = defaultdict(set)
    doid = None
    obsolete = False
    for line in obo.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line == "[Term]":
            doid, obsolete = None, False
        elif line.startswith("id: DOID:"):
            doid = line[4:].strip()
        elif line.startswith("is_obsolete: true"):
            obsolete = True
        elif doid and not obsolete and line.startswith("xref:"):
            m = _ICD10.search(line)
            if m:
                index[m.group(1).upper()].add(doid)
    return index


def split_codes(field: str) -> list[str]:
    """ICD-10 codes of one pathology. The release records some as a list."""
    parts = re.split(r"[,;/]", (field or "").upper())
    return [p.strip() for p in parts if p.strip()]


def candidates(field: str, index: dict[str, set[str]], available: set[str]) -> tuple[list[str], str]:
    codes = split_codes(field)
    if not codes:
        return [], "no ICD-10 code in the release"
    exact = sorted({d for c in codes for d in index.get(c, set())} & available)
    if exact:
        return exact, "exact ICD-10 match"
    stems = {c.split(".")[0] for c in codes}
    wide = sorted({d for c, ids in index.items() if c.split(".")[0] in stems
                   for d in ids} & available)
    if wide:
        return wide, "matched on the ICD-10 stem " + ", ".join(sorted(stems))
    return [], "no catalogued disease carries this ICD-10 code"


def main() -> int:
    obo = RAW / "doid.obo"
    if not obo.exists():
        print("data/raw/doid.obo is missing, run scripts/fetch_data.py first", file=sys.stderr)
        return 2
    conditions = data.load_conditions(RAW / "release_conditions.json")
    catalog = treatment.load_catalog(RAW / "pharmacotherapydb_v1.0_indications.tsv")
    available = set(catalog["doid_id"])
    names = catalog.drop_duplicates("doid_id").set_index("doid_id")["disease"]
    index = icd10_index(obo)
    print(f"[do] {len(index):,} ICD-10 codes cross-referenced, "
          f"{len(available)} catalogue diseases")

    rows = []
    for row in conditions.itertuples():
        ids, note = candidates(row.icd10, index, available)
        rows.append({"condition": row.condition, "icd10": row.icd10,
                     "doid": "; ".join(ids), "note": note,
                     "candidate_diseases": "; ".join(names[i] for i in ids),
                     "review": "yes" if len(ids) != 1 else ""})
    out = pd.DataFrame(rows).sort_values("condition")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    need = int((out["review"] == "yes").sum())
    print(f"[map] {len(out)} pathologies, {len(out) - need} resolved to one catalogue disease, "
          f"{need} need a decision")
    print(f"[map] written to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
