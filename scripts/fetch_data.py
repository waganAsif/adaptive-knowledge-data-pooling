"""Verify the input files in data/raw, downloading any that are missing.

    python scripts/fetch_data.py

The five inputs behind the published results are kept in data/raw together with
their SHA-256 digests in data/raw/CHECKSUMS.sha256, so a fresh clone can be run
without downloading anything. This script recomputes every digest and reports
any file that differs from the recorded one. Files that are absent are fetched
again from the addresses below, except the DDXPlus records, which are a subset
of the published release and are described in data/raw/README.md.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "CHECKSUMS.sha256"

# DDXPlus (Fansi Tchango et al., 2022), DOI 10.6084/m9.figshare.20043374, CC-BY.
# ddxplus_train.csv.gz holds 200,000 records of the training split with the two
# columns the analysis reads. The full splits are at the DOI above.
DDXPLUS_LOCAL = ("ddxplus_train.csv.gz", "release_conditions.json",
                 "release_evidences.json")

# PharmacotherapyDB 1.0 (Himmelstein et al., 2016), DOI 10.6084/m9.figshare.3103054, CC0.
PHARMACOTHERAPYDB = (
    "pharmacotherapydb_v1.0_indications.tsv",
    "https://raw.githubusercontent.com/dhimmel/indications/v1.0/catalog/indications.tsv",
)

# Human Disease Ontology release 2026-11-30, DOI 10.5281/zenodo.24700058, CC0 1.0,
# used only to resolve ICD-10 codes to DO identifiers.
DISEASE_ONTOLOGY = (
    "doid.obo",
    "https://raw.githubusercontent.com/DiseaseOntology/HumanDiseaseOntology/"
    "v2026-11-30/src/ontology/doid.obo",
)

DOWNLOADABLE = (PHARMACOTHERAPYDB, DISEASE_ONTOLOGY)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest() -> dict[str, str]:
    if not MANIFEST.exists():
        return {}
    out = {}
    for line in MANIFEST.read_text().splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            out[name.strip()] = digest
    return out


def write_manifest(entries: dict[str, str]) -> None:
    lines = [f"{entries[name]}  {name}" for name in sorted(entries)]
    MANIFEST.write_text("\n".join(lines) + "\n")


def download(url: str, target: Path) -> None:
    print(f"  {target.name} ... ", end="", flush=True)
    with urllib.request.urlopen(url, timeout=300) as r, target.open("wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    print(f"{target.stat().st_size / 1e6:.1f} MB")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    recorded = read_manifest()

    missing_local = [n for n in DDXPLUS_LOCAL if not (RAW / n).exists()]
    if missing_local:
        print("[ddxplus] these files are part of the repository but are not present: "
              + ", ".join(missing_local), file=sys.stderr)
        print("restore them from the repository, or see data/raw/README.md for the "
              "DOI of the published release", file=sys.stderr)
        return 2

    for name, url in DOWNLOADABLE:
        if not (RAW / name).exists():
            print(f"[download] {name} is absent, fetching it")
            download(url, RAW / name)

    names = list(DDXPLUS_LOCAL) + [n for n, _ in DOWNLOADABLE]
    current = {n: sha256(RAW / n) for n in names}

    mismatch = [n for n, d in current.items() if n in recorded and recorded[n] != d]
    if mismatch:
        print("[checksum] these files differ from the recorded version: "
              + ", ".join(sorted(mismatch)), file=sys.stderr)
        print("delete them and run again, or update data/raw/CHECKSUMS.sha256 "
              "deliberately if you mean to move to a newer release", file=sys.stderr)
        return 1

    if set(current) - set(recorded):
        write_manifest({**recorded, **current})
    print(f"[checksum] {len(current)} files verified against "
          f"{MANIFEST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
