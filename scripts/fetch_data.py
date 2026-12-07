"""Download the three public sources into data/raw and record their checksums.

    python scripts/fetch_data.py

Nothing in data/raw is kept in version control. The SHA-256 of every file is
written to data/raw/CHECKSUMS.sha256 on the first download and verified on
every later run, so the exact bytes behind the published results are pinned.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "CHECKSUMS.sha256"

# DDXPlus (Fansi Tchango et al., 2022), DOI 10.6084/m9.figshare.20043374, CC-BY.
DDXPLUS_ARTICLE = 20043374
DDXPLUS_FILES = ("release_evidences.json", "release_conditions.json",
                 "release_train_patients.zip", "release_validate_patients.zip",
                 "release_test_patients.zip")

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


def figshare_urls(article: int) -> dict[str, str]:
    api = f"https://api.figshare.com/v2/articles/{article}/files"
    with urllib.request.urlopen(api, timeout=120) as r:
        files = json.loads(r.read())
    return {f["name"]: f["download_url"] for f in files}


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    wanted: list[tuple[str, str]] = []

    print(f"[ddxplus] resolving figshare article {DDXPLUS_ARTICLE}")
    available = figshare_urls(DDXPLUS_ARTICLE)
    for name in DDXPLUS_FILES:
        if name not in available:
            print(f"  missing from the release: {name}", file=sys.stderr)
            return 2
        wanted.append((name, available[name]))
    wanted += [PHARMACOTHERAPYDB, DISEASE_ONTOLOGY]

    print("[download] files already present are not fetched again")
    for name, url in wanted:
        target = RAW / name
        if not target.exists():
            download(url, target)

    recorded = read_manifest()
    current = {name: sha256(RAW / name) for name, _ in wanted}
    mismatch = [n for n, d in current.items() if n in recorded and recorded[n] != d]
    if mismatch:
        print("[checksum] these files differ from the recorded version: "
              + ", ".join(sorted(mismatch)), file=sys.stderr)
        print("delete them and run again, or update data/raw/CHECKSUMS.sha256 "
              "deliberately if you mean to move to a newer release", file=sys.stderr)
        return 1
    write_manifest({**recorded, **current})
    print(f"[checksum] {len(current)} files verified, manifest at {MANIFEST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
