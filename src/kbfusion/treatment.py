"""Illustrative treatment ranking from PharmacotherapyDB.

PharmacotherapyDB 1.0 (Himmelstein et al., 2016) is an open catalogue of
drug-disease pairs reviewed by physicians. Each pair is classified as
disease-modifying (DM), symptomatic (SYM) or a non-indication (NOT), and
diseases carry Disease Ontology (DO) identifiers. The catalogue is released
under CC0.

Every pathology of the corpus carries an ICD-10 code. Each code is resolved to
DO identifiers through the ICD-10 cross-references of the DO release, and a
catalogue disease is matched to a pathology when the identifier agrees. The
resolved mapping is kept in ``data/reference/disease_to_doid.csv`` so that it
can be read and checked without running anything; ``scripts/build_disease_map.py``
regenerates the candidates and flags the ones that need a decision. A pathology
may map to more than one catalogue disease when the pathology is broader than
any single catalogue term, in which case the utility is averaged over them.

The utility of a drug for a disease is 1 for DM, 0.5 for SYM and 0 otherwise.
The expected-utility ranking ignores side effects, contraindications, route,
dosing and cost. It demonstrates how diagnostic uncertainty propagates and is
not a prescribing aid.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CATEGORY_UTILITY = {"DM": 1.0, "SYM": 0.5, "NOT": 0.0}
MAP_COLUMNS = ["condition", "icd10", "doid", "note"]


def load_disease_map(path: str | Path) -> pd.DataFrame:
    """Read the reviewed pathology-to-DO mapping.

    Columns: ``condition`` (pathology name as it appears in the record table),
    ``icd10``, ``doid`` (zero or more DO identifiers separated by ``;``) and
    ``note`` (why the row was decided that way).
    """
    df = pd.read_csv(path, dtype=str).fillna("")
    missing = set(MAP_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"disease map is missing columns {sorted(missing)}")
    if df["condition"].duplicated().any():
        dup = sorted(df.loc[df["condition"].duplicated(), "condition"])
        raise ValueError(f"disease map has duplicate conditions: {dup}")
    df["doids"] = [[i.strip() for i in d.split(";") if i.strip()] for d in df["doid"]]
    bad = [i for ids in df["doids"] for i in ids if not i.startswith("DOID:")]
    if bad:
        raise ValueError(f"not DO identifiers: {sorted(set(bad))}")
    return df


def load_catalog(path: str | Path) -> pd.DataFrame:
    """Read ``indications.tsv`` of PharmacotherapyDB 1.0."""
    df = pd.read_csv(path, sep="\t")
    need = {"doid_id", "drugbank_id", "disease", "drug", "category", "n_curators", "n_resources"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"not a PharmacotherapyDB indications file, missing {sorted(missing)}")
    if not set(df["category"]).issubset(CATEGORY_UTILITY):
        raise ValueError("unexpected indication category")
    return df


def matched_doids(catalog: pd.DataFrame, disease_map: pd.DataFrame) -> dict[str, list[str]]:
    """Catalogue DO identifiers matched to each pathology, pathologies with none omitted."""
    available = set(catalog["doid_id"])
    out = {}
    for row in disease_map.itertuples():
        ids = [i for i in row.doids if i in available]
        if ids:
            out[row.condition] = ids
    return out


def utility_table(catalog: pd.DataFrame, disease_map: pd.DataFrame,
                  sym_weight: float = 0.5) -> pd.DataFrame:
    """One row per (disease, drug) with a positive utility.

    The utility is the mean category weight over the matched catalogue diseases
    (DM = 1, SYM = ``sym_weight``, NOT or absent = 0).
    """
    weight = dict(CATEGORY_UTILITY, SYM=sym_weight)
    rows = []
    for disease, ids in matched_doids(catalog, disease_map).items():
        sub = catalog[catalog["doid_id"].isin(ids)]
        for (drug, dbid), g in sub.groupby(["drug", "drugbank_id"]):
            u = g["category"].map(weight).sum() / len(ids)
            if u > 0:
                rows.append({"disease": disease, "drug": drug, "drugbank_id": dbid,
                             "utility": float(u), "categories": ",".join(sorted(g["category"])),
                             "catalogue_diseases": "; ".join(sorted(g["disease"])),
                             "n_resources": int(g["n_resources"].max())})
    t = pd.DataFrame(rows, columns=["disease", "drug", "drugbank_id", "utility",
                                    "categories", "catalogue_diseases", "n_resources"])
    return t.sort_values(["disease", "utility", "drug"],
                         ascending=[True, False, True]).reset_index(drop=True)


def utility_matrix(table: pd.DataFrame, diseases: list[str]):
    """U[d, m] = utility of drug m for disease d (0 if not catalogued)."""
    drugs = sorted(table["drug"].unique())
    U = np.zeros((len(diseases), len(drugs)))
    d_idx = {d: i for i, d in enumerate(diseases)}
    m_idx = {m: j for j, m in enumerate(drugs)}
    for r in table.itertuples():
        if r.disease in d_idx:
            U[d_idx[r.disease], m_idx[r.drug]] = r.utility
    return U, drugs


def evidence_count(table: pd.DataFrame) -> dict[str, int]:
    """Largest number of source resources listing any indication of a drug."""
    return table.groupby("drug")["n_resources"].max().to_dict()


def rank_treatments(posterior: np.ndarray, U: np.ndarray, drugs: list[str], top: int = 5,
                    tiebreak: dict[str, int] | None = None):
    """Expected utility E[U(m) | x] = sum_d p(d | x) U(d, m), highest first.

    Many drugs share a utility, so equal expected utilities are ordered by
    ``tiebreak`` (higher first, for example the number of resources supporting
    the indication) and then by name.
    """
    eu = posterior @ U
    tb = tiebreak or {}
    order = sorted(range(len(drugs)),
                   key=lambda j: (-round(float(eu[j]), 9), -tb.get(drugs[j], 0), drugs[j]))
    return [(drugs[j], float(eu[j])) for j in order[:top]]


def mapping_table(catalog: pd.DataFrame, disease_map: pd.DataFrame) -> pd.DataFrame:
    """Every pathology, its ICD-10 code, its DO identifiers and the matched catalogue diseases."""
    names = catalog.drop_duplicates("doid_id").set_index("doid_id")["disease"]
    match = matched_doids(catalog, disease_map)
    rows = []
    for row in disease_map.itertuples():
        ids = match.get(row.condition, [])
        rows.append({"disease": row.condition, "icd10": row.icd10,
                     "doid": "; ".join(row.doids),
                     "pharmacotherapydb_doids": "; ".join(ids),
                     "pharmacotherapydb_diseases": "; ".join(names[i] for i in ids),
                     "note": row.note})
    return pd.DataFrame(rows)
