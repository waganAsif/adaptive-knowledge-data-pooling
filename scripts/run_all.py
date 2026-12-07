"""Reproduce every number, table and figure in the paper.

    python scripts/fetch_data.py         # once, downloads the two sources
    python scripts/run_all.py            # full run (about 12 minutes on two CPU cores)
    python scripts/run_all.py --quick    # 2 repetitions, for a smoke test

Outputs go to results/raw (CSV), results/tables (LaTeX + CSV) and
results/figures (PDF + PNG).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write figures to files without a display

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from kbfusion import data, experiments as E, report, treatment  # noqa: E402

RAW = ROOT / "data" / "raw"
REFERENCE = ROOT / "data" / "reference"
MIN_SYMPTOMS = 2  # a disease profile below this carries no differential information


def load_sources(records_file: str, limit: int | None):
    """Knowledge table, readable labels, audit, drug catalogue and disease map."""
    evidences = data.load_evidences(RAW / "release_evidences.json")
    conditions = data.load_conditions(RAW / "release_conditions.json")
    records = data.load_records(RAW / records_file, evidences, conditions, limit=limit)
    # a pathology whose profile holds a single symptom cannot be told apart from any other on
    # symptoms alone, and no case of it can report two symptoms without presentation noise
    first = data.knowledge_table(records)
    thin = sorted(first.index[(first > 0).sum(axis=1) < MIN_SYMPTOMS])
    if thin:
        records = records[~records[data.DIAGNOSIS].isin(thin)].reset_index(drop=True)
        keep = [c for c in records.columns
                if c == data.DIAGNOSIS or records[c].sum() > 0]
        records = records[keep]
    table = data.knowledge_table(records)
    audit = data.audit_records(records)
    audit["records_file"] = records_file
    audit["excluded_single_symptom_pathologies"] = thin

    catalog = treatment.load_catalog(RAW / "pharmacotherapydb_v1.0_indications.tsv")
    disease_map = treatment.load_disease_map(REFERENCE / "disease_to_doid.csv")
    unmapped = set(table.index) - set(disease_map["condition"])
    if unmapped:
        raise SystemExit(
            "the disease map does not cover: " + ", ".join(sorted(unmapped))
            + "\nrun scripts/build_disease_map.py and review its output")
    return records, table, audit, catalog, disease_map, evidences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 repetitions instead of 10")
    ap.add_argument("--records", default="release_train_patients.zip",
                    help="patient file in data/raw used to estimate P(symptom | disease)")
    ap.add_argument("--limit", type=int, default=None, help="read only the first n records")
    ap.add_argument("--steps", default="", help="comma-separated subset of experiments to run")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild figures and tables from the CSVs already in results/raw")
    args = ap.parse_args()
    reps = 2 if args.quick else E.MAIN["reps"]

    raw_dir = ROOT / "results" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    records, table, audit, catalog, disease_map, evidences = load_sources(args.records, args.limit)
    Q, diseases, symptoms = data.as_arrays(table)
    labels = data.short_labels(evidences, symptoms)
    util = treatment.utility_table(catalog, disease_map)
    resolved = [r.condition for r in disease_map.itertuples()
                if r.doids and r.condition in set(table.index)]
    audit.update({
        "do_pathologies": int(len(table.index)),
        "do_resolved": int(len(resolved)),
        "pdb_pairs": int(len(catalog)),
        "pdb_diseases": int(catalog["doid_id"].nunique()),
        "pdb_drugs": int(catalog["drugbank_id"].nunique()),
        "pdb_mapped_diseases": int(util["disease"].nunique()),
        "pdb_mapped_pairs": int(len(util)),
        "pdb_mapped_drugs": int(util["drug"].nunique()),
    })
    (raw_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2))

    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    table.to_csv(processed / "knowledge_table_p_symptom_given_disease.csv")
    util.to_csv(processed / "treatment_utility.csv", index=False)
    treatment.mapping_table(catalog, disease_map).to_csv(
        processed / "disease_to_pharmacotherapydb_map.csv", index=False)
    evidences.loc[symptoms].assign(label=labels).to_csv(processed / "symptom_labels.csv")
    print(f"[data] {audit['diseases']} pathologies, {audit['symptoms']} symptoms, "
          f"{audit['records']:,} records ({time.time() - t0:.0f}s)")

    steps = [
        ("learning_curve", lambda: E.learning_curve(Q, reps=reps)),
        ("fidelity_grid", lambda: E.fidelity_grid(Q, reps=reps)),
        ("long_tail", lambda: E.long_tail(Q, reps=reps)),
        ("lambda_sweep", lambda: E.lambda_sweep(Q, reps=reps)),
        ("sensitivity", lambda: E.sensitivity(Q, reps=reps)),
        ("world_sensitivity", lambda: E.world_sensitivity(Q, reps=reps)),
        ("bigram_ablation", lambda: E.bigram_ablation(Q, reps=reps)),
    ]
    wanted = [w.strip() for w in args.steps.split(",") if w.strip()]
    if wanted:
        unknown = set(wanted) - {n for n, _ in steps}
        if unknown:
            raise SystemExit(f"unknown steps: {sorted(unknown)}")
        steps = [(n, f) for n, f in steps if n in wanted]
    if args.report_only:
        steps = []
    for name, fn in steps:
        t = time.time()
        out = fn()
        if isinstance(out, tuple):  # learning_curve also returns example probabilities
            out = out[0]
        out.to_csv(raw_dir / f"{name}.csv", index=False)
        print(f"[{name}] {len(out)} rows ({time.time() - t:.0f}s)")

    if args.report_only or not wanted:
        report.make_all(ROOT, Q, diseases, symptoms, labels, catalog, disease_map)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
