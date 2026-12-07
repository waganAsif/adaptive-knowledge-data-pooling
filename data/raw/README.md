# Raw data

Nothing in this folder except this file and `CHECKSUMS.sha256` is kept in
version control. Run `python scripts/fetch_data.py` to download everything and
to record the SHA-256 of each file, which pins the exact bytes behind the
published results.

| File | Source | Licence |
|---|---|---|
| `release_evidences.json`, `release_conditions.json`, `release_train_patients.zip`, `release_validate_patients.zip`, `release_test_patients.zip` | DDXPlus, Fansi Tchango et al. (2022), DOI [10.6084/m9.figshare.20043374](https://doi.org/10.6084/m9.figshare.20043374) | CC-BY |
| `pharmacotherapydb_v1.0_indications.tsv` | PharmacotherapyDB 1.0, `catalog/indications.tsv`, Himmelstein et al. (2016), DOI [10.6084/m9.figshare.3103054](https://doi.org/10.6084/m9.figshare.3103054); GitHub release v1.0 of `dhimmel/indications`, DOI [10.5281/zenodo.47664](https://doi.org/10.5281/zenodo.47664) | CC0 1.0 |
| `doid.obo` | Human Disease Ontology, `DiseaseOntology/HumanDiseaseOntology`, release 2026-11-30, DOI [10.5281/zenodo.24700058](https://doi.org/10.5281/zenodo.24700058) | CC0 1.0 |

DDXPlus records are synthetic: every patient in it was generated from a medical
knowledge base rather than taken from a person, so no individual-level human
data enters this study at any point. The Disease Ontology release is used only
to resolve the ICD-10 code of each pathology to a Disease Ontology identifier,
so that the drug catalogue can be matched; see `scripts/build_disease_map.py`.

Files are read exactly as distributed. No source file is edited in place.
