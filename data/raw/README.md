# Raw data

Every input behind the published results is kept in this folder, so a fresh
clone runs without downloading anything. `CHECKSUMS.sha256` records the SHA-256
of each file. Run `python scripts/fetch_data.py` to verify them, which also
re-fetches the two freely licensed sources if they are ever absent.

| File | Source | Licence |
|---|---|---|
| `ddxplus_train.csv.gz`, `release_evidences.json`, `release_conditions.json` | DDXPlus, Fansi Tchango et al. (2022), DOI [10.6084/m9.figshare.20043374](https://doi.org/10.6084/m9.figshare.20043374) | CC-BY |
| `pharmacotherapydb_v1.0_indications.tsv` | PharmacotherapyDB 1.0, `catalog/indications.tsv`, Himmelstein et al. (2016), DOI [10.6084/m9.figshare.3103054](https://doi.org/10.6084/m9.figshare.3103054); GitHub release v1.0 of `dhimmel/indications`, DOI [10.5281/zenodo.47664](https://doi.org/10.5281/zenodo.47664) | CC0 1.0 |
| `doid.obo` | Human Disease Ontology, `DiseaseOntology/HumanDiseaseOntology`, release 2026-11-30, DOI [10.5281/zenodo.24700058](https://doi.org/10.5281/zenodo.24700058) | CC0 1.0 |

## The DDXPlus records used here

`ddxplus_train.csv.gz` holds 200,000 records of the DDXPlus training split with
the two columns the analysis reads, `PATHOLOGY` and `EVIDENCES`. The published
release holds 1,025,602 training records; the full splits are available at the
DOI above and are redistributed here in reduced form under CC-BY, with
attribution as given in that row. The subset is what every number in the paper
was computed from, and `results/raw/dataset_audit.json` describes it: 48
pathologies after one single-symptom pathology is excluded, 197,923 records, 96
binary symptom evidences and 325 associations.

DDXPlus records are synthetic: every patient in it was generated from a medical
knowledge base rather than taken from a person, so no individual-level human
data enters this study at any point.

The Disease Ontology release is used only to resolve the ICD-10 code of each
pathology to a Disease Ontology identifier, so that the drug catalogue can be
matched; see `scripts/build_disease_map.py`.

Files are read exactly as distributed. No source file is edited in place.
