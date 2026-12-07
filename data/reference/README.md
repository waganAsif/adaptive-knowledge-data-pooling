# Reference tables

`disease_to_doid.csv` is the reviewed mapping from each pathology to Disease
Ontology identifiers, used only by the treatment illustration. It is kept here,
in version control, so that the mapping can be read and checked without running
anything.

Columns:

| Column | Meaning |
|---|---|
| `condition` | pathology name as it appears in the record table |
| `icd10` | ICD-10 code recorded for the pathology in the release |
| `doid` | zero or more Disease Ontology identifiers, separated by `;` |
| `note` | how the row was decided |

A pathology with an empty `doid` carries no treatment utility, which is the
correct outcome when the drug catalogue holds nothing for it.

`python scripts/build_disease_map.py` regenerates the candidates into
`disease_to_doid.candidates.csv` and marks every row that has no candidate or
more than one. Those rows need a decision before the file is copied here.
