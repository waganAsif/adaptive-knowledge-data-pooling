# Sample-size-adaptive fusion of expert knowledge and scarce patient data for symptom-based diagnosis

Code and data for the paper

> **Sample-size-adaptive fusion of expert knowledge and scarce patient data for symptom-based diagnosis: Arithmetic versus geometric pooling**

Maintained by Asif Ali Wagan, Department of Computer Systems Engineering, Mehran University of Engineering & Technology, Jamshoro, Pakistan.

## The question

A diagnostic model has a disease-symptom knowledge table, which may be
incomplete, and only a handful of labelled patients per disease. Should the two
sources be combined, and if so how? We compare two pooling rules for Naive
Bayes likelihoods, each with a weight that fades as a disease accumulates cases:

* **Geometric (log-linear) pool**: averages log-probabilities.
* **Arithmetic pool**: averages probabilities. With an adaptive weight it is
  exactly a Dirichlet prior centred on the knowledge table (Proposition 1 in the paper).

## Main findings

Setting: 30% of the knowledge table's associations are missing, and patients
report about one unrelated symptom each. Accuracy is the mean over 10 repetitions.

| Training cases per disease | Data-only Naive Bayes | Logistic regression | Gradient boosting | Knowledge only | Geometric pool (adaptive) | **Arithmetic pool (adaptive)** |
|---:|---:|---:|---:|---:|---:|---:|
| 1   | 0.248 | 0.252 | 0.214 | 0.422 | 0.428 | **0.476** |
| 3   | 0.425 | 0.422 | 0.288 | 0.422 | 0.447 | **0.528** |
| 10  | 0.571 | 0.570 | 0.441 | 0.422 | 0.521 | **0.592** |
| 100 | 0.638 | **0.654** | 0.615 | 0.422 | 0.635 | 0.640 |

* Knowledge helps most when data are scarce, and the benefit is gone by about
  20 cases per disease; from 50 onwards logistic regression is ahead.
* The arithmetic pool beat the geometric pool at every sample size. A missing
  association acts as a veto that patient data cannot overturn (Proposition 2),
  costing the geometric pool up to 15.5 points at three cases per disease.
* Gradient boosting is the weakest data-driven model when data are scarce and
  overtakes the knowledge base only at ten cases per disease.
* Under long-tailed training data, accuracy on rare diseases (1-3 cases) rose
  from 0.178 (data-only Naive Bayes), 0.256 (logistic regression) and 0.173
  (gradient boosting) to 0.474.
* With a complete knowledge base the knowledge base alone is already about as
  good as any fusion, so benchmarks that test on cases drawn from the knowledge
  table cannot tell fusion methods apart.

Every number, table and figure the paper quotes is produced by
`scripts/run_all.py` and written to `results/`; `results/key_numbers.json` holds
them all, keyed by model and training size.

## Data

| Source | Use | DOI | Licence |
|---|---|---|---|
| DDXPlus (Fansi Tchango et al., 2022), 200,000 records of the training split | knowledge table $P(s \mid d)$ and simulation template | [10.6084/m9.figshare.20043374](https://doi.org/10.6084/m9.figshare.20043374) | CC-BY |
| PharmacotherapyDB 1.0 (Himmelstein et al., 2016) | treatment illustration | [10.6084/m9.figshare.3103054](https://doi.org/10.6084/m9.figshare.3103054) | CC0 1.0 |
| Human Disease Ontology, release 2026-11-30 | resolves each ICD-10 code to a Disease Ontology identifier | [10.5281/zenodo.24700058](https://doi.org/10.5281/zenodo.24700058) | CC0 1.0 |

DDXPlus records are synthetic. Every patient in it was generated from a medical
knowledge base, so no individual-level human data enters this study at any
point. Only the symptom evidences are used, because the likelihood of the paper
is a likelihood over symptoms, and of those only the 96 binary ones. The
categorical and multi-choice evidences qualify a symptom rather than assert one,
recording where a pain is felt and how it is characterized, so a patient who
reports pain answers them almost by definition and including them would set most
entries of the knowledge table to one. The knowledge table is the per-pathology mean of each symptom column,
so it states how often each symptom accompanies each pathology.

The treatment ranking is an illustration of how uncertainty propagates.
Utilities come from the physician-assigned category of each drug-disease pair
(disease-modifying 1, symptomatic 0.5, otherwise 0). The ranking ignores side
effects, contraindications, route, dosing and cost, and must not be used for
clinical decisions.

## Reproducing the paper

```bash
git clone https://github.com/waganAsif/adaptive-knowledge-data-pooling.git
cd adaptive-knowledge-data-pooling
pip install -r requirements.txt

python scripts/fetch_data.py            # verifies data/raw against CHECKSUMS.sha256
python scripts/run_all.py               # full run, 10 repetitions, about 14 minutes
python scripts/run_all.py --quick       # 2 repetitions, smoke test
python -m pytest -q                     # unit tests
```

Or open `notebooks/reproduce_paper.ipynb` in Jupyter and run all cells.

Every input is in `data/raw`, so nothing is downloaded. All seeds are fixed, so
`python scripts/run_all.py` on the pinned package versions in
`requirements.txt` reproduces the committed files in `results/`. The versions
the committed results were produced with are recorded in
`results/run_environment.json`. Scikit-learn does not guarantee identical
numerical output across versions, so the two scikit-learn baselines, logistic
regression and gradient boosting, are reproduced exactly only with the pinned
version.

`scripts/build_disease_map.py` regenerates the pathology-to-Disease-Ontology
candidates used by the treatment illustration; the reviewed result is tracked at
`data/reference/disease_to_doid.csv` and that file, not the script, is what the
analysis reads.

## Repository structure

```
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── data/
│   ├── raw/                       # downloaded sources, not in version control
│   ├── reference/                 # reviewed pathology-to-Disease-Ontology mapping
│   └── processed/                 # knowledge table, treatment utilities, symptom labels
├── src/kbfusion/
│   ├── data.py                    # loading the release, knowledge table, audit
│   ├── simulate.py                # simulated patients and incomplete knowledge bases
│   ├── models.py                  # all models + temperature scaling
│   ├── metrics.py                 # accuracy, ECE, NLL, Brier, paired tests
│   ├── treatment.py               # drug catalogue, disease mapping, ranking
│   ├── experiments.py             # every experiment in the paper (settings fixed in advance)
│   └── report.py                  # figures, LaTeX tables, key_numbers.json
├── scripts/
│   ├── fetch_data.py              # download the sources and record checksums
│   ├── build_disease_map.py       # propose the ICD-10 to Disease Ontology mapping
│   └── run_all.py                 # one command to reproduce everything
├── notebooks/reproduce_paper.ipynb
├── tests/
│   ├── test_core.py               # checks of the propositions, the loader and the audit
│   └── fixtures/                  # small format fixture so the tests need no download
└── results/
    ├── raw/                       # per-repetition results (CSV) + dataset_audit.json
    ├── tables/                    # Tables 2-6 (LaTeX + CSV)
    ├── figures/                   # Figures 2-5 (PDF + PNG)
    └── key_numbers.json           # every number quoted in the paper
```

## Where each item of the paper comes from

| Paper | File |
|---|---|
| Table 1 (notation) | written in the manuscript |
| Table 2 (data sources) | `results/tables/datasets.tex` |
| Treatment utilities and disease mapping | `data/processed/treatment_utility.csv`, `disease_to_pharmacotherapydb_map.csv` |
| Table 3 (accuracy vs. training size) | `results/tables/accuracy.tex`, `accuracy.csv`, `paired_tests.csv` |
| Table 4 (long-tailed data) | `results/tables/long_tail.tex`, `long_tail.csv` |
| Table 5 (calibration) | `results/tables/calibration.tex`, `calibration.csv` |
| Table 6 (sensitivity to kappa, eps) | `results/tables/sensitivity.tex`, `sensitivity_full.csv` |
| Figure 1 (framework) | TikZ in the LaTeX project |
| Figures 2-5 | `results/figures/fig2_learning_curves.pdf` ... `fig5_treatment_examples.pdf` |
| Numbers quoted in the text | `results/key_numbers.json` |

Figure styling in `report.py` uses 8.5 pt labels and a Times-metric serif face to
match the body text. If you change `figsize` or any `fontsize`, check the printed
sizes again.

## Using the models on your own data

```python
import numpy as np
from kbfusion import models

# K: diseases x symptoms knowledge table, K[d, s] = P(symptom s | disease d), 0 if not listed
# X: cases x symptoms binary matrix, y: disease index per case
model = models.DirichletPriorNB(kappa=10, eps=0.01).fit(X_train, y_train, K)

scaler = models.TemperatureScaler().fit(model.logits(X_calib), y_calib)
posterior = models.softmax_proba(scaler.transform(model.logits(X_new)))
```

## Citation

See `CITATION.cff`. Until the paper is published, please cite the repository.

## Licence

Code: MIT (see `LICENSE`). The input files in `data/raw` are redistributed
under their own licences, CC-BY for DDXPlus and CC0 1.0 for PharmacotherapyDB
and the Disease Ontology, with every source and DOI listed in
`data/raw/README.md`. The MIT licence covers the code only.
