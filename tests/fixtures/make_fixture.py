"""Generate the small fixture that lets the test suite run without any download.

    python tests/fixtures/make_fixture.py

The fixture imitates the file format of the corpus (evidence catalogue,
condition catalogue, patient records) at a size that fits in version control.
It is a format fixture only: the conditions, symptoms and frequencies in it are
invented here and have nothing to do with the data used in the paper.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RECORDS_PER_CONDITION = 150

# ICD-10 codes are real, so that the mapping script can be exercised end to end.
CONDITIONS = {
    "Bronchospasm / acute asthma exacerbation": ("Bronchospasm / acute asthma exacerbation", "J45"),
    "Acute COPD exacerbation / infection": ("Acute COPD exacerbation / infection", "j44.1"),
    "Anemia": ("Anemia", "D64.9"),
    "GERD": ("GERD", "K21"),
    "Pneumonia": ("Pneumonia", "j17, j18"),
    "Pericarditis": ("Pericarditis", "I30"),
}

EVIDENCES = {
    "E_1": ("Do you have a cough?", False, "B"),
    "E_2": ("Do you have shortness of breath?", False, "B"),
    "E_3": ("Do you have chest tightness?", False, "B"),
    "E_4": ("Do you have heartburn?", False, "B"),
    "E_5": ("Do you have a sore throat?", False, "B"),
    "E_6": ("Do you have a headache?", False, "B"),
    "E_7": ("Is your skin much paler than usual?", False, "B"),
    "E_8": ("Do you have a fever?", False, "B"),
    "E_9": ("Do you constantly feel fatigued?", False, "B"),
    "E_10": ("Do you cough up coloured sputum?", False, "B"),
    "E_11": ("How intense is the pain?", False, "C"),
    "E_12": ("Where is the pain located?", False, "M"),
    "E_13": ("Do you smoke?", True, "B"),
    "E_14": ("Is there a family history of this condition?", True, "B"),
}

# hidden P(evidence | condition) used to draw the records
PROFILE = {
    "Bronchospasm / acute asthma exacerbation": {"E_1": 0.85, "E_2": 0.80, "E_3": 0.55,
                                                 "E_10": 0.20, "E_11": 0.30, "E_12": 0.25,
                                                 "E_13": 0.40},
    "Acute COPD exacerbation / infection": {"E_1": 0.90, "E_2": 0.75, "E_10": 0.65,
                                            "E_11": 0.20, "E_13": 0.70},
    "Anemia": {"E_7": 0.35, "E_9": 0.30, "E_2": 0.20, "E_11": 0.15, "E_14": 0.45},
    "GERD": {"E_4": 0.90, "E_3": 0.45, "E_1": 0.25, "E_5": 0.30, "E_11": 0.50,
             "E_12": 0.40, "E_13": 0.25},
    "Pneumonia": {"E_1": 0.90, "E_8": 0.80, "E_2": 0.60, "E_10": 0.55, "E_3": 0.35,
                  "E_11": 0.25, "E_12": 0.30},
    "Pericarditis": {"E_3": 0.80, "E_2": 0.50, "E_8": 0.40, "E_6": 0.20, "E_11": 0.60,
                     "E_12": 0.45},
}

CATEGORICAL_VALUES = {"E_11": ["V_1", "V_2", "V_3"], "E_12": ["V_4", "V_5", "V_6"]}


def write_catalogues() -> None:
    evidences = {}
    for key, (question, antecedent, kind) in EVIDENCES.items():
        entry = {"name": key, "code_question": key, "question_fr": question,
                 "question_en": question, "is_antecedent": antecedent,
                 "data_type": kind, "default_value": 0}
        if kind in {"C", "M"}:
            entry["possible-values"] = CATEGORICAL_VALUES[key]
            entry["value_meaning"] = {v: {"en": f"{question} {v}", "fr": f"{question} {v}"}
                                      for v in CATEGORICAL_VALUES[key]}
        evidences[key] = entry
    (HERE / "release_evidences.json").write_text(json.dumps(evidences, indent=1))

    conditions = {}
    for key, (name, icd10) in CONDITIONS.items():
        conditions[key] = {"condition_name": key, "cond-name-fr": name, "cond-name-eng": name,
                           "icd10-id": icd10, "severity": 3,
                           "symptoms": {e: {} for e, p in PROFILE[key].items()
                                        if not EVIDENCES[e][1]},
                           "antecedents": {e: {} for e, p in PROFILE[key].items()
                                           if EVIDENCES[e][1]}}
    (HERE / "release_conditions.json").write_text(json.dumps(conditions, indent=1))


def write_records(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    for key in CONDITIONS:
        for _ in range(RECORDS_PER_CONDITION):
            tokens = []
            for evidence, p in PROFILE[key].items():
                if rng.random() < p:
                    if evidence in CATEGORICAL_VALUES:
                        value = rng.choice(CATEGORICAL_VALUES[evidence])
                        tokens.append(f"{evidence}_@_{value}")
                    else:
                        tokens.append(evidence)
            if not tokens:
                tokens = [next(iter(PROFILE[key]))]
            rows.append({"AGE": int(rng.integers(18, 85)),
                         "SEX": str(rng.choice(["M", "F"])),
                         "PATHOLOGY": key,
                         "EVIDENCES": repr(tokens),
                         "INITIAL_EVIDENCE": tokens[0].split("_@_")[0],
                         "DIFFERENTIAL_DIAGNOSIS": repr([[key, 1.0]])})
    pd.DataFrame(rows).to_csv(HERE / "release_patients.csv", index=False)


def write_disease_map() -> None:
    rows = [{"condition": "Acute COPD exacerbation / infection", "icd10": "j44.1",
             "doid": "DOID:3083", "note": "fixture"},
            {"condition": "Anemia", "icd10": "D64.9", "doid": "DOID:2355", "note": "fixture"},
            {"condition": "Bronchospasm / acute asthma exacerbation", "icd10": "J45",
             "doid": "DOID:2841", "note": "fixture"},
            {"condition": "GERD", "icd10": "K21", "doid": "", "note": "fixture, unmatched"},
            {"condition": "Pericarditis", "icd10": "I30", "doid": "", "note": "fixture, unmatched"},
            {"condition": "Pneumonia", "icd10": "j17, j18", "doid": "",
             "note": "fixture, unmatched"}]
    pd.DataFrame(rows).to_csv(HERE / "disease_to_doid.csv", index=False)


if __name__ == "__main__":
    write_catalogues()
    write_records()
    write_disease_map()
    print(f"fixture written to {HERE}")
