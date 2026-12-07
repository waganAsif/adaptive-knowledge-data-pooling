"""Loading the DDXPlus release and building the disease-symptom knowledge table.

DDXPlus (Fansi Tchango et al., 2022; DOI 10.6084/m9.figshare.20043374, CC-BY)
is a synthetic corpus of about 1.3 million patient records covering 49
pathologies and 223 evidences, of which 110 are symptoms and 113 are
antecedents. Three files are used here:

``release_evidences.json``
    one entry per evidence, with ``question_en``, ``is_antecedent`` and
    ``data_type`` (``B`` binary, ``C`` categorical, ``M`` multi-choice);

``release_conditions.json``
    one entry per pathology, with ``cond-name-eng`` and ``icd10-id``;

``release_{train,validate,test}_patients``
    one row per record, with ``PATHOLOGY`` and ``EVIDENCES``. A binary evidence
    appears in ``EVIDENCES`` as its own name, a categorical or multi-choice
    evidence as ``name_@_value``.

Only the binary symptom evidences are used. The categorical and multi-choice
evidences qualify a symptom rather than assert one: they record where a pain is
felt, how it is characterized, how intense it is. They are therefore not part of
a likelihood over symptom presence, and including them would also make the
knowledge table nearly deterministic, because a patient who reports pain answers
the pain questions almost by definition. The resulting frame has one row per
record, one binary column per symptom, and a ``diagnosis`` column.

Both the original release and the English release are accepted. Evidence and
pathology keys differ between them (the English release uses codes such as
``E_130``), so columns are named by the evidence key and readable labels are
provided separately by :func:`symptom_labels`.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

DIAGNOSIS = "diagnosis"
_VALUE_SEP = "_@_"


# --------------------------------------------------------------- catalogues
def load_evidences(path: str | Path) -> pd.DataFrame:
    """Read ``release_evidences.json``.

    Returns one row per evidence, indexed by the evidence key, with columns
    ``question`` (English question text), ``is_antecedent`` and ``data_type``.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for key, e in raw.items():
        rows.append({
            "evidence": key,
            "question": (e.get("question_en") or e.get("question_fr") or key).strip(),
            "is_antecedent": bool(e.get("is_antecedent", False)),
            "data_type": str(e.get("data_type", "B")).strip().upper(),
        })
    out = pd.DataFrame(rows).set_index("evidence").sort_index()
    if out.empty:
        raise ValueError(f"no evidences found in {path}")
    return out


def load_conditions(path: str | Path) -> pd.DataFrame:
    """Read ``release_conditions.json``.

    Returns one row per pathology, indexed by the key used in ``PATHOLOGY``,
    with columns ``condition`` (English name), ``icd10`` and ``severity``.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for key, c in raw.items():
        icd = c.get("icd10-id", "")
        rows.append({
            "pathology": key,
            "condition": (c.get("cond-name-eng") or c.get("condition_name") or key).strip(),
            "icd10": (icd if isinstance(icd, str) else "; ".join(map(str, icd))).strip(),
            "severity": c.get("severity", np.nan),
        })
    out = pd.DataFrame(rows).set_index("pathology").sort_index()
    if out.empty:
        raise ValueError(f"no pathologies found in {path}")
    return out


# ------------------------------------------------------------------ records
def _parse_evidence_list(cell) -> list[str]:
    if isinstance(cell, (list, tuple)):
        return [str(v) for v in cell]
    s = "" if cell is None else str(cell).strip()
    if not s or s in {"[]", "nan"}:
        return []
    try:
        parsed = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        parsed = [t.strip(" '\"[]") for t in s.split(",")]
    if isinstance(parsed, (list, tuple, set)):
        return [str(v) for v in parsed]
    return [str(parsed)]


def _evidence_key(token: str) -> str:
    return token.split(_VALUE_SEP, 1)[0]


def load_records(path: str | Path, evidences: pd.DataFrame, conditions: pd.DataFrame,
                 include_antecedents: bool = False, nonbinary: str = "drop",
                 limit: int | None = None) -> pd.DataFrame:
    """Read a DDXPlus patient file into a binary record table.

    ``path`` may be a ``.csv``, a ``.csv.gz`` or the ``.zip`` as distributed, and
    needs only the ``PATHOLOGY`` and ``EVIDENCES`` columns. ``nonbinary`` decides
    what happens to the categorical and multi-choice evidences: ``drop`` (the
    default, they are not symptoms in the sense modelled here), ``collapse`` (one
    present/absent column each, which makes most frequencies 1) or ``expand``
    (one column per answered value). ``limit`` reads only the first n rows.
    """
    if nonbinary not in {"collapse", "expand", "drop"}:
        raise ValueError("nonbinary must be collapse, expand or drop")
    frame = pd.read_csv(path, nrows=limit)
    for col in ("PATHOLOGY", "EVIDENCES"):
        if col not in frame.columns:
            raise ValueError(f"not a DDXPlus patient file, missing column {col}")

    keep = evidences if include_antecedents else evidences[~evidences["is_antecedent"]]
    binary = set(keep.index[keep["data_type"] == "B"])
    other = set(keep.index[keep["data_type"] != "B"])
    if nonbinary == "drop":
        other = set()
    allowed = binary | other

    lists = frame["EVIDENCES"].map(_parse_evidence_list)
    columns: dict[str, int] = {}
    rows: list[list[int]] = []
    for tokens in lists:
        present = []
        for token in tokens:
            key = _evidence_key(token)
            if key not in allowed:
                continue
            name = token if (nonbinary == "expand" and key in other) else key
            idx = columns.get(name)
            if idx is None:
                idx = columns[name] = len(columns)
            present.append(idx)
        rows.append(present)

    # every allowed binary evidence gets a column even if never reported
    for key in sorted(binary | (other if nonbinary == "collapse" else set())):
        columns.setdefault(key, len(columns))

    order = sorted(columns, key=lambda c: columns[c])
    X = np.zeros((len(rows), len(order)), dtype=np.int8)
    for i, present in enumerate(rows):
        if present:
            X[i, present] = 1
    out = pd.DataFrame(X, columns=order)
    labels = conditions["condition"]
    out[DIAGNOSIS] = [labels.get(p, p) for p in frame["PATHOLOGY"].astype(str)]
    return out


def symptom_labels(evidences: pd.DataFrame, columns) -> list[str]:
    """Readable English labels for the symptom columns, for figures and tables."""
    question = evidences["question"]
    out = []
    for c in columns:
        key = _evidence_key(str(c))
        label = question.get(key, key)
        value = str(c).split(_VALUE_SEP, 1)[1] if _VALUE_SEP in str(c) else ""
        out.append(f"{label} [{value}]" if value else label)
    return out


# -------------------------------------------------------- knowledge and audit
def knowledge_table(records: pd.DataFrame) -> pd.DataFrame:
    """Disease x symptom table of P(symptom | disease) from the record table."""
    symptoms = [c for c in records.columns if c != DIAGNOSIS]
    table = records.groupby(DIAGNOSIS)[symptoms].mean()
    return table.loc[sorted(table.index)]


def audit_records(records: pd.DataFrame) -> dict:
    """Facts about the record table and the knowledge table that the paper reports."""
    symptoms = [c for c in records.columns if c != DIAGNOSIS]
    patterns = records[symptoms].astype(np.int8).astype(str).agg("".join, axis=1)
    per_pattern = records.assign(_p=patterns).groupby("_p")[DIAGNOSIS].nunique()
    table = knowledge_table(records)
    profile = (table > 0).sum(axis=1)
    nonzero = table.values[table.values > 0]
    counts = records[DIAGNOSIS].value_counts()
    return {
        "records": int(len(records)),
        "diseases": int(records[DIAGNOSIS].nunique()),
        "symptoms": int(len(symptoms)),
        "unique_patterns": int(patterns.nunique()),
        "patterns_shared_by_two_diseases": int((per_pattern > 1).sum()),
        "records_per_disease_min": int(counts.min()),
        "records_per_disease_median": int(counts.median()),
        "records_per_disease_max": int(counts.max()),
        "profile_size_min": int(profile.min()),
        "profile_size_mean": float(profile.mean()),
        "profile_size_max": int(profile.max()),
        "associations": int((table.values > 0).sum()),
        "frequency_min": float(nonzero.min()),
        "frequency_median": float(np.median(nonzero)),
        "frequency_max": float(nonzero.max()),
        "frequency_below_0.3": int((nonzero < 0.3).sum()),
    }


def as_arrays(table: pd.DataFrame):
    """Return (Q, diseases, symptoms) with Q as a float array."""
    return table.values.astype(float), list(table.index), list(table.columns)


def prune(table: pd.DataFrame, min_frequency: float = 0.0, min_symptoms: int = 1) -> pd.DataFrame:
    """Drop associations below ``min_frequency`` and symptoms no disease shows.

    A frequency floor keeps the table readable without changing any conclusion;
    the default floor of zero leaves the table untouched.
    """
    t = table.copy()
    if min_frequency > 0:
        t = t.where(t >= min_frequency, 0.0)
    t = t.loc[:, (t > 0).sum(axis=0) > 0]
    thin = (t > 0).sum(axis=1) < min_symptoms
    if thin.any():
        raise ValueError(f"diseases with fewer than {min_symptoms} symptoms: {list(t.index[thin])}")
    return t


# ------------------------------------------------------------------- display
_LEAD = ("do you have ", "do you ", "are you ", "have you ", "did you ", "does ",
         "is your ", "are your ", "have your ", "was there ", "is there ",
         "do you feel ", "have you had ")


def short_labels(evidences: pd.DataFrame, columns) -> list[str]:
    """Short labels for figures, from the English question of each evidence.

    DDXPlus states every evidence as a question put to the patient. A label is
    the question with its leading interrogative phrase, any leading article and
    the question mark removed, cut to 38 characters on a word boundary. Labels
    are only for display; nothing in the models depends on them.
    """
    full = symptom_labels(evidences, columns)
    out, seen = [], {}
    for text in full:
        s = text.strip().rstrip("?").strip()
        low = s.lower()
        for lead in sorted(_LEAD, key=len, reverse=True):
            if low.startswith(lead):
                s, low = s[len(lead):], low[len(lead):]
                break
        for article in ("a ", "an ", "the ", "any "):
            if low.startswith(article):
                s = s[len(article):]
                break
        s = s.split(",")[0].strip() or text.strip()
        if len(s) > 38:
            cut = s[:38].rsplit(" ", 1)[0]
            s = (cut or s[:38]).rstrip() + "..."
        seen[s] = seen.get(s, 0) + 1
        out.append(s if seen[s] == 1 else f"{s} ({seen[s]})")
    return out
