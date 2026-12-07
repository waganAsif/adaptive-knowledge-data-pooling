"""Fast checks of the claims the paper relies on. Run with:  python -m pytest -q

The data checks use the fixture in tests/fixtures, so they run without any
download. Checks that need the drug catalogue are skipped when data/raw has not
been populated by scripts/fetch_data.py.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kbfusion import data, models as M, simulate, treatment  # noqa: E402

RAW = ROOT / "data" / "raw"
FIX = Path(__file__).resolve().parent / "fixtures"
CATALOG_FILE = RAW / "pharmacotherapydb_v1.0_indications.tsv"
needs_catalog = pytest.mark.skipif(not CATALOG_FILE.exists(),
                                   reason="run scripts/fetch_data.py first")


def _toy(seed=0):
    rng = np.random.default_rng(seed)
    C, F = 4, 12
    K = (rng.random((C, F)) < 0.4) * rng.uniform(0.05, 1.0, (C, F))
    K[:, 0] = np.maximum(K[:, 0], 0.9)
    X = (rng.random((40, F)) < 0.3).astype(float)
    X[X.sum(1) == 0, 0] = 1
    y = np.repeat(np.arange(C), 10)
    return K, X, y


def _fixture(**kw):
    evidences = data.load_evidences(FIX / "release_evidences.json")
    conditions = data.load_conditions(FIX / "release_conditions.json")
    records = data.load_records(FIX / "release_patients.csv", evidences, conditions, **kw)
    return evidences, conditions, records


# ------------------------------------------------------------------ the data
def test_records_are_binary_and_labelled():
    evidences, conditions, records = _fixture()
    symptoms = [c for c in records.columns if c != data.DIAGNOSIS]
    assert len(records) == 900 and records[data.DIAGNOSIS].nunique() == 6
    # antecedents and the non-binary evidences are both excluded by default
    assert len(symptoms) == 10 and set(symptoms).isdisjoint({"E_13", "E_14", "E_11", "E_12"})
    assert set(np.unique(records[symptoms].values)) <= {0, 1}
    assert "GERD" in set(records[data.DIAGNOSIS])


def test_nonbinary_handling_and_antecedents():
    _, _, drop = _fixture()
    _, _, collapse = _fixture(nonbinary="collapse")
    _, _, expand = _fixture(nonbinary="expand")
    _, _, withanc = _fixture(include_antecedents=True)
    n = lambda f: len([c for c in f.columns if c != data.DIAGNOSIS])  # noqa: E731
    assert n(drop) == 10          # the default: the two non-binary symptoms are gone
    assert n(collapse) == 12      # each is one present/absent column
    assert n(expand) == 16        # each answered value is its own column
    assert n(withanc) == 12       # the two antecedents are added to the default 10


def test_knowledge_table_is_the_group_mean():
    _, _, records = _fixture()
    table = data.knowledge_table(records)
    assert list(table.index) == sorted(table.index)
    assert table.values.min() >= 0 and table.values.max() <= 1
    one = records[records[data.DIAGNOSIS] == "GERD"]
    assert np.isclose(table.loc["GERD", "E_4"], one["E_4"].mean())
    Q, diseases, symptoms = data.as_arrays(table)
    assert Q.shape == (len(diseases), len(symptoms))


def test_audit_reports_what_the_paper_quotes():
    _, _, records = _fixture()
    audit = data.audit_records(records)
    for key in ("records", "diseases", "symptoms", "unique_patterns", "associations",
                "frequency_min", "frequency_median", "frequency_max",
                "profile_size_min", "profile_size_max", "records_per_disease_min"):
        assert key in audit
    assert audit["records"] == 900 and audit["diseases"] == 6 and audit["symptoms"] == 10
    assert 0 < audit["frequency_min"] <= audit["frequency_median"] <= audit["frequency_max"] <= 1


def test_short_labels_are_readable():
    evidences, _, records = _fixture()
    symptoms = [c for c in records.columns if c != data.DIAGNOSIS]
    labels = data.short_labels(evidences, symptoms)
    assert len(labels) == len(set(labels)) == len(symptoms)
    assert labels[symptoms.index("E_1")] == "cough"
    assert labels[symptoms.index("E_4")] == "heartburn"
    assert all(len(s) <= 42 and not s.endswith("?") for s in labels)


def test_prune_applies_a_floor_and_refuses_to_empty_a_disease():
    _, _, records = _fixture()
    table = data.knowledge_table(records)
    assert data.prune(table).shape == table.shape
    thinner = data.prune(table, min_frequency=0.1)
    assert thinner.shape[1] <= table.shape[1]
    assert (thinner.values[thinner.values > 0] >= 0.1).all()
    assert (thinner > 0).sum(axis=1).min() >= 1
    # a floor that would leave a disease with no symptom at all is an error, not a silent drop
    with pytest.raises(ValueError, match="fewer than"):
        data.prune(table, min_frequency=0.5)


# ------------------------------------------------------------- the propositions
def test_dirichlet_prior_equals_adaptive_linear_pool():
    """Proposition 1: the Dirichlet posterior mean is a convex mix of data and knowledge."""
    K, X, y = _toy()
    kappa, alpha, eps = 10.0, 0.5, 1e-2
    model = M.DirichletPriorNB(kappa=kappa, alpha=alpha, eps=eps).fit(X, y, K)
    counts = np.vstack([X[y == c].sum(0) for c in range(K.shape[0])])
    N = counts.sum(1, keepdims=True)
    Lbar = X.sum(1).mean()
    F = K.shape[1]
    omega = kappa * Lbar / (N + kappa * Lbar + alpha * F)
    thetaD = (counts + alpha) / (N + alpha * F)
    thetaK = np.exp(M.kb_log_likelihood(K, eps))
    assert np.allclose(np.exp(model.L_), (1 - omega) * thetaD + omega * thetaK)


def test_geometric_pool_bound():
    """Proposition 2(b): upper bound on how far the geometric pool falls below the data."""
    K, X, y = _toy(1)
    eps, alpha, w = 1e-3, 0.5, 0.5
    model = M.PooledNB("geometric", lam=w, alpha=alpha, eps=eps).fit(X, y, K)
    counts = np.vstack([X[y == c].sum(0) for c in range(K.shape[0])])
    thetaD = (counts + alpha) / (counts.sum(1, keepdims=True) + alpha * K.shape[1])
    thetaK = np.exp(M.kb_log_likelihood(K, eps))
    tv = 0.5 * np.abs(thetaD - thetaK).sum(1, keepdims=True)
    lhs = model.L_ - np.log(thetaD)
    rhs = w * (np.log(thetaK) - np.log(thetaD)) - np.log(1 - tv)
    assert np.all(lhs <= rhs + 1e-9)


def test_arithmetic_pool_lower_bound():
    """Proposition 2(a): the arithmetic pool never drops far below the data estimate."""
    K, X, y = _toy(2)
    kappa = 10.0
    model = M.PooledNB("arithmetic", kappa=kappa, eps=1e-6).fit(X, y, K)
    counts = np.vstack([X[y == c].sum(0) for c in range(K.shape[0])])
    thetaD = (counts + 0.5) / (counts.sum(1, keepdims=True) + 0.5 * K.shape[1])
    w = model.w_[:, None]
    assert np.all(model.L_ >= np.log(thetaD) + np.log(1 - w) - 1e-12)


def test_temperature_scaler_recovers_temperature():
    rng = np.random.default_rng(3)
    z = rng.normal(0, 3, (4000, 5))
    p = np.exp(z / 2.0) / np.exp(z / 2.0).sum(1, keepdims=True)
    y = np.array([rng.choice(5, p=row) for row in p])
    ts = M.TemperatureScaler().fit(z, y)
    assert abs(ts.T_ - 2.0) < 0.15


def test_baselines_return_one_score_per_disease():
    """Data-driven baselines must score every disease, including ones absent from training."""
    K, X, y = _toy()
    keep = y < 3  # disease 3 has no training cases
    for model in (M.LogisticData(), M.GradientBoostingData()):
        z = model.fit(X[keep], y[keep], K).logits(X)
        assert z.shape == (X.shape[0], K.shape[0])
        assert np.all(np.isfinite(z))
        assert np.all(z[:, 3] < z[:, :3].min(axis=1))


# ------------------------------------------------------------------ simulation
def test_simulation_is_reproducible():
    _, _, records = _fixture()
    Q, _, _ = data.as_arrays(data.knowledge_table(records))
    world = simulate.World(Q)
    a = world.sample(3, np.random.default_rng(7))[0]
    b = world.sample(3, np.random.default_rng(7))[0]
    assert np.array_equal(a, b) and a.sum(1).min() >= 2


def test_knowledge_base_removes_only_listed_associations():
    _, _, records = _fixture()
    Q, _, _ = data.as_arrays(data.knowledge_table(records))
    world = simulate.World(Q)
    K = world.knowledge_base(0.3, np.random.default_rng(1))
    assert np.all((K > 0) <= (Q > 0))
    assert (K > 0).sum() < (Q > 0).sum()
    assert np.all((K > 0).sum(axis=1) >= 1)


# ------------------------------------------------------------------- treatment
def test_disease_map_rejects_bad_input(tmp_path):
    good = treatment.load_disease_map(FIX / "disease_to_doid.csv")
    assert len(good) == 6 and good["doids"].map(len).max() == 1

    bad = (FIX / "disease_to_doid.csv").read_text().replace("DOID:2841", "2841")
    p = tmp_path / "bad.csv"
    p.write_text(bad)
    with pytest.raises(ValueError, match="not DO identifiers"):
        treatment.load_disease_map(p)

    rows = (FIX / "disease_to_doid.csv").read_text().splitlines()
    p2 = tmp_path / "dup.csv"
    p2.write_text("\n".join(rows + [rows[1]]) + "\n")
    with pytest.raises(ValueError, match="duplicate conditions"):
        treatment.load_disease_map(p2)


@needs_catalog
def test_treatment_catalogue_and_utilities():
    catalog = treatment.load_catalog(CATALOG_FILE)
    assert len(catalog) == 1388 and catalog["doid_id"].nunique() == 97
    dmap = treatment.load_disease_map(FIX / "disease_to_doid.csv")
    util = treatment.utility_table(catalog, dmap)
    assert util["utility"].between(0, 1).all() and (util["utility"] > 0).all()
    assert set(util["disease"]) <= set(dmap["condition"])
    row = util[(util["disease"] == "Bronchospasm / acute asthma exacerbation")
               & (util["drug"] == "Aminophylline")]
    assert np.isclose(row["utility"].item(), 1.0)  # disease-modifying for asthma
    assert "GERD" not in set(util["disease"])      # deliberately unmatched in the fixture
    table = treatment.mapping_table(catalog, dmap)
    assert len(table) == 6 and table["icd10"].ne("").all()


def test_expected_utility_ranking():
    U = np.array([[1.0, 0.5, 0.0], [0.0, 0.5, 1.0]])
    p = np.array([0.6, 0.4])
    ranked = treatment.rank_treatments(p, U, ["a", "b", "c"], top=3)
    assert [d for d, _ in ranked] == ["a", "b", "c"]
    assert np.isclose(ranked[1][1], 0.5)
