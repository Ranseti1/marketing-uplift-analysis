"""Phase 4.1 automated regression tests for independent-review corrections.

Run: python -m pytest tests/test_heterogeneity.py
All tests operate strictly on the locked dev split; the test split is never loaded.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import heterogeneity as ht  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def isolate_heterogeneity_writes(tmp_path_factory):
    """Redirect SQLite and CSV writes into a temp sandbox so tests never mutate project files."""
    sandbox = tmp_path_factory.mktemp("phase4_isolated")
    orig_reports, orig_db, orig_assets = ht.REPORTS, ht.DB_FILE, ht.ASSETS
    ht.REPORTS = sandbox / "reports"
    ht.REPORTS.mkdir(parents=True, exist_ok=True)
    ht.DB_FILE = sandbox / "hillstrom.db"
    ht.DB_FILE.write_bytes(orig_db.read_bytes())
    ht.ASSETS = sandbox / "assets"
    ht.ASSETS.mkdir(parents=True, exist_ok=True)
    try:
        yield
    finally:
        ht.REPORTS, ht.DB_FILE, ht.ASSETS = orig_reports, orig_db, orig_assets


@pytest.fixture(scope="module")
def dev_meta():
    return ht.load_dev()


@pytest.fixture(scope="module")
def effects(dev_meta):
    return ht.module2_effects(dev_meta[0], dev_meta[1]["dims"])


@pytest.fixture(scope="module")
def matching(dev_meta):
    out, recon = ht.module4_preference_matching(dev_meta[0])
    assert recon["check_pass"]
    return out


@pytest.mark.integration
def test_dev_integrity_and_quintile_cuts(dev_meta):
    dev, meta = dev_meta
    assert len(dev) == 51200
    assert int(dev.conversion.sum()) == 463
    assert int(dev.visit.sum()) == 7521
    assert np.isclose(dev.spend.sum(), 52702.72, atol=1e-6)
    assert meta["quintile_cuts"] == {"q20": 50.49, "q40": 115.76, "q60": 211.38, "q80": 382.11}
    assert meta["quintile_cuts"] == meta["quintile_cuts_sql"]


@pytest.mark.integration
def test_did_direction_equals_d_m_minus_d_w(matching):
    expected = {"Visit": 0.05927722, "Conversion": 0.00415411, "RPU": 0.623718}
    expected_holm = {"Visit": 1.760235e-12, "Conversion": 0.130338, "RPU": 0.130338}
    for metric, exp in expected.items():
        d = matching[matching.metric == metric].set_index("quantity")
        d_m = float(d.loc["D_M (Mens Only: Mens-Womens)", "estimate"])
        d_w = float(d.loc["D_W (Womens Only: Mens-Womens)", "estimate"])
        did = float(d.loc["DID (D_M - D_W)", "estimate"])
        assert abs(did - (d_m - d_w)) < 1e-10, f"{metric}: DID != D_M - D_W"
        assert abs(did - exp) < 1e-5, f"{metric}: DID {did} != {exp}"
        # CI direction must follow the corrected sign
        assert d.loc["DID (D_M - D_W)", "ci_low"] < did < d.loc["DID (D_M - D_W)", "ci_high"]
        if metric == "Visit":
            assert d.loc["DID (D_M - D_W)", "ci_low"] > 0
        else:
            assert d.loc["DID (D_M - D_W)", "ci_low"] < 0 < d.loc["DID (D_M - D_W)", "ci_high"]
        assert abs(float(d.loc["DID (D_M - D_W)", "p_adj_holm"]) - expected_holm[metric]) < 1e-5


@pytest.mark.integration
def test_event_counts_are_purchase_counts_not_spend(effects):
    assert len(effects) == 198
    assert (effects.events_treat >= 0).all() and (effects.events_ctrl >= 0).all()
    assert (effects.events_treat <= effects.n_treat).all()
    assert (effects.events_ctrl <= effects.n_ctrl).all()
    q4_rpu = effects[(effects.dimension == "history_quintile") &
                     (effects.subgroup == "Q4") & (effects.metric == "RPU")]
    got = dict(zip(q4_rpu.comparison, zip(q4_rpu.events_treat, q4_rpu.events_ctrl)))
    assert got["Mens-Control"] == (65, 31)
    assert got["Womens-Control"] == (21, 31)
    assert got["Mens-Womens"] == (65, 21)
    for row in q4_rpu.itertuples():
        assert ("稀疏事件" in row.uncertainty_note) == (min(row.events_treat, row.events_ctrl) < 30)
    # RPU rows with <30 purchases in either arm must be flagged as sparse
    rpu = effects[effects.metric == "RPU"]
    sparse = rpu[np.minimum(rpu.events_treat, rpu.events_ctrl) < 30]
    assert len(sparse) == 34
    assert sparse.uncertainty_note.str.contains("稀疏事件").all()


@pytest.mark.integration
def test_logistic_marginal_did_matches_lpm(matching):
    logit, recon = ht.module6_logistic_sensitivity()
    assert recon["check_pass"] and recon["lpm_logit_did_max_abs_diff"] < 1e-9
    for metric in ("Visit", "Conversion"):
        lpm_did = float(matching[(matching.metric == metric) &
                                 (matching.quantity == "DID (D_M - D_W)")].estimate.iloc[0])
        logit_did = float(logit[(logit.metric == metric) &
                                (logit.quantity == "DID (D_M - D_W)")].estimate.iloc[0])
        assert abs(lpm_did - logit_did) < 1e-9
        # Logit interaction is on log-odds scale (negative OR<1) while probability-scale DID is positive
        assert float(logit[logit.metric == metric].logodds_interaction_beta.iloc[0]) < 0
        assert logit_did > 0


@pytest.mark.integration
def test_q4_posthoc_contrast_benchmarks(dev_meta):
    dev, meta = dev_meta
    _, res = ht.module7_q4_sensitivity(dev, meta)
    l_q4 = res["l_q"]["Q4"]
    assert abs(l_q4["estimate"] - 1.2572) < 1e-3
    assert abs(l_q4["se"] - 0.4200) < 1e-3
    assert abs(l_q4["ci_low"] - 0.4340) < 2e-3
    assert abs(l_q4["ci_high"] - 2.0803) < 2e-3
    assert abs(res["l_q_holm"]["Q4"] - 0.0138) < 1e-3
    for q in ("Q1", "Q2", "Q3", "Q5"):
        assert res["l_q_holm"][q] > 0.8
    boot = res["bootstrap"]
    assert boot["ci_low"] < boot["point"] < boot["ci_high"]
    assert boot["B"] == 10000
    assert 0.0 <= boot["empirical_share_le_0"] <= 1.0


@pytest.mark.integration
def test_primary_interaction_holm_unchanged(dev_meta):
    inter, summary = ht.module3_interactions(dev_meta[0])
    assert summary == {"primary_holm_significant": 1, "primary_holm_total": 3,
                       "exploratory_bh_significant": 1, "exploratory_bh_total": 18}
    prim = inter[inter.is_primary_rpu].set_index("dimension")
    assert abs(prim.loc["product_preference", "p_adj"] - 0.345590) < 1e-5
    assert abs(prim.loc["history_quintile", "p_adj"] - 0.047501) < 1e-5
    assert abs(prim.loc["recency_band", "p_adj"] - 0.497867) < 1e-5
