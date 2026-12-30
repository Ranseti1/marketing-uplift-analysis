"""Phase 6.1 P0 baseline assertions: analytic B0 IPW, three budget baselines, Holm families."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SNAP = REPORTS / "phase6_before_6_1_fixes"


@pytest.fixture(scope="module")
def data():
    return {
        "res": json.loads((REPORTS / "phase6_results.json").read_text(encoding="utf-8")),
        "b": pd.read_csv(REPORTS / "phase6_budget_strategies.csv"),
        "b_old": pd.read_csv(SNAP / "phase6_budget_strategies.csv"),
        "comp": pd.read_csv(REPORTS / "phase6_comparisons.csv"),
        "comp_old": pd.read_csv(SNAP / "phase6_comparisons.csv"),
        "baselines": pd.read_csv(REPORTS / "phase6_1_budget_baselines.csv"),
        "manifest": json.loads((REPORTS / "phase6_model_manifest.json").read_text(encoding="utf-8")),
    }


@pytest.mark.portfolio
def test_b0_analytic_ipw_and_no_zeros(data):
    b, r = data["b"], data["res"]
    assert abs(r["b0_analytic_ipw_q20"] - 0.942286875) < 1e-6
    assert abs(r["v_ipw_p1"] - 1.3169) < 1e-3
    b0 = b[b.strategy == "B0__q20"].iloc[0]
    b1 = b[b.strategy == "B1__q20"].iloc[0]
    assert abs(b0.v_ipw - 0.942286875) < 1e-6
    assert abs(b1.v_ipw - 1.3464234375) < 1e-6
    assert abs(b1.ipw_diff_vs_b0 - 0.4041365625) < 1e-6
    assert abs(b0.v_dr - 0.9413870804) < 1e-6
    assert abs(b1.v_dr - 1.3439284158) < 1e-6
    assert abs(b1.uplift_vs_b0_dr - 0.4025413354) < 1e-6
    assert abs(b1.uplift_vs_p0_dr - 0.4967860368) < 1e-6
    b4c = b[b.strategy == "B4-C__q20"].iloc[0]
    assert abs(b4c.uplift_vs_p0_dr - (-0.0372167789)) < 1e-6
    for q in (10, 20, 30, 50):
        row = b[(b.strategy == f"B0__q{q}")].iloc[0]
        share = q / 100.0
        assert abs(row.v_ipw - (share * r["v_ipw_p1"] + (1 - share) * r["v_ipw_p0"])) < 1e-9
        assert abs(row.v_dr - (share * r["v_dr_p1"] + (1 - share) * r["v_dr_p0"])) < 1e-9
        assert pd.isna(row.n_matched) and pd.isna(row.action_share_T1)
        assert row.analytic_random_policy is True or bool(row.analytic_random_policy)


@pytest.mark.portfolio
def test_three_budget_baselines_and_transitivity(data):
    b, bl = data["b"], data["baselines"]
    tags = ("p0", "b0", "b1")
    cols = ("uplift_vs_{t}_dr", "se_vs_{t}", "ci_low_vs_{t}", "ci_high_vs_{t}",
            "p_vs_{t}", "dr_weighted_diff_vs_{t}", "ipw_diff_vs_{t}", "dr_sensitivity_diff_vs_{t}")
    for t in tags:
        for c in cols:
            assert c.format(t=t) in b.columns
            assert c.format(t=t) in bl.columns
    for _, r in bl.iterrows():
        assert r.transitivity_p0_eq_b0_plus_b0_minus_p0 < 1e-9
        assert r.transitivity_p0_eq_b1_plus_b1_minus_p0 < 1e-9
    # Old mislabeled column was actually vs B0; new semantics differ
    old_b1 = data["b_old"][data["b_old"].strategy == "B1__q20"].iloc[0]
    new_b1 = b[b.strategy == "B1__q20"].iloc[0]
    assert abs(old_b1.uplift_vs_p0_dr - new_b1.uplift_vs_b0_dr) < 1e-9
    assert abs(new_b1.uplift_vs_p0_dr - 0.4967860368) < 1e-6


@pytest.mark.portfolio
def test_holm_groups_and_primary_unchanged(data):
    comp, old = data["comp"], data["comp_old"]
    prim = comp[comp.primary]
    prim_old = old[old.primary]
    assert len(prim) == 9
    assert np.allclose(prim.diff_dr.to_numpy(), prim_old.diff_dr.to_numpy(), atol=1e-12)
    assert np.allclose(prim.p_holm.to_numpy(), prim_old.p_holm.to_numpy(), atol=1e-12)
    for b4 in ("B4-A", "B4-B", "B4-C"):
        fam = comp[comp.family == f"B_secondary_{b4}_vs_prob"]
        assert len(fam) == 2
        assert fam.p_holm.notna().all()
        assert fam.p_holm_sensitivity_pooled.notna().all()
    a_sec = comp[comp.family.str.startswith("A_secondary_")]
    assert len(a_sec) == 5
    assert a_sec.p_holm_sensitivity_pooled.notna().all()
    assert len(comp) == 38


@pytest.mark.integration
def test_frozen_artifacts_unchanged(data):
    expected = data["res"]["phase6_1"]["frozen_sha256"]
    for fn, sha in expected.items():
        assert hashlib.sha256((REPORTS / fn).read_bytes()).hexdigest() == sha
    m = data["manifest"]
    assert m["models"]["M4-P_A_spend"]["params"]["alpha_base"] == 1000
    assert m["models"]["M4-P_A_spend"]["params"]["alpha_int"] == 1000000
    assert m["models"]["M6-L_A_spend"]["params"]["alpha_by_arm"] == {"0": 3000, "1": 100000, "2": 30000}
