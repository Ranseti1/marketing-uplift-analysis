"""Phase 6.1 P1 diagnostics assertions: purchase events, equivalence, exploratory bootstrap, B4-C."""
from __future__ import annotations

import pytest

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
ASSETS = ROOT / "assets"


@pytest.mark.portfolio
def test_relevant_purchase_event_breakdown():
    comp = pd.read_csv(REPORTS / "phase6_comparisons.csv")
    for c in ("n_changed_decisions", "n_changed_purchases_all", "n_changed_purchases_relevant",
              "n_changed_purchases_policy_a", "n_changed_purchases_policy_b",
              "n_changed_purchases_other_arm", "identical_actions", "equivalent_policy_group"):
        assert c in comp.columns
    cases = {
        ("P5__M7-A_TwoPart", "P1"): (1918, 19, 14),
        ("B4-A__q20", "B1__q20"): (1520, 26, 17),
        ("B4-B__q20", "B1__q20"): (1880, 21, 16),
        ("B4-C__q20", "B1__q20"): (4996, 52, 32),
    }
    for (a, b), (nd, nall, nrel) in cases.items():
        r = comp[(comp.strategy_a == a) & (comp.strategy_b == b)].iloc[0]
        assert int(r.n_changed_decisions) == nd
        assert int(r.n_changed_purchases_all) == nall
        assert int(r.n_changed_purchases_relevant) == nrel
        assert int(r.n_changed_purchases_policy_a + r.n_changed_purchases_policy_b +
                   r.n_changed_purchases_other_arm) == nall
    b0rows = comp[comp.strategy_b.str.startswith("B0__q")]
    assert b0rows.n_changed_purchases_relevant.isna().all()
    assert b0rows.contains_random_strategy.all()


@pytest.mark.portfolio
def test_policy_equivalence_and_effective_comparisons():
    eq = pd.read_csv(REPORTS / "phase6_1_policy_equivalence.csv")
    assert len(eq) == 9
    assert int(eq.effective_distinct_comparisons.iloc[0]) == 4
    assert int(eq.n_identical_zero.iloc[0]) == 4
    assert int(eq.n_duplicate.iloc[0]) == 1
    assert (eq.comparison_role == "非恒等唯一比较").sum() == 4
    assert (eq.comparison_role == "恒等于零").sum() == 4
    assert (eq.comparison_role == "完全重复").sum() == 1
    assert eq.equivalent_policy_group.notna().all()
    assert (eq[eq.comparison_role == "恒等于零"].identical_actions).all()


@pytest.mark.portfolio
def test_exploratory_b1_bootstrap():
    e = pd.read_csv(REPORTS / "phase6_1_exploratory_bootstrap.csv")
    assert len(e) == 3
    assert (e.n_boot == 5000).all() and (e.seed == 42).all()
    assert (e.comparison_type == "post_hoc_exploratory").all()
    assert (e.equivalence_or_noninferiority_claim.str.contains("禁止")).all()
    r = e[(e.strategy_a == "B1__q20") & (e.strategy_b == "B0__q20")].iloc[0]
    assert abs(r.boot_mean - 0.404929) < 5e-4
    assert abs(r.boot_ci_low - 0.131375) < 5e-4
    assert abs(r.boot_ci_high - 0.700077) < 5e-4
    assert abs(r.diff_dr - 0.4025413354) < 1e-6
    p1 = e[(e.strategy_a == "B1__q20") & (e.strategy_b == "P1")].iloc[0]
    assert int(p1.send_reduction) == 10240
    assert abs(p1.send_share_a - 0.2) < 1e-9 and abs(p1.send_share_b - 1.0) < 1e-9
    p0 = e[(e.strategy_a == "B1__q20") & (e.strategy_b == "P0")].iloc[0]
    assert abs(p0.diff_dr - 0.4967860368) < 1e-6


@pytest.mark.portfolio
def test_b4c_diagnostics_and_report_filter():
    d = pd.read_csv(REPORTS / "phase6_1_b4c_diagnostics.csv")
    assert set(d.customer_group) == {"both_selected", "only_b1", "only_b4c", "neither"}
    assert int(d.n.sum()) == 12800
    g = {r["customer_group"]: pd.Series(r) for r in d.to_dict("records")}
    assert int(g["both_selected"].n) == 62
    assert int(g["only_b1"].n) == 2498
    assert int(g["only_b4c"].n) == 2498
    assert g["only_b4c"].history_mean < g["only_b1"].history_mean
    assert g["only_b4c"].recency_mean > g["only_b1"].recency_mean
    assert g["only_b4c"].m6l_mu0_mean < g["only_b1"].m6l_mu0_mean
    for c in ("arm1_minus_arm0_spend_diff", "arm1_minus_arm0_spend_ci_low",
              "arm1_minus_arm0_spend_ci_high", "corr_tau_mens_mu0", "corr_tau_mens_mu1"):
        assert c in d.columns
    res = json.loads((REPORTS / "phase6_results.json").read_text(encoding="utf-8"))
    glob = res["phase6_1"]["b4c_global"]
    assert glob["b1_b4c_intersection"] == 62
    assert glob["dev_oof_m6l_mens_auuc"] < 0
    rep = (REPORTS / "phase6_validation_report.md").read_text(encoding="utf-8")
    sec_a = rep.split("## 二、场景 A")[1].split("## 三、场景 B")[0]
    assert "B4-A__q" not in sec_a and "P6__" not in sec_a
    assert "## 八、Phase 6.1" in rep and "## 九、停止条件" in rep
    for i in (39, 40):
        assert len(list(ASSETS.glob(f"fig{i}_*.png"))) == 1
        assert len(list(ASSETS.glob(f"fig{i}_*.svg"))) == 1
