"""Phase 7.1 assertions: financial metric baselines, equivalence and snapshot invariance."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SNAPSHOT = REPORTS / "phase7_before_7_1_fixes"
sys.path.insert(0, str(ROOT / "src"))
from profit_analysis import (  # noqa: E402
    FROZEN_HASH_FILES, N_TEST, breakeven_cost_ci, frozen_sha256,
    incremental_roi, profit_per_1000_difference,
)


@pytest.fixture(scope="module")
def data():
    return {
        "res": json.loads((REPORTS / "phase7_results.json").read_text(encoding="utf-8")),
        "scen": pd.read_csv(REPORTS / "phase7_profit_scenarios.csv"),
        "be": pd.read_csv(REPORTS / "phase7_break_even.csv"),
        "inv": pd.read_csv(REPORTS / "phase7_model_investment_value.csv"),
        "scen_old": pd.read_csv(SNAPSHOT / "phase7_profit_scenarios.csv"),
        "be_old": pd.read_csv(SNAPSHOT / "phase7_break_even.csv"),
    }


def _self_comparison(scen: pd.DataFrame) -> pd.DataFrame:
    """Rows where strategy and baseline select identical actions (self or q100 degeneracy)."""
    return scen[(scen.scenario == "B_budget") &
                (((scen.baseline == "B1") & (scen.strategy == "B1__q20")) |
                 ((scen.baseline == "B0") & (scen.strategy == "B0__q20")) |
                 (np.isclose(scen.budget_share, 1.0) & (scen.baseline != "P0")))]


@pytest.mark.unit
def test_acceptance_case_b1_vs_self(data):
    """Codex acceptance case: B1__q20 vs B1, g=0.4, c=0.05."""
    r = data["scen"][(data["scen"].scenario == "B_budget") &
                     (data["scen"].strategy == "B1__q20") &
                     (data["scen"].baseline == "B1") &
                     np.isclose(data["scen"].g, 0.4) &
                     np.isclose(data["scen"].c, 0.05)].iloc[0]
    assert np.isclose(r.delta_revenue, 0.0)
    assert np.isclose(r.delta_cost, 0.0)
    assert np.isclose(r.delta_profit, 0.0)
    assert np.isclose(r.profit_per_1000_difference, 0.0)
    assert np.isnan(r.incremental_roi) and np.isnan(r.roi)
    assert np.isclose(r.marketing_roi_vs_p0, (0.4 * 0.496786 - 0.01) / 0.01, atol=1e-4)


@pytest.mark.unit
def test_self_comparison_profit_and_per1000_are_zero(data):
    """策略与自身比较的利润差为零，且每千封利润差为零。"""
    sub = _self_comparison(data["scen"])
    assert len(sub) > 0
    assert np.allclose(sub.delta_profit.to_numpy(), 0.0, atol=1e-12)
    assert np.allclose(sub.profit_per_1000.to_numpy(), 0.0, atol=1e-12)
    assert np.allclose(sub.profit_per_1000_difference.to_numpy(), 0.0, atol=1e-12)


@pytest.mark.unit
def test_self_comparison_never_minus_100pct_roi(data):
    """自身比较不得产生 −100% ROI。"""
    sub = _self_comparison(data["scen"])
    assert np.isnan(sub.incremental_roi.to_numpy()).all()
    assert np.isnan(sub.roi.to_numpy()).all()
    assert np.isnan(incremental_roi(0.4, 0.0, 0.05, 0.2, 0.2))


@pytest.mark.unit
def test_same_budget_incremental_roi_is_missing(data):
    """同预算增量 ROI 为缺失（840 行）。"""
    same = data["scen"][data["scen"].comparison_type == "同预算策略差"]
    assert len(same) == 840
    assert np.isnan(same.incremental_roi.to_numpy()).all()
    assert np.isnan(same.roi.to_numpy()).all()
    # Absolute marketing ROI vs P0 stays defined when c>0 (N/A at c=0)
    assert same[same.c > 0].marketing_roi_vs_p0.notna().all()
    assert same[same.c == 0].marketing_roi_vs_p0.isna().all()
    # vs P0 rows keep original ROI formula
    p0 = data["scen"][data["scen"].baseline == "P0"]
    nonzero = p0[(p0.c > 0) & (p0.q_a > 0)]
    assert np.allclose(nonzero.incremental_roi,
                       (nonzero.g * nonzero.delta_revenue - nonzero.c * nonzero.q_a)
                       / (nonzero.c * nonzero.q_a))


@pytest.mark.unit
def test_same_budget_profit_independent_of_email_cost(data):
    """同预算利润差不随邮件成本发生变化。"""
    same = data["scen"][data["scen"].comparison_type == "同预算策略差"]
    assert np.allclose(same.delta_cost.to_numpy(), 0.0)
    for (scenario, strategy, baseline, g), sub in same.groupby(
            ["scenario", "strategy", "baseline", "g"]):
        assert sub.delta_profit.nunique() == 1, (scenario, strategy, baseline, g)
        assert np.allclose(sub.delta_profit, sub.g * sub.delta_revenue)


@pytest.mark.unit
def test_same_budget_breakeven_not_applicable(data):
    """同预算盈亏平衡成本/毛利率临界点不适用，并区分三种点估计状态。"""
    be = data["be"]
    same = be[~be.threshold_applicable]
    assert len(same) == 216  # 210 B0/B1 same-budget + 6 P0 vs P0
    assert np.isnan(same.breakeven_cost.to_numpy()).all()
    assert np.isnan(same.breakeven_cost_ci_low.to_numpy()).all()
    assert np.isnan(same.breakeven_cost_ci_high.to_numpy()).all()
    assert np.isnan(same.breakeven_margin_at_c005.to_numpy()).all()
    assert np.isnan(same.cost_threshold_vs_baseline.to_numpy()).all()
    assert same.reason.notna().all() and (same.reason.str.len() > 0).all()
    states = set(same.point_estimate_state)
    assert "所有成本下持平" in states
    assert "始终占优（点估计）" in states
    assert "始终处于劣势（点估计）" in states
    # Applicable thresholds (vs P0) keep Phase 7 values
    p1 = be[(be.scenario == "A_full_marketing") & (be.strategy == "P1") &
            (np.isclose(be.g, 0.4))].iloc[0]
    assert p1.threshold_applicable
    assert np.isclose(p1.breakeven_cost, 0.1884894, atol=1e-5)
    assert np.isclose(p1.breakeven_cost_ci_low, 0.4 * (-0.1972684), atol=1e-5)
    assert np.isclose(p1.breakeven_cost_ci_high, 0.4 * 1.1397154, atol=1e-5)
    assert np.isclose(p1.breakeven_cost_ci_low,
                      breakeven_cost_ci(0.4, p1.ci_low_revenue, p1.ci_high_revenue, 1.0, 0.0)[0])
    # Negative algebraic thresholds are explicitly flagged
    neg = be[be.breakeven_cost < 0]
    assert len(neg) > 0
    assert neg.reason.str.contains("非负成本范围内不存在交点").all()


@pytest.mark.unit
def test_per1000_and_total_profit_convertible(data):
    """相同预算下每千封利润差与总利润差可以相互换算。"""
    same = data["scen"][data["scen"].comparison_type == "同预算策略差"]
    assert np.allclose(same.total_profit, N_TEST * same.delta_profit)
    assert np.allclose(same.profit_per_1000_difference,
                       1000.0 * same.delta_profit / same.q_a)
    assert np.allclose(same.profit_per_1000_difference,
                       1000.0 * same.total_profit / (N_TEST * same.q_a))
    assert np.allclose(same.profit_per_1000, same.profit_per_1000_difference)


@pytest.mark.unit
def test_100pct_budget_all_equivalent_to_p1(data):
    """100% 预算策略全部与 P1 等价。"""
    scen = data["scen"]
    p1_group = scen.loc[scen.strategy == "P1", "equivalent_policy_group"].iloc[0]
    q100 = scen[scen.strategy.str.endswith("__q100")]
    assert q100.strategy.nunique() == 7
    assert set(q100.equivalent_policy_group) == {p1_group}
    assert (q100.equivalence_basis.str.contains("100%预算数学退化为P1")).all()
    assert np.allclose(q100[q100.baseline == "P0"].delta_revenue,
                       data["res"]["p1_vs_p0_dr"])
    q100_same = q100[q100.baseline != "P0"]
    assert np.allclose(q100_same.delta_revenue, 0.0)
    assert np.allclose(q100_same.delta_profit, 0.0)


@pytest.mark.unit
def test_affordable_fixed_cost_floor_zero(data):
    """可承担固定投入下限为零；保留带符号 F* 与区间。"""
    inv = data["inv"]
    assert len(inv) == 36
    assert np.allclose(inv.affordable_fixed_cost_point, np.maximum(0.0, inv.f_star_total))
    assert (inv.affordable_fixed_cost_point == 0.0).all()
    assert inv.f_star_ci_low.notna().all() and inv.f_star_ci_high.notna().all()
    assert (inv.f_star_total < 0).all()


@pytest.mark.unit
def test_delta_profit_unchanged_vs_snapshot(data):
    """修复前后所有主要 delta_profit 保持不变。"""
    old, new = data["scen_old"], data["scen"]
    assert len(old) == len(new) == 1500
    keys = ["scenario", "strategy", "baseline", "g", "c"]
    merged = new[keys + ["delta_profit", "total_profit", "delta_revenue", "delta_cost"]].merge(
        old[keys + ["delta_profit", "total_profit", "delta_revenue", "delta_cost"]],
        on=keys, suffixes=("_new", "_old"), validate="one_to_one")
    assert len(merged) == 1500
    for col in ("delta_profit", "total_profit", "delta_revenue", "delta_cost"):
        assert np.allclose(merged[f"{col}_new"], merged[f"{col}_old"], atol=1e-12), col
    assert np.allclose(data["be_old"].delta_revenue, data["be"].delta_revenue, atol=1e-12)
    assert len(data["be_old"]) == len(data["be"]) == 375


@pytest.mark.integration
def test_frozen_files_sha256_unchanged(data):
    """Phase 6 冻结文件哈希保持不变。"""
    expected = data["res"]["frozen_sha256"]
    assert set(expected) == set(FROZEN_HASH_FILES)
    assert frozen_sha256() == expected
    for f in FROZEN_HASH_FILES:
        actual = hashlib.sha256((REPORTS / f).read_bytes()).hexdigest()
        assert actual == expected[f], f
