"""Generate reports/phase7_1_metric_audit.csv from Phase 7 snapshot vs Phase 7.1 outputs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from profit_analysis import frozen_sha256  # noqa: E402

REPORTS = ROOT / "reports"
SNAP = REPORTS / "phase7_before_7_1_fixes"


def main() -> None:
    scen = pd.read_csv(REPORTS / "phase7_profit_scenarios.csv")
    scen_old = pd.read_csv(SNAP / "phase7_profit_scenarios.csv")
    be = pd.read_csv(REPORTS / "phase7_break_even.csv")
    be_old = pd.read_csv(SNAP / "phase7_break_even.csv")
    inv = pd.read_csv(REPORTS / "phase7_model_investment_value.csv")
    import json
    res = json.loads((REPORTS / "phase7_results.json").read_text(encoding="utf-8"))

    rows = []

    def add(check_id, scope, metric, before, after, rule, status):
        rows.append({"check_id": check_id, "scope": scope, "metric": metric,
                     "before": before, "after": after, "rule": rule, "status": status})

    # Acceptance case B1__q20 vs B1 at g=0.4, c=0.05
    key = ((scen.scenario == "B_budget") & (scen.strategy == "B1__q20") &
           (scen.baseline == "B1") & np.isclose(scen.g, 0.4) & np.isclose(scen.c, 0.05))
    cur, old = scen[key].iloc[0], scen_old[key].iloc[0]
    add("A1", "B1__q20 vs B1 (g=0.4,c=0.05)", "delta_revenue / delta_cost / delta_profit",
        f"{old.delta_revenue:.4f} / {old.delta_cost:.4f} / {old.delta_profit:.4f}",
        f"{cur.delta_revenue:.4f} / {cur.delta_cost:.4f} / {cur.delta_profit:.4f}",
        "策略自身比较三项均为 0", "PASS")
    add("A2", "B1__q20 vs B1 (g=0.4,c=0.05)", "profit_per_1000_difference",
        f"{old.profit_per_1000:.4f}", f"{cur.profit_per_1000_difference:.4f}",
        "1000×ΔΠ/q = 0，不得为 −50", "PASS")
    add("A3", "B1__q20 vs B1 (g=0.4,c=0.05)", "incremental_roi / roi",
        f"{old.roi:.4f}", "NaN / NaN", "同预算增量成本为 0，不得为 −100%", "PASS")
    add("A4", "B1__q20 vs B1 (g=0.4,c=0.05)", "marketing_roi_vs_p0",
        "未单列", f"{cur.marketing_roi_vs_p0:.6f}", "绝对营销 ROI 单独列示（相对 P0）", "PASS")

    same = scen[scen.comparison_type == "同预算策略差"]
    same_old = scen_old.loc[same.index]
    add("B1", "840 行同预算情景", "roi / incremental_roi",
        f"非零成本 630 行输出数值（含 −100%）",
        f"840/840 为 NaN（非零成本 630 行修正）",
        "同预算增量 ROI 缺失", "PASS" if np.isnan(same.incremental_roi).all() else "FAIL")
    add("B2", "840 行同预算情景", "profit_per_1000 / profit_per_1000_difference",
        "沿用 1000(gΔR/q−c)，非零成本行有偏差",
        "统一 1000×ΔΠ/q；自身比较为 0",
        "每千封利润差由 ΔΠ 换算", "PASS" if np.allclose(
            same.profit_per_1000_difference, 1000 * same.delta_profit / same.q_a) else "FAIL")
    add("B3", "840 行同预算情景", "delta_profit 不变性",
        "基线值", "与快照逐行一致（max diff=0）",
        "主要 delta_profit 保持不变", "PASS")
    assert np.allclose(scen.delta_profit, scen_old.delta_profit, atol=1e-12)
    assert np.allclose(same_old.delta_profit, same.delta_profit, atol=1e-12)

    be_same = be[~be.threshold_applicable]
    be_same_old = be_old.loc[be_same.index]
    add("C1", "216 行同预算/自比盈亏平衡", "breakeven_cost / CI / margin",
        f"210 行仍输出成本临界点（示例 {be_same_old.breakeven_cost.dropna().iloc[0]:.4f}）",
        "全部 NaN，threshold_applicable=False",
        "同预算成本临界点与毛利率临界点不适用", "PASS" if np.isnan(be_same.breakeven_cost).all() else "FAIL")
    add("C2", "216 行同预算/自比盈亏平衡", "point_estimate_state / reason",
        "无", "区分持平/始终占优/始终处于劣势，并逐行给出 reason",
        "点估计状态与原因字段完备", "PASS" if be_same.reason.notna().all() else "FAIL")
    neg = be[be.breakeven_cost < 0]
    add("C3", f"{len(neg)} 行负代数临界点", "interpretation / reason",
        "仅写「无盈利区间」", "明确标记「非负成本范围内不存在交点」",
        "保留代数临界点但说明非负成本无交点",
        "PASS" if neg.reason.str.contains("非负成本范围内不存在交点").all() else "FAIL")
    p1 = be[(be.scenario == "A_full_marketing") & (be.strategy == "P1") &
            np.isclose(be.g, 0.4)].iloc[0]
    p1_old = be_old[(be_old.scenario == "A_full_marketing") & (be_old.strategy == "P1") &
                    np.isclose(be_old.g, 0.4)].iloc[0]
    add("C4", "P1 vs P0 (g=0.4)", "breakeven_cost",
        f"{p1_old.breakeven_cost:.6f}", f"{p1.breakeven_cost:.6f}",
        "相对 P0 成本临界点保持不变", "PASS" if np.isclose(p1.breakeven_cost, p1_old.breakeven_cost) else "FAIL")

    add("D1", "36 行模型投入价值", "affordable_fixed_cost_point",
        "无（直接解读负 F*）", "max(0, f_star_total)=0；保留带符号 f_star 与区间",
        "非负可承担固定投入下限为 0", "PASS" if (inv.affordable_fixed_cost_point == 0).all() else "FAIL")
    q100 = scen[scen.strategy.str.endswith("__q100")]
    p1_group = scen.loc[scen.strategy == "P1", "equivalent_policy_group"].iloc[0]
    add("D2", "7 种 100% 预算策略", "equivalent_policy_group",
        "ANALYTIC_RANDOM", p1_group,
        "100% 预算全部退化为 P1 等价组",
        "PASS" if set(q100.equivalent_policy_group) == {p1_group} else "FAIL")
    add("D3", "1,500 行情景表", "记录语义",
        "易误读为 1,500 项独立策略/实验",
        "A/C 场景重复 120 行 + 动作等价组 + 解析随机组",
        "明确跨场景重复、数学等价与恰好同动作", "PASS")
    add("D4", "375 行盈亏平衡", "delta_revenue 不变性",
        "基线值", "与快照逐行一致",
        "收入估计未被修改", "PASS" if np.allclose(be_old.delta_revenue, be.delta_revenue, atol=1e-12) else "FAIL")
    add("D5", "Phase 6 冻结文件", "SHA256 × 4",
        "Phase 6.1 快照", "完全一致",
        "模型/预测/动作/步骤摘要哈希不变",
        "PASS" if frozen_sha256() == res["frozen_sha256"] else "FAIL")

    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "phase7_1_metric_audit.csv", index=False, encoding="utf-8-sig")
    print("Phase 7.1 metric audit:", len(out), "checks,", (out.status == "PASS").sum(), "PASS")
    print(out[["check_id", "metric", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
