"""Phase 7: incremental contribution profit & marketing budget decisions.

Pure decision-layer analysis over Phase 6.1 frozen outputs. No model refitting,
no customer re-selection, no new ranking strategies. All cost/margin parameters
are explicitly labelled scenario assumptions, NOT Hillstrom's real costs.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ROOT  # noqa: E402

REPORTS = ROOT / "reports"
N_TEST = 12800
C_GRID = [0.0, 0.01, 0.05, 0.10]
G_GRID = [0.20, 0.40, 0.60]
Q_GRID = [0.10, 0.20, 0.30, 0.50, 1.00]
BUDGET_STRATS = ["B0", "B1", "B2", "B3", "B4-A", "B4-B", "B4-C"]
MODELS = ["M4-P_A_spend", "M7-A_TwoPart", "M6-L_A_spend"]
B4_TO_MODEL = {"B4-A": "M4-P_A_spend", "B4-B": "M7-A_TwoPart", "B4-C": "M6-L_A_spend"}
FROZEN_HASH_FILES = ["phase6_model_manifest.json", "phase6_frozen_predictions.parquet",
                     "phase6_frozen_policy_actions.parquet", "phase6_frozen_step_summary.json"]


# ---------- pure profit formulas (independently unit-testable) ----------

def delta_revenue(v_a: float, v_b: float) -> float:
    return float(v_a - v_b)


def delta_cost(c: float, q_a: float, q_b: float) -> float:
    """Incremental per-customer send cost under a uniform per-email marginal cost."""
    return float(c * (q_a - q_b))


def delta_profit(g: float, delta_r: float, c: float, q_a: float, q_b: float) -> float:
    """Per-customer incremental contribution profit of A vs B."""
    return float(g * delta_r - c * (q_a - q_b))


def profit_ci(ci_low_r: float, ci_high_r: float, g: float, c: float,
              q_a: float, q_b: float) -> tuple[float, float]:
    """Linear transform of the revenue-difference CI into profit-difference CI."""
    adj = c * (q_a - q_b)
    return float(g * ci_low_r - adj), float(g * ci_high_r - adj)


def profit_per_1000(g: float, delta_r: float, q: float, c: float) -> float:
    """Absolute incremental contribution profit per 1000 sends vs P0; NaN when q <= 0."""
    if q <= 0:
        return float("nan")
    return float(1000.0 * (g * delta_r / q - c))


def profit_per_1000_difference(delta_profit_ab: float, q_a: float) -> float:
    """Per-1000-sends contribution profit difference of A vs B; NaN when q_A <= 0.

    For baseline P0 this equals profit_per_1000(g, dR, q_A, c); for any other
    baseline it equals 1000 * delta_profit / q_A, so identical actions give zero.
    """
    if q_a <= 0:
        return float("nan")
    return float(1000.0 * delta_profit_ab / q_a)


def roi(g: float, delta_r: float, q: float, c: float) -> float:
    """Absolute marketing ROI vs P0; NaN when spend c*q == 0 (never 0 or inf)."""
    spend = c * q
    if spend <= 0:
        return float("nan")
    return float((g * delta_r - spend) / spend)


def incremental_roi(g: float, delta_r: float, c: float,
                    q_a: float, q_b: float) -> float:
    """Incremental ROI of A vs B; NaN when incremental send cost <= 0.

    - vs P0 (q_b == 0): equals absolute marketing ROI vs P0.
    - equal budget (q_a == q_b): send costs cancel exactly, so incremental ROI
      has no valid denominator and must be missing (NaN), never -1.0.
    - different budget with positive incremental spend: delta_profit / delta_cost.
    """
    d_c = delta_cost(c, q_a, q_b)
    if d_c <= 0:
        return float("nan")
    return float(delta_profit(g, delta_r, c, q_a, q_b) / d_c)


def comparison_type(q_a: float, q_b: float) -> str:
    if q_b <= 0:
        return "营销 vs 不发送(P0)"
    if abs(q_a - q_b) < 1e-12:
        return "同预算策略差"
    return "不同预算策略差"


def breakeven_cost(g: float, delta_r: float, q: float) -> float:
    """Max per-email marginal cost at which A vs P0 breaks even; NaN when q <= 0."""
    if q <= 0:
        return float("nan")
    return float(g * delta_r / q)


def breakeven_margin(c: float, q: float, delta_r: float) -> float:
    """Break-even gross margin for A vs P0; NaN unless delta_r > 0."""
    if delta_r <= 0:
        return float("nan")
    return float(c * q / delta_r)


def pair_breakeven_cost(g: float, v_a: float, v_b: float,
                        q_a: float, q_b: float) -> float:
    """Cost threshold where profit(A)-profit(B)=0; NaN when q_a == q_b."""
    if abs(q_a - q_b) < 1e-12:
        return float("nan")
    return float(g * (v_a - v_b) / (q_a - q_b))


def breakeven_cost_ci(g: float, lo: float, hi: float,
                      q_a: float, q_b: float) -> tuple[float, float]:
    """CI of the cost threshold g*ΔR/(q_A-q_B), respecting denominator sign."""
    dq = q_a - q_b
    if abs(dq) < 1e-12:
        return float("nan"), float("nan")
    a, b = g * lo / dq, g * hi / dq
    return (min(a, b), max(a, b))


def frozen_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((REPORTS / f).read_bytes()).hexdigest()
            for f in FROZEN_HASH_FILES}


def equivalence_groups() -> dict[str, str]:
    """Map strategy name -> action-vector equivalence group (from frozen actions).

    q=100% budget strategies are analytically identical to P1 (every customer is
    reached), so they join P1's equivalence group rather than being labelled
    ANALYTIC_RANDOM. B0__q10..q50 use analytic random sampling without frozen
    deterministic action vectors and remain ANALYTIC_RANDOM.
    """
    act = pd.read_parquet(REPORTS / "phase6_frozen_policy_actions.parquet")
    vecs: dict[str, str] = {}
    for col in ["P0", "P1", "P2", "P3"] + [f"P5__{m}" for m in MODELS] + [f"P6__{m}" for m in MODELS]:
        vecs[col] = hashlib.sha256(act[col].to_numpy(dtype=int).tobytes()).hexdigest()[:10]
    for s in BUDGET_STRATS[1:]:
        for q in [10, 20, 30, 50]:
            vecs[f"{s}__q{q}"] = hashlib.sha256(
                act[f"sel__{s}__q{q}"].to_numpy(dtype=int).tobytes()).hexdigest()[:10]
    order: dict[str, int] = {}
    for k, h in vecs.items():
        if h not in order:
            order[h] = len(order) + 1
    groups = {k: f"EQ{order[h]:02d}" for k, h in vecs.items()}
    p1_group = groups["P1"]
    for s in BUDGET_STRATS:
        groups[f"{s}__q100"] = p1_group
    return groups


def equivalence_basis(strat: str, equiv: dict[str, str]) -> str:
    """Explain why a strategy belongs to its equivalence group."""
    if strat.endswith("__q100"):
        return "100%预算数学退化为P1（全量触达）"
    if strat.startswith("B0__"):
        return "解析随机策略（无冻结确定性动作向量）"
    if equiv.get(strat) == equiv.get("P1"):
        return "测试集动作向量与P1完全一致（冻结文件哈希）"
    return "测试集动作向量一致（冻结文件哈希）"


# ---------- input assembly ----------

def load_inputs() -> dict:
    full = pd.concat([
        pd.read_csv(REPORTS / "phase6_full_marketing.csv"),
        pd.read_csv(REPORTS / "phase6_dynamic_policy.csv"),
    ], ignore_index=True)
    bud = pd.read_csv(REPORTS / "phase6_1_budget_baselines.csv")
    expl = pd.read_csv(REPORTS / "phase6_1_exploratory_bootstrap.csv")
    equiv = equivalence_groups()
    v_p1 = float(full.loc[full.strategy == "P1", "v_dr"].iloc[0])
    v_p0 = float(full.loc[full.strategy == "P0", "v_dr"].iloc[0])
    p1_ci = full.loc[full.strategy == "P1", ["ci_low_vs_p0", "ci_high_vs_p0"]].iloc[0].tolist()

    # q=100% budget rows: by definition all seven strategies degenerate to P1.
    rows100 = []
    for s in BUDGET_STRATS:
        rows100.append({
            "budget_share": 1.0, "strategy": f"{s}__q100", "v_dr": v_p1, "v_ipw": v_p1,
            "v_dr_p0": v_p0, "v_dr_b0": v_p1, "v_dr_b1": v_p1,
            "uplift_vs_p0_dr": v_p1 - v_p0, "se_vs_p0": float(full.loc[full.strategy == "P1", "se_vs_p0"].iloc[0]),
            "ci_low_vs_p0": float(p1_ci[0]), "ci_high_vs_p0": float(p1_ci[1]),
            "uplift_vs_b0_dr": 0.0, "se_vs_b0": 0.0, "ci_low_vs_b0": 0.0, "ci_high_vs_b0": 0.0,
            "uplift_vs_b1_dr": 0.0, "se_vs_b1": 0.0, "ci_low_vs_b1": 0.0, "ci_high_vs_b1": 0.0,
        })
    bud_all = pd.concat([bud, pd.DataFrame(rows100)], ignore_index=True)

    # Mathematical assertions for q=100% degeneracy and Phase 6.1 transitivity
    q100 = bud_all[bud_all.budget_share == 1.0]
    assert len(q100) == 7 and np.allclose(q100.v_dr.to_numpy(), v_p1, atol=1e-9)
    assert np.allclose(q100.uplift_vs_b0_dr.to_numpy(), 0.0, atol=1e-9)
    assert np.allclose(q100.uplift_vs_b1_dr.to_numpy(), 0.0, atol=1e-9)
    assert np.allclose(bud_all.uplift_vs_p0_dr - bud_all.uplift_vs_b0_dr,
                       bud_all.v_dr_b0 - bud_all.v_dr_p0, atol=1e-6)
    assert np.allclose(bud_all.uplift_vs_p0_dr - bud_all.uplift_vs_b1_dr,
                       bud_all.v_dr_b1 - bud_all.v_dr_p0, atol=1e-6)
    return {"full": full, "bud": bud_all, "expl": expl, "equiv": equiv,
            "v_p0": v_p0, "v_p1": v_p1, "p1_ci": [float(x) for x in p1_ci]}


def _scenario_rows(df: pd.DataFrame, equiv: dict[str, str],
                   kind: str, baselines: list[tuple[str, str]],
                   v_map: dict[str, float]) -> list[dict]:
    """Expand strategies × baselines × (g,c) into long profit scenario rows."""
    out = []
    for r in df.to_dict("records"):
        strat = r["strategy"]
        q_a = float(1.0 - r["action_share_T0"]) if kind != "B_budget" else float(r["budget_share"])
        for base, label in baselines:
            q_b = 0.0 if base == "P0" else q_a
            v_a = float(r["v_dr"])
            col = {"P0": "p0", "B0": "b0", "B1": "b1"}[base]
            v_b = float(r[f"v_dr_{col}"]) if f"v_dr_{col}" in r else v_map[base]
            d_r = float(r[f"uplift_vs_{col}_dr"])
            lo = float(r.get(f"ci_low_vs_{col}_dr", r.get(f"ci_low_vs_{col}")))
            hi = float(r.get(f"ci_high_vs_{col}_dr", r.get(f"ci_high_vs_{col}")))
            assert abs(d_r - (v_a - v_b)) < 1e-5, (strat, base, d_r, v_a - v_b)
            assert lo - 1e-9 <= d_r <= hi + 1e-9, (strat, base, d_r, lo, hi)
            dr_vs_p0 = float(r["uplift_vs_p0_dr"])
            for g in G_GRID:
                for c in C_GRID:
                    d_c = delta_cost(c, q_a, q_b)
                    d_p = delta_profit(g, d_r, c, q_a, q_b)
                    plo, phi = profit_ci(lo, hi, g, c, q_a, q_b)
                    pp1000_diff = profit_per_1000_difference(d_p, q_a)
                    inc_roi = incremental_roi(g, d_r, c, q_a, q_b)
                    if base == "P0" and q_a > 0:
                        assert abs(pp1000_diff - profit_per_1000(g, d_r, q_a, c)) < 1e-9
                        if c > 0:
                            assert abs(inc_roi - roi(g, d_r, q_a, c)) < 1e-9
                    out.append({
                        "scenario": kind, "strategy": strat, "baseline": base,
                        "baseline_label": label, "budget_share": q_a,
                        "comparison_type": comparison_type(q_a, q_b),
                        "g": g, "c": c, "q_a": q_a, "q_b": q_b,
                        "v_a": v_a, "v_b": v_b,
                        "delta_revenue": d_r, "delta_cost": d_c,
                        "delta_gross_margin": g * d_r,
                        "delta_profit": d_p, "total_profit": N_TEST * d_p,
                        "profit_per_1000": pp1000_diff,
                        "profit_per_1000_difference": pp1000_diff,
                        "marketing_roi_vs_p0": roi(g, dr_vs_p0, q_a, c),
                        "roi": inc_roi, "incremental_roi": inc_roi,
                        "ci_low_revenue": lo, "ci_high_revenue": hi,
                        "ci_low_profit": plo, "ci_high_profit": phi,
                        "equivalent_policy_group": equiv.get(strat, "ANALYTIC_RANDOM"),
                        "equivalence_basis": equivalence_basis(strat, equiv),
                    })
    return out


def build_profit_scenarios(I: dict) -> pd.DataFrame:
    eq = I["equiv"]
    base_p0 = [("P0", "不发送")]
    v_map = {"P0": I["v_p0"]}
    rows = _scenario_rows(I["full"], eq, "A_full_marketing", base_p0, v_map)
    rows += _scenario_rows(I["full"], eq, "C_dynamic", base_p0, v_map)
    rows += _scenario_rows(I["bud"], eq, "B_budget",
                           [("P0", "不发送"), ("B0", "随机触达等比例"), ("B1", "历史消费排序等比例")],
                           v_map)
    return pd.DataFrame(rows)


def build_break_even(I: dict, scen: pd.DataFrame) -> pd.DataFrame:
    """Phase 7.1 corrected break-even cost, margin and pair cost thresholds.

    A single-email cost threshold only exists when q_A != q_B. At equal reach,
    send costs cancel for every c, so no finite cost threshold exists.
    """
    rows = []
    sub = scen.groupby(["scenario", "strategy", "baseline", "budget_share", "g", "q_a", "q_b",
                        "v_a", "v_b", "delta_revenue", "ci_low_revenue", "ci_high_revenue"],
                       as_index=False, dropna=False).first()
    for r in sub.to_dict("records"):
        dr, qa, qb, g = float(r["delta_revenue"]), float(r["q_a"]), float(r["q_b"]), float(r["g"])
        lo, hi = float(r["ci_low_revenue"]), float(r["ci_high_revenue"])
        ci_crosses_zero = lo < 0 < hi
        applicable = abs(qa - qb) >= 1e-12
        dq = qa - qb
        if applicable:
            cstar = pair_breakeven_cost(g, r["v_a"], r["v_b"], qa, qb)
            cstar_lo, cstar_hi = breakeven_cost_ci(g, lo, hi, qa, qb)
            mstar = breakeven_margin(0.05, qa, dr) if qb <= 0 else float("nan")
            if dr > 0 and dq > 0:
                state = "存在非负成本临界点（c < c* 时 A 占优）"
                reason = "q_A − q_B > 0 且收入增量为正，c* = gΔR/(q_A−q_B) > 0，c < c* 时 A 占优"
                if ci_crosses_zero:
                    reason += "；收入增量 CI 跨零，临界点位置不稳定"
            elif dr < 0 and dq < 0:
                state = "存在非负成本临界点（c > c* 时 A 占优）"
                reason = "q_A − q_B < 0 且收入增量为负，需单封成本高于 c* 才值得缩减触达"
                if ci_crosses_zero:
                    reason += "；收入增量 CI 跨零，临界点位置不稳定"
            elif cstar < 0:
                state = "非负成本范围内不存在交点（代数临界点为负）"
                reason = ("非负成本范围内不存在交点：代数临界点 c* < 0；因收入增量为正且 A 发送更少，"
                          "在任意非负单封成本下 A 的点估计均占优" if dq < 0 else
                          "非负成本范围内不存在交点：代数临界点 c* < 0；因收入增量为负且 A 发送更多，"
                          "在任意非负单封成本下 A 的点估计均不占优")
                if ci_crosses_zero:
                    reason += "；收入增量 CI 跨零，结论不具统计显著性"
            elif abs(dr) < 1e-12:
                state = "c*=0 时持平，任何正成本下 A 劣势" if dq > 0 else "c=0 时持平，任何正成本下 A 占优"
                reason = "收入增量点估计为零，成本差决定利润差方向"
            else:
                state = "非负成本范围内不存在交点（代数临界点为负）"
                reason = "代数临界点 c* < 0，非负成本范围内不存在交点"
            interpretation = state + ("；收入增量 CI 跨零，证据不足" if ci_crosses_zero else "")
            threshold_applicable = True
        else:
            cstar = cstar_lo = cstar_hi = mstar = float("nan")
            threshold_applicable = False
            if abs(dr) < 1e-12:
                state = "所有成本下持平"
                reason = "相同触达比例且收入点估计相同（含策略自身比较/100%预算退化），ΔΠ=0 对任意统一 c 成立"
            elif dr > 0:
                state = "始终占优（点估计）"
                reason = ("相同触达比例下发送成本完全抵消，ΔΠ = gΔR 与单封成本无关；"
                          "毛利率临界点与盈亏平衡成本均不适用")
            else:
                state = "始终处于劣势（点估计）"
                reason = ("相同触达比例下发送成本完全抵消，ΔΠ = gΔR 与单封成本无关；"
                          "毛利率临界点与盈亏平衡成本均不适用")
            interpretation = state + ("；但收入增量 CI 跨零，不具统计显著性" if ci_crosses_zero else "")
        rows.append({
            "scenario": r["scenario"], "strategy": r["strategy"], "baseline": r["baseline"],
            "budget_share": r["budget_share"], "g": g, "q_a": qa, "q_b": qb,
            "delta_revenue": dr, "ci_low_revenue": lo, "ci_high_revenue": hi,
            "threshold_applicable": threshold_applicable,
            "point_estimate_state": state,
            "breakeven_cost": cstar, "breakeven_cost_ci_low": cstar_lo,
            "breakeven_cost_ci_high": cstar_hi,
            "breakeven_margin_at_c005": mstar,
            "cost_threshold_vs_baseline": cstar,
            "inequality_direction": (
                ("c < c* 时 A 占优" if dq > 0 else "c > c* 时 A 占优")
                if applicable and cstar >= 0 else
                ("N/A（非负成本无交点）" if applicable else "N/A（成本抵消）")),
            "reason": reason,
            "interpretation": interpretation,
        })
    return pd.DataFrame(rows)


def build_top20_vs_full(I: dict) -> pd.DataFrame:
    """Task 5 core business case: B1 Top20% vs P1 full send across 12 (g,c) scenarios."""
    expl = I["expl"].set_index(["strategy_a", "strategy_b"])
    b1p1 = expl.loc[("B1__q20", "P1")]
    v_b1 = float(I["bud"].loc[(I["bud"].budget_share == 0.2) &
                              (I["bud"].strategy == "B1__q20"), "v_dr"].iloc[0])
    v_p1 = I["v_p1"]
    dr = float(b1p1.diff_dr)
    lo, hi = float(b1p1.ci_low), float(b1p1.ci_high)
    blo, bhi = float(b1p1.boot_ci_low), float(b1p1.boot_ci_high)
    assert abs(dr - (v_b1 - v_p1)) < 1e-6
    q_a, q_b = 0.2, 1.0
    sends_a, sends_b = int(q_a * N_TEST), int(q_b * N_TEST)
    rows = []
    for g in G_GRID:
        for c in C_GRID:
            d_c = delta_cost(c, q_a, q_b)
            d_p = delta_profit(g, dr, c, q_a, q_b)
            plo, phi = profit_ci(lo, hi, g, c, q_a, q_b)
            bplo, bphi = profit_ci(blo, bhi, g, c, q_a, q_b)
            rows.append({
                "g": g, "c": c, "q_b1": q_a, "q_p1": q_b,
                "sends_b1": sends_a, "sends_p1": sends_b,
                "send_count_change": sends_a - sends_b,
                "send_cost_saving_per_customer": -d_c,
                "send_cost_saving": -d_c * N_TEST,
                "delta_revenue": dr, "delta_gross_margin": g * dr,
                "delta_profit": d_p, "total_profit_change": N_TEST * d_p,
                "ci_low_profit_asymptotic": plo, "ci_high_profit_asymptotic": phi,
                "ci_low_profit_bootstrap": bplo, "ci_high_profit_bootstrap": bphi,
                "ci_low_revenue_asymptotic": lo, "ci_high_revenue_asymptotic": hi,
                "ci_low_revenue_bootstrap": blo, "ci_high_revenue_bootstrap": bhi,
                "positive_point_estimate": bool(d_p > 0),
                "ci_excludes_zero": bool(plo > 0 or phi < 0),
                "bootstrap_ci_excludes_zero": bool(bplo > 0 or bphi < 0),
            })
    return pd.DataFrame(rows)


def build_model_investment_value(I: dict, scen: pd.DataFrame) -> pd.DataFrame:
    """Task 8: upper bound F* of extra fixed investment supportable by B4 vs B1."""
    sub = scen[(scen.scenario == "B_budget") & (scen.baseline == "B1") &
               (scen.strategy.str.startswith("B4-")) & (np.isclose(scen.budget_share, 0.2))]
    rows = []
    for r in sub.to_dict("records"):
        dr = float(r["delta_revenue"])
        f_star = float(r["total_profit"])
        lo, hi = profit_ci(r["ci_low_revenue"], r["ci_high_revenue"],
                           r["g"], r["c"], r["q_a"], r["q_b"])
        rows.append({
            "strategy": r["strategy"], "baseline": "B1__q20", "g": r["g"], "c": r["c"],
            "budget_share": 0.2, "q_model": r["q_a"], "q_b1": r["q_b"],
            "delta_revenue": dr, "delta_profit": float(r["delta_profit"]),
            "f_star_total": f_star, "f_star_ci_low": N_TEST * lo, "f_star_ci_high": N_TEST * hi,
            "affordable_fixed_cost_point": max(0.0, f_star),
            "point_estimate_supports_investment": bool(f_star > 0),
            "verdict": ("模型相对 B1 存在预计贡献利润缺口，可承担的非负额外固定投入为 $0；"
                        "当前保留样本的收益点估计尚不足以支持新增模型投入" if f_star <= 0 else
                        "点估计为正但置信区间跨零，不足以单独支持投入决策" if lo < 0 < hi else
                        "点估计与区间均为正"),
        })
    return pd.DataFrame(rows)


def build_report(I: dict, scen: pd.DataFrame, be: pd.DataFrame,
                 top20: pd.DataFrame, inv: pd.DataFrame, hashes: dict[str, str]) -> None:
    def f(x, d=4):
        return f"{x:.{d}f}" if pd.notna(x) else "N/A"

    p1 = I["full"][I["full"].strategy == "P1"].iloc[0]
    p0 = I["full"][I["full"].strategy == "P0"].iloc[0]
    dr_p1 = float(p1.uplift_vs_p0_dr)
    L = []
    L.append("# Phase 7 营销增量贡献利润与预算决策分析报告（含 Phase 7.1 口径修正）\n")
    L.append("**依据**：`docs/phase7_profit_plan.md`（Codex Phase 6.1 评审正式任务书）与 Phase 7 独立评审 Phase 7.1 修订任务书  ")
    L.append("**纪律**：全部计算基于 Phase 6.1 冻结产物；未重训模型、未重新选择客户、未新增排序策略。"
             "以下所有 `c`（单封邮件边际成本）与 `g`（商品毛利率）均为**情景假设，不是企业真实经营成本**。\n")
    L.append("## 一、指标体系与核心公式\n")
    L.append("- `ΔR(A,B) = V(A) − V(B)`；`ΔC(A,B) = c(q_A − q_B)`；"
             "`ΔΠ(A,B) = g·ΔR(A,B) − c(q_A − q_B)`；`ΔΠ_total = 12,800 × ΔΠ`（统一表述为「预计总增量贡献利润」，须注明相对基准）。")
    L.append("- **绝对营销指标（相对 P0）**：`ΔΠ_1000 = 1000(gΔR/q_A − c)`（仅 `q_A>0`）；"
             "`marketing_roi_vs_p0 = (gΔR − cq_A)/(cq_A)`（`cq_A=0` 标 N/A，禁止填 0/∞）。")
    L.append("- **策略差异指标（Phase 7.1 修正）**：`profit_per_1000_difference = 1000 × ΔΠ(A,B)/q_A`；"
             "`incremental_roi = ΔΠ(A,B)/ΔC(A,B)` 仅在 `ΔC>0` 时有定义。同预算下 `ΔC=0`，"
             "增量 ROI 标 `N/A`，策略自身比较的每千封利润差与利润差均为 `0`，不得出现 −100% ROI。")
    L.append("- 利润 95% CI = `[gL − cΔq, gU − cΔq]`，其中 `[L,U]` 为 Phase 6.1 收入差 95% CI；"
             "B1 重点比较另附 5,000 次分层 Bootstrap 区间。")
    L.append("- 同预算、同成本、同毛利率下 `ΔΠ(A,B) = g[V(A) − V(B)]`，发送成本完全抵消；"
             "统一正毛利率不改变同预算策略排序方向。因此成本敏感性的决策价值主要体现在**不同触达规模之间**。")
    L.append("- `1,500` 行 `phase7_profit_scenarios.csv` 是情景计算记录数，不是 1,500 项独立实验或独立策略；"
             "其中 `A_full_marketing` 与 `C_dynamic` 两组各 120 行使用完全相同的 10 项全量策略输入，属跨场景重复展示；"
             "策略等价性按冻结动作向量哈希分组，测试集恰好推荐相同动作的策略归入同一等价组。\n")

    L.append("## 二、四个商业问题的直接回答\n")
    cstar_40 = breakeven_cost(.4, dr_p1, 1.0)
    L.append(f"1. **给所有客户发邮件能赚多少钱？** 相对 P0，P1 人均收入增量 {f(dr_p1)}，"
             f"95% CI [{f(p1.ci_low_vs_p0)}, {f(p1.ci_high_vs_p0)}]；"
             "在 `g=40%`、`c=$0.05` 假设下人均增量贡献利润 "
             f"{f(delta_profit(.4, dr_p1, .05, 1.0, 0.0))}、当前样本预计总增量贡献利润（相对 P0）"
             f"{f(N_TEST * delta_profit(.4, dr_p1, .05, 1.0, 0.0), 2)} 美元，"
             f"单封盈亏平衡成本 c* = ${cstar_40:.4f}。"
             "收入增量 CI 跨零，因此点估计为正不等同于已证盈利。")
    top20_at = top20[(np.isclose(top20.g, 0.4)) & (np.isclose(top20.c, 0.05))].iloc[0]
    L.append(f"2. **只给历史消费最高 20% 发邮件能省多少钱？** 发送量由 12,800 降至 2,560，"
             f"减少 **10,240 封（−80%）**；在 `c=$0.05` 假设下节约发送成本 "
             f"${top20_at.send_cost_saving:,.2f}（当前样本 12,800 人；人均 ${top20_at.send_cost_saving_per_customer:.4f}），"
             f"但人均收入相对 P1 仅差 {f(top20_at.delta_revenue)}，"
             f"Bootstrap 95% CI [{f(top20_at.ci_low_revenue_bootstrap)}, "
             f"{f(top20_at.ci_high_revenue_bootstrap)}] 跨零。发送成本降低 80% 是事实，"
             "总贡献利润是否增加仍需收入差异及其不确定性共同支持。")
    b1_dr_p0 = float(I["bud"].loc[(I["bud"].budget_share == .2) &
                                  (I["bud"].strategy == "B1__q20"), "uplift_vs_p0_dr"].iloc[0])
    L.append(f"3. **成本上涨到什么程度策略就不值得？** 在 `g=40%` 假设下，全量 P1 的单封盈亏平衡成本 "
             f"c* = ${cstar_40:.4f}（高于登记网格最大值 $0.10，即全部登记成本情景下按点估计均为正，"
             f"但收入增量 CI 跨零使 c* 自身区间很宽）；B1 Top20% 相对 P0 的 c* = "
             f"${breakeven_cost(.4, b1_dr_p0, .2):.4f}。"
             "超过上述成本，按点估计增量贡献利润转负。")
    inv20 = inv[(np.isclose(inv.g, 0.4)) & (np.isclose(inv.c, 0.05))]
    L.append("4. **是否值得花钱开发和维护个性化模型？** 在 `q=20%`、`g=40%`、`c=$0.05` 假设下，"
             "相对历史消费排序 B1 的带符号预计贡献利润差 F* 分别为 "
             + "、".join(f"{r['strategy']} {r['f_star_total']:+,.2f} 美元" for r in inv20.to_dict("records"))
             + "（均为负，仅代表相对 B1 的预计贡献利润缺口，不能解释为负的可投入预算；"
             "可承担的非负额外固定投入 `AffordableInvestment = max(0, F*) = $0`）。"
             "当前保留样本的收益点估计尚不足以支持新增模型投入，不虚构实际搭建成本。\n")

    L.append("## 三、全量营销经济可行性（任务三）\n")
    a_rows = scen[(scen.scenario == "A_full_marketing") & (np.isclose(scen.g, 0.4)) &
                  (np.isclose(scen.c, 0.05))]
    L.append("下表为 `g=40%, c=$0.05` 情景（全部 12 组见 `phase7_profit_scenarios.csv`）；"
             "重复策略保留完整结果，图表展示层去重。"
             "`marketing_roi_vs_p0` 为绝对营销 ROI，`incremental_roi` 为本行比较的增量 ROI（同预算为 N/A）：\n")
    L.append("| 策略 | q | ΔR vs P0 | Δ毛利 | 发送成本 | Δ贡献利润 | 预计总增量贡献利润($) | ΔΠ_1000 | 绝对营销 ROI | 增量 ROI | 利润 95% CI | 动作等价组 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for r in a_rows.to_dict("records"):
        L.append(f"| {r['strategy']} | {r['q_a']:.0%} | {f(r['delta_revenue'])} "
                 f"| {f(r['delta_gross_margin'])} | {f(r['delta_cost'])} | {f(r['delta_profit'])} "
                 f"| {f(r['total_profit'], 2)} | {f(r['profit_per_1000_difference'], 2)} | {f(r['marketing_roi_vs_p0'], 2)} "
                 f"| {f(r['incremental_roi'], 2)} "
                 f"| [{f(r['ci_low_profit'])}, {f(r['ci_high_profit'])}] | {r['equivalent_policy_group']} |")
    c00 = scen[(scen.scenario == "A_full_marketing") & (scen.strategy == "P1") &
               (np.isclose(scen.g, 0.4)) & (np.isclose(scen.c, 0.0))].iloc[0]
    c10 = scen[(scen.scenario == "A_full_marketing") & (scen.strategy == "P1") &
               (np.isclose(scen.g, 0.4)) & (np.isclose(scen.c, 0.10))].iloc[0]
    L.append(f"\n**成本从 $0 升至 $0.10 的变化**（P1，`g=40%`）：人均增量贡献利润由 "
             f"{f(c00.delta_profit)} 降至 {f(c10.delta_profit)}，绝对营销 ROI 由 N/A（`c=0` 无邮件投入）"
             f"降至 {f(c10.marketing_roi_vs_p0, 2)}；"
             f"单封盈亏平衡成本 c* = ${cstar_40:.4f}，高于网格最大成本 $0.10（即全部登记成本情景下"
             "按点估计均为正，但利润 CI 在各情景均跨零）。\n")

    L.append("## 四、有限预算策略价值（任务四）\n")
    L.append("三套基准：`P0`（执行营销是否值得）、`B0`（精准筛选相对随机触达的价值）、"
             "`B1`（个性化建模相对历史消费排序值多少钱）。下表为 `q=20%, g=40%, c=$0.05`：\n")
    L.append("| 策略 | 基准 | 比较类型 | ΔR | Δ成本 | Δ贡献利润 | 预计总增量贡献利润($) | 每千封利润差($) | 增量 ROI | 利润 95% CI |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    b20 = scen[(scen.scenario == "B_budget") & (np.isclose(scen.budget_share, 0.2)) &
               (np.isclose(scen.g, 0.4)) & (np.isclose(scen.c, 0.05))]
    for r in b20.to_dict("records"):
        L.append(f"| {r['strategy']} | {r['baseline']} | {r['comparison_type']} | {f(r['delta_revenue'])} "
                 f"| {f(r['delta_cost'])} | {f(r['delta_profit'])} | {f(r['total_profit'], 2)} "
                 f"| {f(r['profit_per_1000_difference'], 2)} | {f(r['incremental_roi'], 2)} "
                 f"| [{f(r['ci_low_profit'])}, {f(r['ci_high_profit'])}] |")
    L.append("\n**Phase 7.1 修正说明**：同预算比较（840 行）下增量发送成本为零，"
             "增量 ROI 标 `N/A`，每千封利润差 = `1000 × ΔΠ/q_A`；策略自身比较的利润差、"
             "每千封利润差均为 `0`，不再出现 −100% ROI。绝对营销 ROI 单独列于 `marketing_roi_vs_p0`。"
             "表中 `总利润` 均指相对对应基准的当前 12,800 人预计总增量贡献利润。\n")
    L.append("**数学断言与等价性**：`q=100%` 时 7 种预算策略均退化为 P1（`V=$1.318366`，相对 P0 与 P1 完全一致，"
             "相对 B0/B1 差值为 0，统一归入 P1 等价组）；同预算策略间成本与统一正毛利率不改变利润排序。"
             "等价分组分三类：①冻结动作向量完全一致的策略（如 P1 与 P5/P6 中推荐统一男士邮件的模型）；"
             "②100% 预算数学退化为 P1；③B0 解析随机策略（无冻结确定性动作向量，标 `ANALYTIC_RANDOM`）。\n")

    L.append("## 五、核心案例：B1 Top20% vs P1 全量发送（任务五）\n")
    L.append("`ΔR = +$0.02556253`，`Δq = −0.8`，故 `ΔΠ(B1,P1) = 0.02556253g + 0.8c`；"
             "12 组 `(g,c)` 情景全部点估计为正，但收入差 Bootstrap 95% CI "
             "`[−$0.4253, +$0.4902]` 与渐近 CI `[−$0.5505, +$0.6016]` 均跨零，**未证非劣或等效**。\n")
    L.append("| g | c | 发送量变化 | 人均成本节约 | 样本总成本节约($) | Δ毛利 | Δ贡献利润 | 预计总增量贡献利润变化($) | 渐近利润 CI | Bootstrap 利润 CI |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for r in top20.to_dict("records"):
        L.append(f"| {r['g']:.0%} | ${r['c']:.2f} | {int(r['send_count_change']):,} "
                 f"| {r['send_cost_saving_per_customer']:.4f} | {r['send_cost_saving']:.2f} "
                 f"| {r['delta_gross_margin']:.4f} "
                 f"| {r['delta_profit']:.4f} | {r['total_profit_change']:.2f} "
                 f"| [{r['ci_low_profit_asymptotic']:.4f}, {r['ci_high_profit_asymptotic']:.4f}] "
                 f"| [{r['ci_low_profit_bootstrap']:.4f}, {r['ci_high_profit_bootstrap']:.4f}] |")
    L.append("\n三层事实：**①发送量降低 80% 是策略规则确定的事实；"
             "②发送成本降低 80% 依赖统一单封边际成本假设；"
             "③贡献利润改善仍然存在收入差异及其不确定性风险**。"
             "需要特别说明：12 组 `(g,c)` 情景共享完全相同的收入估计与区间，"
             "12/12 组点估计为正、0/12 组 Bootstrap 区间排除零，**不构成 12 次独立验证**。\n")

    L.append("## 六、盈亏平衡分析（任务六，Phase 7.1 口径修正）\n")
    be_a = be[(be.scenario == "A_full_marketing") & (np.isclose(be.g, 0.4))]
    L.append("`g=40%` 下各全量策略相对 P0 的单封盈亏平衡成本 `c* = gΔR/q`（正收入增量才有通常解释）：\n")
    L.append("| 策略 | ΔR vs P0 | q | c* | c* 收入 CI 转换区间 | 点估计状态 | 原因 |")
    L.append("|---|---:|---:|---:|---|---|---|")
    for r in be_a.to_dict("records"):
        L.append(f"| {r['strategy']} | {f(r['delta_revenue'])} | {r['q_a']:.0%} "
                 f"| {f(r['breakeven_cost'])} | [{f(r['breakeven_cost_ci_low'])}, "
                 f"{f(r['breakeven_cost_ci_high'])}] | {r['point_estimate_state']} | {r['reason']} |")
    L.append("\n**成本临界点适用性**：仅当 `q_A ≠ q_B` 时存在有限单封成本临界点；"
             "相同触达比例下发送成本完全抵消，成本临界点、毛利率临界点及其区间均标 `N/A`，"
             "`threshold_applicable=False`，并按收入点估计区分「所有成本下持平 / 始终占优 / 始终处于劣势」。"
             "保留负的代数临界点时，明确标记为「非负成本范围内不存在交点」。"
             "B1 Top20% vs P1 的两策略成本临界点（因 `q_B1 − q_P1 = −0.8 < 0`，"
             "`ΔΠ(B1,P1) = 0.02556g + 0.8c`，在 `g>0, c≥0` 下恒为正；"
             "但该结论仅针对利润点估计，收入差 CI 跨零意味着无法排除 B1 收入低于 P1 的情形）。\n")

    L.append("## 七、预算扩张与边际收益（任务七，探索性）\n")
    L.append("沿历史消费排序扩张时，边际收入点估计总体下降；覆盖率超过 20% 后各扩张区间估计不确定性较大，"
             "尚不足以确定最优触达比例（最后两档由 −$0.2167 回升至 −$0.1603，并非严格单调递减）。"
             "完整分档结果见 `phase7_marginal_returns.csv`；该分析基于冻结 B1 名单，"
             "不得据此重新学习最优触达阈值或宣称网格内最高点为总体最优预算。\n")

    L.append("## 八、模型建设的经济价值上限（任务八，Phase 7.1 补充可承担投入）\n")
    L.append("`F* = N[g(V_model − V_B1) − c(q_model − q_B1)]`，同预算下 `F* = Ng(V_model − V_B1)`；"
             "`f_star_total` 为模型相对 B1 的**带符号预计贡献利润差**，"
             "`AffordableInvestment = max(0, f_star_total)` 才是可承担的非负额外固定投入。"
             "三模型在 20% 预算下相对 B1 收入差均为负，故全部 `(g,c)` 情景下 F* 点估计为负，"
             "可承担非负额外固定投入为 `$0`（带符号区间保留，不截断以掩盖不确定性）。"
             "统一表述：**当前保留样本的收益点估计尚不足以支持新增模型投入**。"
             "完整 36 行区间见 `phase7_model_investment_value.csv`。\n")

    L.append("## 九、三层商业建议与下一轮实验（任务九）\n")
    L.append("1. **当前可实施**：保留统一男士邮件作为全量营销基准；预算受限时优先历史消费排序；"
             "暂缓大规模投入复杂个性化系统。")
    L.append("2. **需进一步验证**：B1 Top20% 与全量营销的贡献利润差异、预算扩张各档边际收益、"
             "不同营销内容对商品偏好客群的长期价值。")
    L.append("3. **下一轮随机实验**：见 `docs/next_experiment_proposal.md`，含不发送/B1 Top20%/"
             "全量男士邮件/必要时冻结个性化候选四臂，非劣性界值事前确定，并明确数据缺少退订、"
             "投诉与长期价值信息。\n")
    L.append("## 十、冻结文件哈希核验\n")
    for k, v in hashes.items():
        L.append(f"- `{k}`: `{v}`")
    L.append("\n**停止条件**：Phase 7.1 完成后停在独立评审，不进入 Phase 8，不上传 GitHub，不修改测试集策略。\n")
    (REPORTS / "phase7_profit_report.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    I = load_inputs()
    hashes = frozen_sha256()
    scen = build_profit_scenarios(I)
    be = build_break_even(I, scen)
    top20 = build_top20_vs_full(I)
    inv = build_model_investment_value(I, scen)

    scen.to_csv(REPORTS / "phase7_profit_scenarios.csv", index=False, encoding="utf-8-sig")
    be.to_csv(REPORTS / "phase7_break_even.csv", index=False, encoding="utf-8-sig")
    top20.to_csv(REPORTS / "phase7_top20_vs_full.csv", index=False, encoding="utf-8-sig")
    inv.to_csv(REPORTS / "phase7_model_investment_value.csv", index=False, encoding="utf-8-sig")

    e = I["expl"].set_index(["strategy_a", "strategy_b"])
    results = {
        "phase": "Phase 7.1 financial metric baseline corrections & experiment proposal calibration",
        "n_test": N_TEST, "c_grid": C_GRID, "g_grid": G_GRID, "q_grid": Q_GRID,
        "assumptions_note": "All c/g/q scenarios are analytical assumptions, NOT Hillstrom actual costs or margins.",
        "scenario_row_semantics": "1,500 scenario calculation records (not independent experiments/strategies); "
                                  "A_full_marketing and C_dynamic share the same 10 full strategies; "
                                  "same-budget incremental ROI is NaN and cost threshold is N/A.",
        "v_p0": I["v_p0"], "v_p1": I["v_p1"],
        "p1_vs_p0_dr": float(I["full"].loc[I["full"].strategy == "P1", "uplift_vs_p0_dr"].iloc[0]),
        "b1_vs_p1_dr": float(e.loc[("B1__q20", "P1"), "diff_dr"]),
        "b1_vs_p1_boot_ci": [float(e.loc[("B1__q20", "P1"), "boot_ci_low"]),
                             float(e.loc[("B1__q20", "P1"), "boot_ci_high"])],
        "n_scenario_rows": len(scen), "n_break_even_rows": len(be),
        "n_top20_rows": len(top20), "n_investment_rows": len(inv),
        "frozen_sha256": hashes,
        "q100_degeneracy_assertion": "passed: all 7 budget strategies equal P1 at q=100%",
    }
    (REPORTS / "phase7_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    build_report(I, scen, be, top20, inv, hashes)
    print("Phase 7 profit analysis complete:", len(scen), "scenario rows,",
          len(be), "break-even rows,", len(top20), "top20 rows,", len(inv), "investment rows.", flush=True)


if __name__ == "__main__":
    main()
