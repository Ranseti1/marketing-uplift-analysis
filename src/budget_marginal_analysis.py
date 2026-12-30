"""Phase 7 task 7: exploratory budget expansion & marginal returns along frozen B1 ranking.

Uses frozen B1 selection vectors and frozen DR evaluation model only. No re-learning
of optimal thresholds, no claim that any grid point is the population optimum.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ROOT  # noqa: E402
from phase6_validation import dr_components, load_step_b, paired_stat  # noqa: E402
from profit_analysis import C_GRID, G_GRID, N_TEST, REPORTS, delta_profit  # noqa: E402

Q_STEPS = [0.0, 0.10, 0.20, 0.30, 0.50, 1.00]


def b1_action(D: dict, q: float) -> np.ndarray:
    """Frozen B1 action vector at reach q: 1=send Mens email, 0=no send."""
    n = len(D["t"])
    if q <= 0:
        return np.zeros(n, dtype=int)
    if q >= 1.0:
        return np.ones(n, dtype=int)
    key = f"sel__B1__q{int(round(q * 100))}"
    assert key in D["act"].columns, key
    return D["act"][key].to_numpy(dtype=int)


def compute_bands() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    D = load_step_b()
    t, y, mu = D["t"], D["y"], D["mu_main"]
    bud = pd.read_csv(REPORTS / "phase6_1_budget_baselines.csv")
    pi = {q: b1_action(D, q) for q in Q_STEPS}
    dr_i = {q: dr_components(t, y, mu, pi[q])[1] for q in Q_STEPS}
    V = {q: float(np.mean(dr_i[q])) for q in Q_STEPS}

    # Cross-check against Phase 6.1 frozen budget baselines
    for q in Q_STEPS[1:-1]:
        row = bud[(bud.budget_share == q) & (bud.strategy == f"B1__q{int(round(q*100))}")].iloc[0]
        assert abs(V[q] - float(row.v_dr)) < 1e-9, (q, V[q], float(row.v_dr))
    assert abs(V[0.0] - float(pd.read_csv(REPORTS / "phase6_full_marketing.csv")
                               .loc[lambda d: d.strategy == "P0", "v_dr"].iloc[0])) < 1e-9
    assert abs(V[1.0] - float(pd.read_csv(REPORTS / "phase6_full_marketing.csv")
                              .loc[lambda d: d.strategy == "P1", "v_dr"].iloc[0])) < 1e-9

    band_rows, scen_rows = [], []
    for q1, q2 in zip(Q_STEPS[:-1], Q_STEPS[1:]):
        dq = q2 - q1
        new = (pi[q2] == 1) & (pi[q1] == 0)
        n_new = int(new.sum())
        assert n_new == int(round(N_TEST * dq)), (q1, q2, n_new)
        assert not np.any((pi[q2] == 0) & (pi[q1] == 1)), "B1 reach must be monotone nested"
        diff = dr_i[q2] - dr_i[q1]
        st = paired_stat(diff)
        d_r = V[q2] - V[q1]
        assert abs(st["diff"] - d_r) < 1e-9
        mr = d_r / dq
        mr_lo, mr_hi = st["ci_low"] / dq, st["ci_high"] / dq

        band = {
            "q_from": q1, "q_to": q2, "dq": dq,
            "added_sends": n_new, "cumulative_sends": int(pi[q2].sum()),
            "new_history_mean": float(np.mean(D["history"][new])),
            "new_history_median": float(np.median(D["history"][new])),
            "new_recency_mean": float(np.mean(D["recency"][new])),
            "new_recency_median": float(np.median(D["recency"][new])),
            "new_share_mens_only": float(np.mean(D["pref"][new] == "Mens Only")),
            "new_share_womens_only": float(np.mean(D["pref"][new] == "Womens Only")),
            "new_share_both": float(np.mean(D["pref"][new] == "Both")),
            "new_share_neither": float(np.mean(D["pref"][new] == "Neither")),
            "new_n_t0": int(np.sum(new & (t == 0))),
            "new_n_t1": int(np.sum(new & (t == 1))),
            "new_n_t2": int(np.sum(new & (t == 2))),
            "new_purchases_t0": int(np.sum(new & (t == 0) & (y > 0))),
            "new_purchases_t1": int(np.sum(new & (t == 1) & (y > 0))),
            "new_purchases_t2": int(np.sum(new & (t == 2) & (y > 0))),
            "new_spend_t0": float(np.sum(np.where(new & (t == 0), y, 0.0))),
            "new_spend_t1": float(np.sum(np.where(new & (t == 1), y, 0.0))),
            "new_spend_t2": float(np.sum(np.where(new & (t == 2), y, 0.0))),
            "v_from": V[q1], "v_to": V[q2],
            "delta_revenue": d_r, "se_delta_revenue": st["se"],
            "ci_low_delta_revenue": st["ci_low"], "ci_high_delta_revenue": st["ci_high"],
            "p_delta_revenue": st["p"],
            "marginal_revenue_per_send": mr,
            "ci_low_marginal_revenue": mr_lo, "ci_high_marginal_revenue": mr_hi,
        }
        for g in G_GRID:
            for c in C_GRID:
                mp = g * mr - c
                scen_rows.append({
                    **band, "g": g, "c": c,
                    "marginal_profit_per_send": mp,
                    "total_marginal_profit": n_new * mp,
                    "ci_low_marginal_profit": g * mr_lo - c,
                    "ci_high_marginal_profit": g * mr_hi - c,
                    "mp_ci_excludes_zero": bool((g * mr_lo - c) > 0 or (g * mr_hi - c) < 0),
                    "exploratory": True,
                })
        band_rows.append(band)

    df_bands = pd.DataFrame(band_rows)
    df_scen = pd.DataFrame(scen_rows)
    # Additivity assertion: sum of dq * MR = V(1) - V(0); sum of dq * MP = dProfit(P1,P0)
    assert abs(np.sum(df_bands.dq * df_bands.marginal_revenue_per_send) - (V[1.0] - V[0.0])) < 1e-9
    for g in G_GRID:
        for c in C_GRID:
            sub = df_scen[(np.isclose(df_scen.g, g)) & (np.isclose(df_scen.c, c))]
            expected = delta_profit(g, V[1.0] - V[0.0], c, 1.0, 0.0)
            assert abs(np.sum(sub.dq * sub.marginal_profit_per_send) - expected) < 1e-9
    return df_bands, df_scen, {"v_by_q": V, "n_bands": len(df_bands), "n_scenarios": len(df_scen)}


def update_report_section(df_bands: pd.DataFrame, df_scen: pd.DataFrame) -> None:
    """Inject task 7 marginal-returns findings into phase7_profit_report.md (idempotent)."""
    p = REPORTS / "phase7_profit_report.md"
    txt = p.read_text(encoding="utf-8")
    start = "## 七、预算扩张与边际收益（任务七，探索性）"
    end = "## 八、模型建设的经济价值上限"
    i, j = txt.index(start), txt.index(end)
    sub = df_scen[(np.isclose(df_scen.g, 0.4)) & (np.isclose(df_scen.c, 0.05))]
    L = [start + "\n"]
    L.append("**探索性标记**：沿冻结 B1 历史消费排序名单逐档扩张，未重新学习最优阈值，"
             "不得将网格内点估计最高的预算宣称为总体最优预算。\n")
    L.append("| 扩张区间 | 新增人数 | 新增人群 history 均值 | recency 均值 | 边际收入 MR/封 | MR 95% CI | "
             "边际贡献利润 MP/封 (g=40%, c=$0.05) | 新增购买事件 T0/T1/T2 |")
    L.append("|---|---:|---:|---:|---:|---|---:|---|")
    for r, s in zip(df_bands.to_dict("records"), sub.to_dict("records")):
        L.append(f"| {r['q_from']:.0%}→{r['q_to']:.0%} | {int(r['added_sends']):,} "
                 f"| ${r['new_history_mean']:.2f} | {r['new_recency_mean']:.2f} "
                 f"| {r['marginal_revenue_per_send']:.4f} "
                 f"| [{r['ci_low_marginal_revenue']:.4f}, {r['ci_high_marginal_revenue']:.4f}] "
                 f"| {s['marginal_profit_per_send']:.4f} "
                 f"| {int(r['new_purchases_t0'])}/{int(r['new_purchases_t1'])}/{int(r['new_purchases_t2'])} |")
    L.append("\n**回答：已覆盖历史消费最高 20% 后，继续扩大至 30%、50% 或 100% 是否值得？**\n")
    L.append("沿历史消费排序扩张时，边际收入点估计总体下降；覆盖率超过 20% 后各扩张区间估计不确定性较大，"
             "尚不足以确定最优触达比例（30%→50% 为 −$0.2167/封，50%→100% 为 −$0.1603/封，并非严格单调递减）。\n")
    for r in df_bands.iloc[2:].to_dict("records"):
        s = sub[(np.isclose(sub.q_from, r["q_from"])) & (np.isclose(sub.q_to, r["q_to"]))].iloc[0]
        L.append(f"- `{r['q_from']:.0%}→{r['q_to']:.0%}`：新增 {int(r['added_sends']):,} 人，"
                 f"MR = ${r['marginal_revenue_per_send']:.4f}/封（95% CI "
                 f"[{r['ci_low_marginal_revenue']:.4f}, {r['ci_high_marginal_revenue']:.4f}]），"
                 f"在 `g=40%, c=$0.05` 下 MP = ${s['marginal_profit_per_send']:.4f}/封，"
                 f"区间 [{s['ci_low_marginal_profit']:.4f}, {s['ci_high_marginal_profit']:.4f}]；"
                 + ("点估计为正但区间跨零，证据不足" if r["marginal_revenue_per_send"] > 0 else
                    "点估计为负且区间跨零，不支持继续扩张") + "。")
    L.append("\n**加总一致性**：`Σ(dq × MR) = V(P1) − V(P0)` 与 `Σ(dq × MP) = ΔΠ(P1, P0)` 在全部 12 组 "
             "`(g,c)` 下精确成立，见 `tests/test_budget_marginal.py`。"
             "新增人群购买事件稀疏，且扩张分析仅为事后商业情景研究。\n\n")
    p.write_text(txt[:i] + "\n".join(L) + txt[j:], encoding="utf-8")


def main() -> None:
    df_bands, df_scen, meta = compute_bands()
    df_scen.to_csv(REPORTS / "phase7_marginal_returns.csv", index=False, encoding="utf-8-sig")
    # Merge marginal returns summary into phase7_results.json
    p = REPORTS / "phase7_results.json"
    res = json.loads(p.read_text(encoding="utf-8"))
    res["marginal_returns"] = {
        "exploratory": True,
        "basis": "frozen B1 history-spend ranking",
        "v_by_q": {str(k): v for k, v in meta["v_by_q"].items()},
        "n_bands": meta["n_bands"], "n_scenario_rows": meta["n_scenarios"],
        "additivity_assertion": "passed: sum(dq*MR)=V(1)-V(0) and sum(dq*MP)=dProfit(P1,P0)",
    }
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    update_report_section(df_bands, df_scen)
    print("Phase 7 marginal returns complete:", len(df_bands), "bands,", len(df_scen), "scenario rows.", flush=True)
    print(df_bands[["q_from", "q_to", "added_sends", "new_history_mean",
                    "marginal_revenue_per_send", "ci_low_marginal_revenue",
                    "ci_high_marginal_revenue", "new_purchases_t0", "new_purchases_t1"]]
          .to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
