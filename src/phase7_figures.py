"""Phase 7 figures Fig41-Fig47 (PNG 180dpi + SVG). All cost/margin values are scenario assumptions."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
ASSETS = ROOT / "assets"
REPORTS = ROOT / "reports"

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3"]
NOTE = "情景假设（非企业真实成本/毛利率）；n=12,800，购买=115；DR 主评价模型 M4-P_A_spend"


def save_fig(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ASSETS / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    scen = pd.read_csv(REPORTS / "phase7_profit_scenarios.csv")
    be = pd.read_csv(REPORTS / "phase7_break_even.csv")
    top20 = pd.read_csv(REPORTS / "phase7_top20_vs_full.csv")
    inv = pd.read_csv(REPORTS / "phase7_model_investment_value.csv")
    marg = pd.read_csv(REPORTS / "phase7_marginal_returns.csv")

    # Fig41: strategy incremental contribution profit (g=40%, c=$0.05), deduplicated in display
    d = scen[(scen.scenario == "A_full_marketing") & np.isclose(scen.g, 0.4) &
             np.isclose(scen.c, 0.05)].drop_duplicates("equivalent_policy_group")
    d = d[d.strategy != "P0"].copy().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(d))
    ax.bar(x, d.delta_profit, color=[COLORS[0] if s.startswith("P1") else COLORS[1] for s in d.strategy])
    ax.errorbar(x, d.delta_profit,
                yerr=[d.delta_profit - d.ci_low_profit, d.ci_high_profit - d.delta_profit],
                fmt="none", ecolor="#333333", elinewidth=1.4, capsize=4)
    for i, r in d.iterrows():
        ax.text(i, r.ci_high_profit + 0.006, f"${r.delta_profit:.4f}", ha="center", fontsize=8.5)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("P5__", "P5·").replace("M4-P_A_spend", "M4-P_A")
                        .replace("M7-A_TwoPart", "M7-A").replace("M6-L_A_spend", "M6-L_A")
                        for s in d.strategy], rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("人均增量贡献利润（$，相对 P0）")
    ax.set_title(f"Fig41 全量营销各策略增量贡献利润比较（g=40%，c=$0.05；动作等价组去重）\n{NOTE}")
    ax.set_ylim(d.ci_low_profit.min() - 0.03, d.ci_high_profit.max() + 0.07)
    save_fig(fig, "fig41_strategy_contribution_profit")

    # Fig42: gross margin x email cost heatmap for P1 vs P0
    p1 = scen[(scen.scenario == "A_full_marketing") & (scen.strategy == "P1")]
    piv = p1.pivot(index="g", columns="c", values="delta_profit")
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    sns.heatmap(piv, annot=True, fmt=".4f", cmap="RdYlGn", center=0,
                annot_kws={"size": 10}, cbar_kws={"label": "人均增量贡献利润（$）"}, ax=ax)
    ax.set_xlabel("单封邮件边际成本 c（$，情景假设）")
    ax.set_ylabel("商品毛利率 g（情景假设）")
    ax.set_title(f"Fig42 毛利率 × 单封邮件成本热力图（P1 相对 P0 人均增量贡献利润）\n{NOTE}")
    save_fig(fig, "fig42_margin_cost_heatmap")

    # Fig43: reach share vs contribution profit (B1 vs P0), 4 cost lines at g=40%
    b1 = scen[(scen.scenario == "B_budget") & (scen.baseline == "P0") &
              (scen.strategy.str.startswith("B1__")) & np.isclose(scen.g, 0.4)]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for i, c in enumerate(sorted(b1.c.unique())):
        sub = b1[np.isclose(b1.c, c)].sort_values("budget_share")
        ax.plot(sub.budget_share * 100, sub.delta_profit, marker="o", lw=2,
                color=COLORS[i], label=f"c=${c:.2f}")
    ax.axhline(0, color="k", lw=1, ls="--")
    ax.set_xlabel("触达比例（历史消费排序 B1，%）")
    ax.set_ylabel("人均增量贡献利润（$，相对 P0）")
    ax.set_title(f"Fig43 触达比例与预计贡献利润曲线（g=40%；成本敏感性体现在不同触达规模）\n{NOTE}")
    ax.legend(title="单封成本（情景假设）")
    save_fig(fig, "fig43_reach_profit_curve")

    # Fig44: marginal returns of B1 expansion
    m = marg[(np.isclose(marg.g, 0.4)) & (np.isclose(marg.c, 0.05))].reset_index(drop=True)
    labels = [f"{r['q_from']:.0%}→{r['q_to']:.0%}\n(+{int(r['added_sends']):,}人)" for r in m.to_dict("records")]
    x = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x, m.marginal_revenue_per_send, color=COLORS[0], alpha=0.85, label="边际收入 MR/封")
    ax.errorbar(x, m.marginal_revenue_per_send,
                yerr=[m.marginal_revenue_per_send - m.ci_low_marginal_revenue,
                      m.ci_high_marginal_revenue - m.marginal_revenue_per_send],
                fmt="none", ecolor="#333333", elinewidth=1.4, capsize=4)
    ax.bar(x + 0.32, m.marginal_profit_per_send, width=0.42, color=COLORS[3], alpha=0.85,
           label="边际贡献利润 MP/封（g=40%, c=$0.05）")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x + 0.16)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("每新增一次发送的边际金额（$）")
    ax.set_title(f"Fig44 历史消费排序 B1 预算扩张边际收益（探索性；误差线为 MR 95% CI）\n{NOTE}")
    ax.legend()
    ax.set_ylim(min(m.ci_low_marginal_revenue.min(), m.marginal_profit_per_send.min()) - 0.6,
                m.ci_high_marginal_revenue.max() + 0.6)
    save_fig(fig, "fig44_budget_marginal_returns")

    # Fig45: B1 Top20% vs P1 across 12 (g,c) combos with asymptotic & bootstrap CI
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    x = np.arange(len(top20))
    labels = [f"g={int(r['g']*100)}%\nc=${r['c']:.2f}" for r in top20.to_dict("records")]
    ax.bar(x, top20.delta_profit, color=COLORS[2], alpha=0.85, label="Δ贡献利润点估计")
    ax.errorbar(x, top20.delta_profit,
                yerr=[top20.delta_profit - top20.ci_low_profit_asymptotic,
                      top20.ci_high_profit_asymptotic - top20.delta_profit],
                fmt="o", ms=4, ecolor=COLORS[0], elinewidth=1.3, capsize=3,
                label="渐近 95% CI")
    ax.errorbar(x + 0.14, top20.delta_profit,
                yerr=[top20.delta_profit - top20.ci_low_profit_bootstrap,
                      top20.ci_high_profit_bootstrap - top20.delta_profit],
                fmt="s", ms=4, ecolor=COLORS[3], elinewidth=1.3, capsize=3,
                label="Bootstrap 95% CI")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("人均增量贡献利润差（$，B1 Top20% − P1）")
    ax.set_title(f"Fig45 B1 Top20% vs 全量发送：12 组情景利润差与不确定性（全部 CI 跨零）\n{NOTE}")
    ax.legend(fontsize=9)
    save_fig(fig, "fig45_top20_vs_full")

    # Fig46: break-even per-email cost at g=40% (only applicable cost thresholds)
    d = be[(be.scenario == "A_full_marketing") & np.isclose(be.g, 0.4) &
           (be.threshold_applicable) & (be.delta_revenue > 0)].drop_duplicates("breakeven_cost").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    y = np.arange(len(d))
    ax.errorbar(d.breakeven_cost, y,
                xerr=[d.breakeven_cost - d.breakeven_cost_ci_low,
                      d.breakeven_cost_ci_high - d.breakeven_cost],
                fmt="o", color=COLORS[0], ecolor=COLORS[0], elinewidth=1.6, capsize=4, ms=7)
    ax.axvline(0.10, color=COLORS[3], ls="--", lw=1.5, label="登记网格最大成本 $0.10")
    for i, r in d.iterrows():
        ax.text(r.breakeven_cost_ci_high + 0.02, i, f"c*=${r.breakeven_cost:.4f}", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("P5__", "P5·").replace("M4-P_A_spend", "M4-P_A")
                        .replace("M7-A_TwoPart", "M7-A").replace("M6-L_A_spend", "M6-L_A")
                        for s in d.strategy], fontsize=9)
    ax.set_xlabel("单封邮件盈亏平衡成本 c*（$，g=40%）")
    ax.set_title(f"Fig46 各策略单封邮件盈亏平衡成本与收入 CI 转换区间（情景假设）\n{NOTE}")
    ax.legend()
    ax.set_xlim(min(d.breakeven_cost_ci_low.min() - 0.03, -0.05),
                max(d.breakeven_cost_ci_high.max() + 0.12, 0.55))
    save_fig(fig, "fig46_breakeven_cost")

    # Fig47: model investment value upper bound F*
    d = inv[(np.isclose(inv.g, 0.4)) & (np.isclose(inv.c, 0.05))].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    x = np.arange(len(d))
    ax.bar(x, d.f_star_total, color=COLORS[3], alpha=0.85)
    ax.errorbar(x, d.f_star_total,
                yerr=[d.f_star_total - d.f_star_ci_low, d.f_star_ci_high - d.f_star_total],
                fmt="o", color="#222222", ecolor="#222222", elinewidth=1.4, capsize=4, ms=5)
    for i, r in d.iterrows():
        ax.text(i, r.f_star_ci_high + 80, f"${r.f_star_total:,.0f}", ha="center", fontsize=9)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("__q20", "") for s in d.strategy])
    ax.set_ylabel("相对 B1 的带符号贡献利润差 F*（$，当前样本 12,800 人）\n可承担非负额外固定投入 = max(0, F*) = $0")
    ax.set_title(f"Fig47 个性化模型相对 B1 的经济价值上限（q=20%，g=40%，c=$0.05）\n{NOTE}\n"
                 "F* 点估计全部为负：当前保留样本的收益点估计尚不足以支持新增模型投入")
    ax.set_ylim(min(d.f_star_ci_low.min() - 400, -500), 500)
    save_fig(fig, "fig47_model_investment_value")
    print("Phase 7 figures Fig41-Fig47 saved (PNG 180dpi + SVG).", flush=True)


if __name__ == "__main__":
    main()
