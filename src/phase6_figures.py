"""Phase 6 figures Fig33-Fig38 (PNG 180dpi + SVG), holdout test set, pre-registered."""
from __future__ import annotations

import json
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


def save_fig(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ASSETS / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    res = json.loads((REPORTS / "phase6_results.json").read_text(encoding="utf-8"))
    a = pd.read_csv(REPORTS / "phase6_full_marketing.csv")
    b = pd.read_csv(REPORTS / "phase6_budget_strategies.csv")
    c = pd.read_csv(REPORTS / "phase6_dynamic_policy.csv")
    comp = pd.read_csv(REPORTS / "phase6_comparisons.csv")
    ov = pd.read_csv(REPORTS / "phase6_policy_overlap.csv")
    rob = pd.read_csv(REPORTS / "phase6_robustness.csv")
    dev_pol = pd.read_csv(REPORTS / "phase5b_policy_values.csv")
    n_test, n_conv = int(res["n_test"]), int(res["test_conversions"])
    base_note = f"n={n_test:,}，购买={n_conv}；DR 主评价模型 M4-P_A_spend；条件口径（未加权）"

    # Fig33: Scenario A forest plot (primary P5 vs P1, Holm)
    d = comp[comp.family == "A_primary"].reset_index(drop=True)
    r = rob[rob.family == "A_primary"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    y = np.arange(len(d))
    ax.errorbar(d.diff_dr, y, xerr=[d.diff_dr - d.ci_low, d.ci_high - d.diff_dr],
                fmt="o", color=COLORS[0], ecolor=COLORS[0], elinewidth=2, capsize=5, ms=8)
    for i, row in d.iterrows():
        ax.text(row.ci_high + 0.012, i,
                f"Holm p={row.p_holm:.3f}", va="center", fontsize=9)
    ax.axvline(0, color="k", lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("P5__", "P5 · ") for s in d.strategy_a])
    ax.set_xlabel("相对 P1（全部男士邮件）的 DR 人均收入差（$）")
    ax.set_title(f"Fig33 场景 A：个性化内容 vs 统一男士邮件（3 项 Holm）\n{base_note}")
    pad = (d.ci_high.max() - d.ci_low.min()) * 0.35 + 0.05
    ax.set_xlim(min(d.ci_low.min() - 0.02, -pad), d.ci_high.max() + pad)
    save_fig(fig, "fig33_scenario_a_forest")

    # Fig34: 20% budget 7 strategies value comparison
    b20 = b[(b.budget_share == 0.2)].copy().reset_index(drop=True)
    order = ["B0__q20", "B1__q20", "B2__q20", "B3__q20", "B4-A__q20", "B4-B__q20", "B4-C__q20"]
    b20["ord"] = b20.strategy.map({s: i for i, s in enumerate(order)})
    b20 = b20.sort_values("ord")
    fig, ax = plt.subplots(figsize=(12, 5.2))
    cols = ["#8C8C8C"] + [COLORS[1], COLORS[0], COLORS[3], COLORS[2], COLORS[4], COLORS[5]]
    ax.bar(range(len(b20)), b20.v_dr, color=cols[:len(b20)], width=0.68)
    for i, row in b20.iterrows():
        ax.text(i, row.v_dr + 0.015, f"${row.v_dr:.3f}", ha="center", va="bottom", fontsize=8)
        y2 = row.v_dr + 0.085 + (0.075 if i % 2 else 0.0)
        ax.text(i, y2, f"{row.incremental_revenue_per_1000_sends:.0f}/千次",
                ha="center", va="bottom", fontsize=7.5, color="#555555")
    ax.axhline(float(res["v_dr_p0"]), color=COLORS[3], ls="--", lw=1.2,
               label="P0（不发送）")
    ax.set_xticks(range(len(b20)))
    ax.set_xticklabels([s.replace("__q20", "") for s in b20.strategy], rotation=15)
    ax.set_ylabel("DR 人均收入（$，分母=全部 12,800 人）")
    ax.set_title(f"Fig34 场景 B：20% 预算（2,560 人）七种策略价值对比\n{base_note}；灰字为每千次触达增量收入")
    ax.legend(loc="upper left")
    ax.set_ylim(0, b20.v_dr.max() * 1.48)
    save_fig(fig, "fig34_budget_20pct_value")

    # Fig35: budget share sensitivity curves
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for i, s in enumerate(["B1", "B2", "B3", "B4-A", "B4-B", "B4-C"]):
        sub = b[b.strategy.str.startswith(s + "__q")].sort_values("budget_share")
        ax.plot(sub.budget_share * 100, sub.v_dr, "o-", color=COLORS[i + 1], lw=2,
                label=s + ("（历史价值基准）" if s == "B1" else ""))
    sub0 = b[b.strategy.str.startswith("B0__q")].sort_values("budget_share")
    ax.plot(sub0.budget_share * 100, sub0.v_dr, "s--", color=COLORS[0], lw=2,
            label="B0 随机触达（解析期望）")
    ax.axhline(float(res["v_dr_p1"]), color="k", ls=":", lw=1.2, label="P1 全量男士邮件")
    ax.set_xlabel("触达比例（%）")
    ax.set_ylabel("DR 人均收入（$）")
    ax.set_title(f"Fig35 预算扩张的边际价值（10%/20%/30%/50%）\n{base_note}")
    ax.legend(ncol=2, fontsize=9)
    save_fig(fig, "fig35_budget_share_curves")

    # Fig36: Top20% overlap heatmap (Jaccard)
    strats = ["B1", "B2", "B3", "B4-A", "B4-B", "B4-C"]
    M = pd.DataFrame(np.eye(len(strats)), index=strats, columns=strats)
    for r in ov.itertuples():
        sa = r.strategy_a.replace("__q20", "")
        sb = r.strategy_b.replace("__q20", "")
        if sa in strats and sb in strats:
            M.loc[sa, sb] = r.jaccard
            M.loc[sb, sa] = r.jaccard
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    sns.heatmap(M, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1,
                square=True, ax=ax, cbar_kws={"label": "Jaccard 重合率"})
    ax.set_title(f"Fig36 20% 预算 Top20% 客户名单重合率\n{base_note}；并列按 row_id 升序")
    save_fig(fig, "fig36_top20_overlap_heatmap")

    # Fig37: three-action distribution and DR value
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    labels = ["P1"] + [f"P6·{m.split('_')[0]}" for m in
                       ["M4-P_A_spend", "M7-A_TwoPart", "M6-L_A_spend"]]
    rows = [a[a.strategy == "P1"].iloc[0]] + [c[c.strategy.str.startswith("P6__")].iloc[i] for i in range(3)]
    shares = np.array([[r.action_share_T0, r.action_share_T1, r.action_share_T2] for r in rows]) * 100
    x = np.arange(len(labels))
    bot = np.zeros(len(labels))
    for j, (name, col) in enumerate(zip(["不发送 T0", "男士邮件 T1", "女士邮件 T2"],
                                        ["#B0B0B0", COLORS[0], COLORS[1]])):
        axes[0].bar(x, shares[:, j], bottom=bot, color=col, label=name)
        for i, v in enumerate(shares[:, j]):
            if v > 4:
                axes[0].text(i, bot[i] + v / 2, f"{v:.1f}%", ha="center", va="center",
                             fontsize=9, color="white")
        bot += shares[:, j]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("客户占比（%）")
    axes[0].set_title("三动作推荐分布")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=9)
    vals = np.array([r.v_dr for r in rows])
    axes[1].bar(x, vals, color=[COLORS[3]] + COLORS[2:5])
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.012, f"${v:.3f}", ha="center", fontsize=9)
    axes[1].axhline(float(res["v_dr_p1"]), color="k", ls="--", lw=1, label="P1 基准")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("DR 人均收入（$）")
    axes[1].set_title("DR 人均收入（越高于 P1 越好）")
    axes[1].legend()
    fig.suptitle(f"Fig37 场景 C：三动作动态营销（减少触达 {int(c.send_reduction_vs_p1.max())} 人）\n{base_note}",
                 fontsize=11)
    save_fig(fig, "fig37_dynamic_policy_actions")

    # Fig38: dev OOF vs holdout effect comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    models = ["M4-P_A_spend", "M7-A_TwoPart", "M6-L_A_spend"]
    short = ["M4-P_A", "M7-A", "M6-L_A"]
    dev_p5 = [float(dev_pol[(dev_pol.model_name == m) & (dev_pol.strategy == "P5")].excess_vs_p1_dr.iloc[0])
              for m in models]
    test_p5 = [float(comp[(comp.family == "A_primary") & (comp.strategy_a == f"P5__{m}")].diff_dr.iloc[0])
               for m in models]
    dev_p6 = [float(dev_pol[(dev_pol.model_name == m) & (dev_pol.strategy == "P6")].excess_vs_p1_dr.iloc[0])
              for m in models]
    test_p6 = [float(comp[(comp.family == "C_primary_P6_vs_P1") & (comp.strategy_a == f"P6__{m}")].diff_dr.iloc[0])
               for m in models]
    for ax, dv, tv, title in zip(axes, [dev_p5, dev_p6], [test_p5, test_p6],
                                 ["P5 相对 P1（场景 A）", "P6 相对 P1（场景 C）"]):
        x = np.arange(len(short))
        ax.bar(x - 0.18, dv, width=0.36, color=COLORS[0], label="开发集 OOF（51,200）")
        ax.bar(x + 0.18, tv, width=0.36, color=COLORS[1], label="保留测试集（12,800）")
        ax.axhline(0, color="k", lw=1)
        for i in range(len(short)):
            ax.text(x[i] - 0.18, dv[i] + (0.01 if dv[i] >= 0 else -0.01), f"{dv[i]:+.3f}",
                    ha="center", va="bottom" if dv[i] >= 0 else "top", fontsize=8)
            ax.text(x[i] + 0.18, tv[i] + (0.01 if tv[i] >= 0 else -0.01), f"{tv[i]:+.3f}",
                    ha="center", va="bottom" if tv[i] >= 0 else "top", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(short)
        ax.set_ylabel("DR 人均收入差（$）")
        ax.set_title(title)
        lo, hi = min(min(dv), min(tv)), max(max(dv), max(tv))
        ax.set_ylim(min(lo * 1.35, -0.02), max(hi * 1.35, 0.03))
        ax.legend(fontsize=9)
    fig.suptitle(f"Fig38 开发集 OOF 与保留测试集效果对比（方向不一致如实展示）\n{base_note}", fontsize=11)
    save_fig(fig, "fig38_dev_vs_holdout_effects")

    # ---------- Phase 6.1 figures ----------
    d4 = pd.read_csv(REPORTS / "phase6_1_b4c_diagnostics.csv")
    expl = pd.read_csv(REPORTS / "phase6_1_exploratory_bootstrap.csv")
    eqv = pd.read_csv(REPORTS / "phase6_1_policy_equivalence.csv")
    gnames = ["both_selected", "only_b1", "only_b4c", "neither"]
    glabels = ["共同选中\n(62人)", "仅 B1 选中", "仅 B4-C 选中", "均未选中"]
    d4 = d4.set_index("customer_group").loc[gnames].reset_index()

    # Fig39: B1 vs B4-C customer profile differences
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.6))
    x = np.arange(4)
    axes[0, 0].bar(x, d4.n, color=[COLORS[2], COLORS[0], COLORS[3], "#B0B0B0"], width=0.65)
    for i, v in enumerate(d4.n):
        axes[0, 0].text(i, v + 60, f"{int(v):,}", ha="center", fontsize=9)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(glabels)
    axes[0, 0].set_ylabel("客户人数")
    axes[0, 0].set_title("A. 四类客户规模（各选 2,560 人，仅 62 人重合）")

    w = 0.36
    axes[0, 1].bar(x - w / 2, d4.history_mean, width=w, color=COLORS[0], label="历史消费均值（$）")
    axes[0, 1].bar(x + w / 2, d4.recency_mean, width=w, color=COLORS[1], label="距最近购买（月）")
    for i in range(4):
        axes[0, 1].text(i - w / 2, d4.history_mean.iloc[i] + 12, f"{d4.history_mean.iloc[i]:.0f}",
                        ha="center", fontsize=8)
        axes[0, 1].text(i + w / 2, d4.recency_mean.iloc[i] + 0.15, f"{d4.recency_mean.iloc[i]:.1f}",
                        ha="center", fontsize=8)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(glabels)
    axes[0, 1].set_ylabel("历史消费（$）/ 距最近购买（月）")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].set_title("B. 历史价值与最近购买间隔")

    pred_cols = [("m6l_mu0_mean", "预测自然收入 mu0", COLORS[3]),
                 ("m6l_mu1_mean", "预测男士邮件收入 mu1", COLORS[0]),
                 ("m6l_tau_mens_mean", "预测增量 tau", COLORS[2])]
    for j, (col, lab, co) in enumerate(pred_cols):
        axes[1, 0].bar(x + (j - 1) * 0.26, d4[col], width=0.24, color=co, label=lab)
    axes[1, 0].axhline(0, color="k", lw=0.8)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(glabels)
    axes[1, 0].set_ylabel("冻结 M6-L_A 预测金额（$）")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].set_title("C. 冻结模型潜在收入与增量预测")

    for j, (col, lab, co) in enumerate([("purchases_t0", "Control 购买", "#B0B0B0"),
                                        ("purchases_t1", "Mens 购买", COLORS[0]),
                                        ("purchases_t2", "Womens 购买", COLORS[1])]):
        axes[1, 1].bar(x + (j - 1) * 0.26, d4[col], width=0.24, color=co, label=lab)
    for i in range(4):
        axes[1, 1].text(i, max(d4[["purchases_t0", "purchases_t1", "purchases_t2"]].iloc[i]) + 0.25,
                        f"{int(d4.purchases_t0.iloc[i]+d4.purchases_t1.iloc[i]+d4.purchases_t2.iloc[i])}",
                        ha="center", fontsize=8)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(glabels)
    axes[1, 1].set_ylabel("实际购买事件数")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].set_title("D. 实测购买事件（稀疏，区间较宽）")
    fig.suptitle(f"Fig39 B1 历史消费排序 vs B4-C 独立 T-Learner：客户名单差异与画像\n"
                 f"{base_note}；预测值为离线估计，不代表企业已实现收入", fontsize=11)
    save_fig(fig, "fig39_b1_vs_b4c_customer_profile")

    # Fig40: reach volume vs estimated revenue (P0 / B0 / B1 / P1)
    b1b0 = expl[(expl.strategy_a == "B1__q20") & (expl.strategy_b == "B0__q20")].iloc[0]
    b1p1 = expl[(expl.strategy_a == "B1__q20") & (expl.strategy_b == "P1")].iloc[0]
    pv = {s: float(res[s]) for s in ("v_dr_p0", "v_dr_p1")}
    b20 = b[b.budget_share == 0.2].set_index("strategy")
    vals = [pv["v_dr_p0"], float(b20.loc["B0__q20", "v_dr"]),
            float(b20.loc["B1__q20", "v_dr"]), pv["v_dr_p1"]]
    lo = [pv["v_dr_p0"], float(b20.loc["B0__q20", "ci_low_vs_p0"]) + pv["v_dr_p0"],
          float(b20.loc["B1__q20", "ci_low_vs_p0"]) + pv["v_dr_p0"],
          pv["v_dr_p0"] + float(res["p1_vs_p0_dr"]["ci_low"])]
    hi = [pv["v_dr_p0"], float(b20.loc["B0__q20", "ci_high_vs_p0"]) + pv["v_dr_p0"],
          float(b20.loc["B1__q20", "ci_high_vs_p0"]) + pv["v_dr_p0"],
          pv["v_dr_p0"] + float(res["p1_vs_p0_dr"]["ci_high"])]
    sends = [0, int(round(n_test * 0.2)), int(round(n_test * 0.2)), n_test]
    labels = ["P0\n不发送", "B0__q20\n随机触达", "B1__q20\n历史消费 Top20%", "P1\n全部男士邮件"]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1, 1.15]})
    axes[0].bar(range(4), sends, color=["#B0B0B0", COLORS[4], COLORS[0], COLORS[1]], width=0.65)
    for i, s in enumerate(sends):
        axes[0].text(i, s + 200, f"{s:,} 封\n({s/n_test:.0%})", ha="center", fontsize=9)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("发送邮件数（分母 12,800 人）")
    axes[0].set_ylim(0, n_test * 1.25)
    axes[0].set_title("A. 触达量：B1 相较 P1 减少 10,240 封（−80%）")
    axes[1].errorbar(range(4), vals, yerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)],
                     fmt="o", color=COLORS[0], ecolor=COLORS[3], elinewidth=1.8, capsize=5, ms=8)
    for i, v in enumerate(vals):
        axes[1].text(i, hi[i] + 0.045, f"${v:.4f}", ha="center", fontsize=9)
    axes[1].axhline(pv["v_dr_p0"], color="#B0B0B0", ls="--", lw=1, label="P0 基准")
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylabel("DR 人均收入（$，分母=全部 12,800 人）")
    axes[1].set_ylim(min(lo) - 0.15, max(hi) + 0.32)
    axes[1].set_title("B. 离线策略价值与 95% 区间（P0 为基准）")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Fig40 触达量与预计收入：随机触达、历史消费 Top20% 与全量发送\n"
                 f"{base_note}；B1−B0 = ${b1b0['diff_dr']:.4f}$（Holm p=0.0447，事后探索），"
                 f"B1−P1 = ${b1p1['diff_dr']:.4f}$（CI [${b1p1['ci_low']:.4f}$, ${b1p1['ci_high']:.4f}]$，未证非劣）",
                 fontsize=10.5)
    save_fig(fig, "fig40_reach_vs_revenue")
    print("Phase 6.1 figures Fig39-Fig40 saved (PNG 180dpi + SVG).", flush=True)
    print("Phase 6 figures Fig33-Fig38 saved (PNG 180dpi + SVG).", flush=True)


if __name__ == "__main__":
    main()
