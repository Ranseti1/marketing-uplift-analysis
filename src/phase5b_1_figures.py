"""Phase 5B.1 figures Fig30-Fig32 (PNG 180dpi + SVG), dev-only results."""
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
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def save_fig(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ASSETS / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    before = pd.read_csv(REPORTS / "phase5b_before_stability_fix" / "phase5b_stability_summary.csv").set_index("model_name")
    after = pd.read_csv(REPORTS / "phase5b_1_stability_summary.csv").set_index("model_name")
    disagree = pd.read_csv(REPORTS / "phase5b_1_policy_disagreement.csv")
    sim = pd.read_csv(REPORTS / "phase5b_1_policy_similarity.csv", index_col=0)

    # Fig30: stability before/after full-pipeline repair
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6))
    names = list(after.index)
    y = np.arange(len(names))
    axes[0].barh(y - 0.18, before.loc[names, "tau_pearson_mean"], 0.36,
                 label="修正前（复用 5A 第一阶段 OOF）", color=COLORS[3])
    axes[0].barh(y + 0.18, after.loc[names, "tau_pearson_mean"], 0.36,
                 label="修正后（每 seed 完整重训）", color=COLORS[0])
    axes[0].set_yticks(y); axes[0].set_yticklabels(names, fontsize=8)
    axes[0].set_xlabel("跨种子 τ Pearson 相关系数均值")
    axes[0].set_title("Fig30 跨种子稳定性修正前后：τ 排序相关")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].barh(y - 0.18, before.loc[names, "top20_jaccard_mean"], 0.36,
                 label="修正前 Top20% Jaccard", color=COLORS[3])
    axes[1].barh(y + 0.18, after.loc[names, "top20_jaccard_mean"], 0.36,
                 label="修正后 Top20% Jaccard", color=COLORS[2])
    axes[1].set_yticks(y); axes[1].set_yticklabels(names, fontsize=8)
    axes[1].set_xlabel("Top20% 客群重合度均值")
    axes[1].set_title("Top20% Jaccard 与 DR P6 跨种子 SD（修正后标注）")
    for i, n in enumerate(names):
        axes[1].text(1.02, i, f"SD ${after.loc[n, 'v_dr_p6_sd']:.4f}", va="center", fontsize=7.5)
    axes[1].set_xlim(0, 1.28)
    axes[1].legend(fontsize=8, loc="lower right")
    save_fig(fig, "fig30_stability_before_after")

    # Fig31: decisions changed vs P1 and relevant purchase events
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    focus = ["P3", "M4-P_A_spend:P5", "M5_HGB_spend:P5", "M6-L_A_spend:P5",
             "M6-T_HGB_spend:P5", "M7-A_TwoPart:P5", "M7-B_TwoPart:P5", "M7-C_TwoPart:P5"]
    d = disagree[disagree.label.isin(focus)].set_index("label").loc[focus].reset_index()
    short = [s.replace("_spend", "").replace("_TwoPart", "") for s in d.label]
    y = np.arange(len(d))
    axes[0].barh(y, d.n_changed, color=COLORS[0])
    axes[0].set_yticks(y); axes[0].set_yticklabels(short, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("相对 P1 改变营销决策的客户数")
    axes[0].set_title("Fig31 个性化策略实际改变多少人？（开发集 n=51,200）")
    for i, r in enumerate(d.itertuples()):
        axes[0].text(r.n_changed + 180, i,
                     f"{r.n_changed:,} ({r.share_changed * 100:.2f}%)", va="center", fontsize=8)
    axes[0].set_xlim(0, d.n_changed.max() * 1.32)
    axes[1].barh(y, d.p1_actual_purchases_changed, 0.36, label="P1 侧（实际收到男士邮件）", color=COLORS[1])
    axes[1].barh(y + 0.18, d.candidate_actual_purchases_changed, 0.36,
                 label="候选策略侧（实际收到推荐动作）", color=COLORS[2])
    axes[1].set_yticks(y + 0.09); axes[1].set_yticklabels(short, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("改变决策客户中的实际购买事件数")
    axes[1].set_title("可比较的实际购买事件（信息量诊断）")
    for i, r in enumerate(d.itertuples()):
        axes[1].text(r.p1_actual_purchases_changed + 0.8, i - 0.08,
                     f"{r.p1_actual_purchases_changed}+{r.candidate_actual_purchases_changed}",
                     va="center", fontsize=8)
    axes[1].legend(fontsize=8, loc="lower right")
    save_fig(fig, "fig31_decision_changes_and_purchase_events")

    # Fig32: action agreement heatmap
    labels = [s.replace("_spend", "").replace("_TwoPart", "")
              for s in sim.index]
    fig, ax = plt.subplots(figsize=(13.5, 12))
    sns.heatmap(sim.to_numpy(dtype=float), ax=ax, cmap="YlGnBu", vmin=0, vmax=1,
                square=True, cbar_kws={"label": "推荐动作一致率"},
                xticklabels=labels, yticklabels=labels)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=6.5)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=6.5)
    ax.set_title("Fig32 策略动作一致率矩阵（28 行评估策略 → 15 种唯一动作向量）")
    save_fig(fig, "fig32_policy_action_agreement_heatmap")
    print("Generated Fig30–Fig32 (PNG 180dpi + SVG)")


if __name__ == "__main__":
    main()
