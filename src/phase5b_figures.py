"""Phase 5B figures Fig24-Fig29 (PNG 180dpi + SVG), dev-set OOF only."""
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


def save_fig(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ASSETS / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    m1 = pd.read_csv(REPORTS / "phase5a_1_m1_baseline_metrics.csv")
    m1 = m1[m1.fold_id == -1].set_index("target")
    fact = pd.read_csv(REPORTS / "phase5b_model_metrics.csv")
    uplift = pd.read_csv(REPORTS / "phase5b_uplift_metrics.csv")
    curves = pd.read_csv(REPORTS / "phase5b_uplift_curves.csv")
    policies = pd.read_csv(REPORTS / "phase5b_policy_values.csv")
    grid = pd.read_csv(REPORTS / "phase5b_1_tuning_grid.csv")
    audit = pd.read_csv(REPORTS / "phase5a_1_feature_audit.csv")
    signal = pd.read_csv(REPORTS / "phase5b_1_treatment_signal.csv")
    stab = pd.read_csv(REPORTS / "phase5b_stability_summary.csv")

    # Fig24: factual prediction improvement vs M-1 arm-mean benchmark
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, target, metric in zip(axes, ["visit", "conversion", "spend"],
                                  ["log_loss", "log_loss", "rmse"]):
        g = fact[fact.target == target].sort_values(metric)
        base = float(m1.loc[target, metric])
        imp = (base - g[metric].to_numpy()) / base * 100
        y = np.arange(len(g))
        ax.barh(y, imp, color=COLORS[0] if imp.mean() > 0 else COLORS[3])
        ax.axvline(0, color="k", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([n.replace("_spend", "").replace("_TwoPart", "") for n in g.model_name], fontsize=8)
        ax.set_xlabel(f"相对 M-1 基准的 {metric} 改善 (%)")
        ax.set_title(f"Fig24 {target}：事实预测相对 M-1\nM-1 = {base:.5f}")
        for i, v in enumerate(imp):
            ax.text(v + (0.05 if v >= 0 else -0.05), i, f"{v:+.2f}%", va="center",
                    ha="left" if v >= 0 else "right", fontsize=8)
        pad = max(abs(imp.min()), abs(imp.max())) * 0.25 + 0.3
        ax.set_xlim(min(imp.min() - pad, -pad), max(imp.max() + pad, pad))
    save_fig(fig, "fig24_factual_vs_m1_benchmark")

    # Fig25: tuning grid / boundary hits & feature audit
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    g4 = grid[grid.model_name == "M4_RidgeInteract_A_spend"]
    for k, sub in g4.groupby("fold_id"):
        s = sub.sort_values("param_value")
        axes[0].plot(s.param_value, s.inner_cv_score, "o-", ms=3, alpha=0.55,
                     color=COLORS[k], label=f"Fold {k}")
    best_a = pd.read_csv(REPORTS / "phase5a_selected_parameters.csv")
    sel = best_a[(best_a.model_name == "M4_RidgeInteract_A_spend")].param_value
    axes[0].axvspan(sel.min(), sel.max(), color="gray", alpha=0.15, label="五折选中范围")
    axes[0].set_xscale("log")
    axes[0].set_title("Fig25 扩展 Ridge alpha 网格内层 CV MSE\n严格嵌套预处理 / 5A.1 修正")
    axes[0].set_xlabel("alpha（对数轴）"); axes[0].set_ylabel("内层 3 折平均 MSE")
    axes[0].legend(fontsize=8, ncol=2)
    g_m4p = grid[grid.model_name == "M4-P_A_spend"]
    if len(g_m4p):
        best_combo = g_m4p.loc[g_m4p.inner_cv_mse.idxmin()]
        axes[1].scatter(g_m4p.alpha_int, g_m4p.inner_cv_mse, s=14, alpha=0.35, color=COLORS[1],
                        label="M4-P 候选 (alpha_base=10000)")
        axes[1].scatter([best_combo.alpha_int], [best_combo.inner_cv_mse], s=70, color=COLORS[3],
                        marker="*", label="内层 CV 最优")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("交互项惩罚 alpha_int（对数轴）"); axes[1].set_ylabel("内层 3 折平均 MSE")
        axes[1].set_title("M4-P 部分正则化：交互项惩罚强度\n截距与营销主效应不惩罚")
        axes[1].legend(fontsize=8)
    save_fig(fig, "fig25_alpha_grid_and_partial_ridge")

    # Fig26: Uplift & Qini curves (spend, Mens-No E-Mail)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    show = ["M4-P_A_spend", "M5_HGB_spend", "M6-L_A_spend", "M6-T_HGB_spend",
            "M7-A_TwoPart", "M7-B_TwoPart", "M7-C_TwoPart"]
    sub = curves[(curves.target == "spend") & (curves.comparison == "Mens-No E-Mail")
                 & (curves.model_name.isin(show))]
    for i, name in enumerate(show):
        s = sub[sub.model_name == name]
        if len(s):
            axes[0].plot(s.fraction * 100, s.uplift, color=COLORS[i % len(COLORS)], lw=1.6, label=name)
            axes[1].plot(s.fraction * 100, s.qini, color=COLORS[i % len(COLORS)], lw=1.6, label=name)
    for ax in axes:
        ax.axhline(0, color="k", ls="--", lw=1.2, label="随机基准 (=0)")
        ax.set_xlabel("按预测增量降序选取的客户比例 (%)")
        ax.legend(fontsize=7.5, ncol=2)
    axes[0].set_title("Fig26 Uplift 曲线（Spend / Mens−Control / 二元子样本）")
    axes[0].set_ylabel("累计增量（美元）")
    axes[1].set_title("Qini 曲线（扣除全局 ATE×k；AUUC=均值/N）")
    axes[1].set_ylabel("Qini（美元）")
    save_fig(fig, "fig26_uplift_and_qini_curves")

    # Fig27: AUUC & Top20/Top50 actual uplift
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    s = uplift[(uplift.target == "spend") & (uplift.comparison == "Mens-No E-Mail")].copy()
    s["short"] = s.model_name.str.replace("_spend", "").str.replace("_TwoPart", "")
    order = s.sort_values("auuc")
    axes[0].barh(order.short, order.auuc, color=[COLORS[0] if v >= 0 else COLORS[3] for v in order.auuc])
    axes[0].axvline(0, color="k", lw=1)
    axes[0].set_title("Fig27 Spend AUUC（Mens−Control；随机基准=0）")
    axes[0].set_xlabel("AUUC（美元/人；正值表示排序优于随机）")
    for i, v in enumerate(order.auuc):
        axes[0].text(v + (0.002 if v >= 0 else -0.002), i, f"{v:+.4f}", va="center",
                     ha="left" if v >= 0 else "right", fontsize=8)
    ate = float(s.ate.iloc[0])
    x = np.arange(len(order))
    w = 0.36
    axes[1].bar(x - w / 2, order.top20_actual_uplift, w, label="Top20% 实际增量", color=COLORS[1])
    axes[1].bar(x + w / 2, order.top50_actual_uplift, w, label="Top50% 实际增量", color=COLORS[2])
    axes[1].axhline(ate, color="k", ls="--", lw=1.2, label=f"全局 ATE=${ate:.3f}")
    axes[1].set_xticks(x); axes[1].set_xticklabels(order.short, rotation=35, ha="right", fontsize=8)
    axes[1].set_ylabel("实际 Mens−Control RPU 增量（美元）")
    axes[1].set_title("Top20% / Top50% 实际增量（二元子样本）")
    axes[1].legend(fontsize=8)
    save_fig(fig, "fig27_auuc_and_topk_uplift")

    # Fig28: policy values DR/IPW + CI vs P1
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    base = policies[policies.strategy.isin(["P0", "P1", "P2", "P3"])].copy()
    base["label"] = base.strategy + " (固定)"
    dyn = policies[policies.strategy.isin(["P5", "P6"])].copy()
    dyn["label"] = dyn.model_name.str.replace("_spend", "").str.replace("_TwoPart", "") + "-" + dyn.strategy
    allp = pd.concat([base, dyn], ignore_index=True).reset_index(drop=True)
    y = np.arange(len(allp))
    axes[0].barh(y - 0.18, allp.v_ipw, 0.36, label="IPW", color=COLORS[0])
    axes[0].barh(y + 0.18, allp.v_dr, 0.36, label="DR（统一评价模型）", color=COLORS[1])
    axes[0].set_yticks(y); axes[0].set_yticklabels(allp.label, fontsize=7.5)
    axes[0].set_xlabel("策略预期人均收入（美元）")
    axes[0].set_title("Fig28 多处理策略价值（开发集 OOF 诊断）")
    axes[0].legend(fontsize=8)
    excess = allp.excess_vs_p1_dr.to_numpy()
    lo = allp.ci_low_vs_p1.to_numpy()
    hi = allp.ci_high_vs_p1.to_numpy()
    axes[1].errorbar(excess, y, xerr=[excess - lo, hi - excess], fmt="o", color=COLORS[3], capsize=3)
    axes[1].axvline(0, color="k", ls="--", lw=1.2)
    axes[1].set_yticks(y); axes[1].set_yticklabels(allp.label, fontsize=7.5)
    axes[1].set_xlabel("相对 P1（全部发送男士邮件）的 DR 额外收入及 95% CI")
    axes[1].set_title("个性化是否超过统一男士邮件强基准？")
    save_fig(fig, "fig28_policy_values_and_vs_p1")

    # Fig29: 3-seed stability
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    s = stab.sort_values("tau_pearson_mean")
    y = np.arange(len(s))
    axes[0].barh(y - 0.18, s.tau_pearson_mean, 0.36, label="τ 排序相关（均值）", color=COLORS[0])
    axes[0].barh(y + 0.18, s.top20_jaccard_mean, 0.36, label="Top20% 重合度", color=COLORS[2])
    axes[0].axvline(0, color="k", lw=1)
    axes[0].set_yticks(y); axes[0].set_yticklabels(s.model_name, fontsize=8)
    axes[0].set_xlim(-0.15, 1.05)
    axes[0].set_title("Fig29 三组种子重复五折：增量排序稳定性")
    axes[0].legend(fontsize=8)
    axes[1].errorbar(s.v_dr_p6_mean, y, xerr=s.v_dr_p6_sd, fmt="o", color=COLORS[1], capsize=3)
    axes[1].set_yticks(y); axes[1].set_yticklabels(s.model_name, fontsize=8)
    axes[1].set_xlabel("P6 动作 DR 策略价值（均值 ± 种子间 SD）")
    axes[1].set_title("策略价值跨种子波动（统一评价模型）")
    save_fig(fig, "fig29_three_seed_stability")
    print("Generated Fig24–Fig29 (PNG 180dpi + SVG)")


if __name__ == "__main__":
    main()
