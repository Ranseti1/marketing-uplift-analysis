"""Phase 8A: six portfolio-grade figures from frozen Phase 1–7.1 results.

Visual identity: deep blue #17365D, blue #3976B8, teal #16857A,
orange #D97735, gray #738091, white/light-gray background.
No new analysis; all numbers read from frozen result files.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
REP = ROOT / "reports"
OUT = ROOT / "assets" / "portfolio"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["text.parse_math"] = False  # '$' is currency, never TeX math mode
plt.rcParams["axes.edgecolor"] = "#CBD3DD"
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["grid.color"] = "#E6EAF0"

from portfolio_definitions import (COLORS, FOOT, STRATEGIES, label, vs_b0_rows)

NAVY = COLORS["NAVY"]
BLUE = COLORS["BLUE"]
TEAL = COLORS["TEAL"]
ORANGE = COLORS["ORANGE"]
GRAY = COLORS["GRAY"]
LIGHT = COLORS["LIGHT"]
MIDBLUE = COLORS["MIDBLUE"]
DARK = COLORS["DARK"]


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def style_ax(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=DARK, labelsize=10)


# ---------------------------------------------------------------- Fig01
def fig01():
    fig, ax = plt.subplots(figsize=(12.2, 6.6))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    ax.text(0.35, 6.22, "研究路线：从随机实验到预算决策", fontsize=18, fontweight="bold", color=NAVY)
    ax.text(0.35, 5.86, "全量 64,000 条（Phase 1–3） → 开发集 51,200 条（Phase 4–5） → 保留测试集 12,800 条（Phase 6）",
            fontsize=10.2, color=GRAY)

    # Top scope band
    band = FancyBboxPatch((0.35, 5.10), 11.5, 0.52, boxstyle="round,pad=0.02,rounding_size=0.08",
                          facecolor=LIGHT, edgecolor="#D8E1EC")
    ax.add_patch(band)
    ax.text(0.60, 5.36, "数据分工", fontsize=10.5, fontweight="bold", color=NAVY, va="center")
    ax.text(1.85, 5.36, "Phase 1–3 全量：审计 / EDA / ATE", fontsize=9.8, color=DARK, va="center")
    ax.text(5.60, 5.36, "Phase 4–5 开发集：异质性 / 建模", fontsize=9.8, color=BLUE, va="center")
    ax.text(9.10, 5.36, "Phase 6 保留样本：冻结策略评价", fontsize=9.8, color=ORANGE, va="center")

    steps = [
        ("64,000 名客户", "三组随机分配：不发送 / 男士商品邮件 / 女士商品邮件\nSRM χ²=0.203, p=0.904", NAVY),
        ("平均营销效果", "男士商品邮件 +$0.770/人；女士商品邮件 +$0.424/人\nPhase 3 全量随机实验 Holm 显著", TEAL),
        ("客户异质性", "历史商品偏好匹配：访问 DID +5.93pp\n收入端证据有限（开发集探索）", BLUE),
        ("个性化增量建模", "8 个收入模型 + S/T-Learner / Two-Part\n五折 OOF + 嵌套 CV（仅开发集）", BLUE),
        ("保留样本策略验证", "12,800 人 / 115 次购买；Phase 6 前封存\nDR / IPW / Bootstrap / Holm", NAVY),
        ("预算与贡献利润决策", "20% 预算：历史消费金额排序相对随机 +$0.403/人\n成本与利润为假设情景", ORANGE),
    ]
    y0 = 4.55
    dy = 0.72
    for i, (title, desc, col) in enumerate(steps):
        y = y0 - i * dy
        box = FancyBboxPatch((0.55, y - 0.55), 4.15, 0.60, boxstyle="round,pad=0.02,rounding_size=0.08",
                             facecolor="white", edgecolor=col, linewidth=1.6)
        ax.add_patch(box)
        ax.add_patch(FancyBboxPatch((0.55, y - 0.55), 0.10, 0.60,
                                    boxstyle="round,pad=0,rounding_size=0.02", facecolor=col, edgecolor="none"))
        ax.text(0.82, y - 0.25, title, fontsize=11.5, fontweight="bold", color=col, va="center")
        ax.text(5.05, y - 0.25, desc, fontsize=9.8, color=DARK, va="center")
        if i < len(steps) - 1:
            ax.annotate("", xy=(0.78, y - 0.68), xytext=(0.78, y - 0.57),
                        arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.2))

    # Scope tags on right
    ax.text(9.35, 4.30, "Phase 1–3 全量", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.text(9.35, 3.92, "64,000 人", fontsize=10.5, color=DARK)
    ax.text(9.35, 3.10, "Phase 4–5 开发集", fontsize=9.5, fontweight="bold", color=BLUE)
    ax.text(9.35, 2.72, "51,200 人 / 463 次购买", fontsize=10, color=DARK)
    ax.text(9.35, 1.90, "Phase 6 保留测试集", fontsize=9.5, fontweight="bold", color=ORANGE)
    ax.text(9.35, 1.52, "12,800 人 / 115 次购买", fontsize=10, color=DARK)
    ax.text(9.35, 0.70, "冻结纪律", fontsize=9.5, fontweight="bold", color=GRAY)
    ax.text(9.35, 0.32, "Phase 6 后不重训、不改名单", fontsize=9.5, color=DARK)

    ax.text(0.35, -0.08, FOOT, fontsize=8.5, color=GRAY)
    fig.savefig(OUT / "fig01_experiment_design.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig01_experiment_design.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved fig01_experiment_design")


# ---------------------------------------------------------------- Fig02
def fig02():
    ate = pd.read_csv(REP / "phase3_ate_results.csv")
    d = ate[(ate.metric == "RPU")].copy()
    labels = ["男士商品邮件 vs 不发送", "女士商品邮件 vs 不发送", "男士商品邮件 vs 女士商品邮件"]
    colors = [TEAL, BLUE, GRAY]
    fig, ax = plt.subplots(figsize=(10.6, 4.2))
    y = np.arange(len(d))[::-1]
    for i, (_, r) in enumerate(d.iterrows()):
        ax.plot([r.ci_low, r.ci_high], [y[i], y[i]], color=colors[i], lw=2.6, alpha=0.85)
        ax.scatter([r.ate], [y[i]], s=95, color=colors[i], edgecolor="white", linewidth=1.2, zorder=4)
        ax.text(r.ci_high + 0.03, y[i],
                f"+${r.ate:.3f}  [{r.ci_low:.3f}, {r.ci_high:.3f}]  Holm p={r.p_holm:.2g}",
                va="center", fontsize=9.5, color=DARK)
    ax.axvline(0, color=GRAY, lw=1.2, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlim(-0.08, 1.68)
    ax.set_xlabel("人均收入增量（美元/人，95% 置信区间）", fontsize=10.5, color=DARK)
    ax.set_title("邮件营销带来显著收入增量：男士商品邮件相对不发送 +$0.770/人",
                 fontsize=14, fontweight="bold", color=NAVY, pad=14, loc="left")
    style_ax(ax, "x")
    ax.text(0.0, 1.02, "Phase 3 全量随机实验（n=64,000）；Welch t 检验，9 项 Holm 校正",
            transform=ax.transAxes, fontsize=9, color=GRAY)
    fig.text(0.01, -0.02, FOOT, fontsize=8.5, color=GRAY)
    save(fig, "fig02_average_effect")


# ---------------------------------------------------------------- Fig03
def fig03():
    """Core chart: paired DR revenue difference vs B0 (NOT shifted absolute CIs)."""
    d = vs_b0_rows()
    order = [r.code for r in d.itertuples()]
    # B0 (zero reference) sits between B2 (0.166) and B4-C (-0.131)
    order.insert(order.index("B4-C"), "B0")
    by_code = {r.code: r for r in d.itertuples()}

    fig, ax = plt.subplots(figsize=(10.6, 6.9))
    y = np.arange(len(order))[::-1]
    for yi, code in zip(y, order):
        spec = STRATEGIES[code]
        c = spec["color"]
        if code == "B0":
            ax.scatter([0.0], [yi], s=95, marker="D", color=GRAY, edgecolor="white",
                       linewidth=1.2, zorder=4)
            ax.text(0.025, yi, "$0.000  参考基准（随机触达 20%）", va="center",
                    fontsize=10.2, fontweight="bold", color=GRAY)
            continue
        r = by_code[code]
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=c, lw=3.0, alpha=0.92)
        ax.scatter([r.diff_dr], [yi], s=135 if code == "B1" else 92,
                   color=c, edgecolor="white", linewidth=1.2, zorder=4)
        txt = f"+${r.diff_dr:.3f}  [{r.ci_low:+.3f}, {r.ci_high:+.3f}]" if r.diff_dr >= 0 else \
              f"−${abs(r.diff_dr):.3f}  [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
        if code == "B1":
            txt += "   Holm p=0.0447"
        ax.text(r.ci_high + 0.025, yi, txt, va="center", fontsize=9.8,
                fontweight="bold" if code == "B1" else "normal", color=DARK)

    ax.axvline(0, color=GRAY, lw=1.4, ls="--", zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([label(c) for c in order], fontsize=11.0)
    ax.set_xlim(-0.40, 1.34)
    ax.set_ylim(-0.70, len(order) - 0.30)
    ax.set_xlabel("相对同预算随机触达 B0 的预计人均收入差（美元/人，95% 配对 DR 置信区间）",
                  fontsize=11, color=DARK)
    ax.set_title("20% 预算下历史消费金额排序相对随机触达 +$0.403/人",
                 fontsize=15, fontweight="bold", color=NAVY, pad=34, loc="left")
    ax.text(0.0, 1.045,
            "固定发送 2,560 封；误差线为逐项配对 DR 95% 区间，Holm 校正用于六项次要比较；B4-C vs B1 负收益属另一组主比较",
            transform=ax.transAxes, fontsize=9.2, color=GRAY)
    style_ax(ax, "x")
    fig.text(0.01, -0.015,
             "来源：phase6_comparisons.csv（family=B_secondary_vs_B0）；保留样本 n=12,800，购买 115 次；区间较宽，收入等效/非劣未证",
             fontsize=8.6, color=GRAY)
    save(fig, "fig03_budget_comparison")


# ---------------------------------------------------------------- Fig04
def fig04():
    d = pd.read_csv(REP / "phase6_1_b4c_diagnostics.csv").set_index("customer_group")
    ov = pd.read_csv(REP / "phase6_policy_overlap.csv")
    inter = int(ov[(ov.strategy_a == "B1__q20") & (ov.strategy_b == "B4-C__q20")].intersection.iloc[0])
    only = 2560 - inter

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))
    fig.suptitle("两套策略各选 2,560 人，共同选中仅 62 人", fontsize=15, fontweight="bold", color=NAVY, x=0.02, ha="left")
    ax = axes[0, 0]
    groups = ["仅 B1 选中", "仅 B4-C 选中", "共同选中", "均未选中"]
    vals = [only, only, inter, int(d.loc["neither", "n"])]
    cols = [NAVY, BLUE, ORANGE, "#D8E0EA"]
    bars = ax.bar(groups, vals, color=cols, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 120, f"{v:,}", ha="center", fontsize=10, fontweight="bold", color=DARK)
    ax.set_ylabel("客户数（人）")
    ax.set_title("① 名单重合率仅 2.42%（62 / 2,560）", fontsize=11, fontweight="bold", color=NAVY, loc="left")
    ax.set_ylim(0, 9000)
    style_ax(ax, "y")

    # (b) historical spend
    ax = axes[0, 1]
    gnames = ["仅 B1 选中", "仅 B4-C 选中", "共同选中"]
    h = [d.loc["only_b1", "history_mean"], d.loc["only_b4c", "history_mean"], d.loc["both_selected", "history_mean"]]
    bars = ax.bar(gnames, h, color=[NAVY, BLUE, ORANGE], width=0.55)
    for b, v in zip(bars, h):
        ax.text(b.get_x() + b.get_width() / 2, v + 16, f"${v:.2f}", ha="center", fontsize=10, fontweight="bold", color=DARK)
    ax.set_ylabel("历史消费均值（美元/人）")
    ax.set_title("② 历史消费差异：$647.05 vs $86.21", fontsize=11, fontweight="bold", color=NAVY, loc="left")
    ax.set_ylim(0, 760)
    style_ax(ax, "y")

    # (c) recency
    ax = axes[1, 0]
    r = [d.loc["only_b1", "recency_mean"], d.loc["only_b4c", "recency_mean"], d.loc["both_selected", "recency_mean"]]
    bars = ax.bar(gnames, r, color=[NAVY, BLUE, ORANGE], width=0.55)
    for b, v in zip(bars, r):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.2f} 月", ha="center", fontsize=10, fontweight="bold", color=DARK)
    ax.set_ylabel("距最近购买时间均值（月）")
    ax.set_title("③ 购买间隔差异：4.33 月 vs 7.89 月", fontsize=11, fontweight="bold", color=NAVY, loc="left")
    ax.set_ylim(0, 11.5)
    style_ax(ax, "y")

    # (d) predicted uplift vs observed experimental spend diff
    ax = axes[1, 1]
    pred = [d.loc["only_b1", "b4c_uplift_score_mean"], d.loc["only_b4c", "b4c_uplift_score_mean"]]
    obs = [d.loc["only_b1", "arm1_minus_arm0_spend_diff"], d.loc["only_b4c", "arm1_minus_arm0_spend_diff"]]
    x = np.arange(2)
    w = 0.34
    ax.bar(x - w / 2, pred, w, color=BLUE, label="模型预测增量得分")
    ax.bar(x + w / 2, obs, w, color=TEAL, label="实验观察男士−不发送消费差")
    for i in range(2):
        ax.text(x[i] - w / 2, pred[i] + 0.06, f"{pred[i]:.3f}", ha="center", fontsize=9.5, color=DARK)
        ax.text(x[i] + w / 2, obs[i] + 0.06, f"{obs[i]:+.3f}", ha="center", fontsize=9.5, color=DARK)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["仅 B1 选中", "仅 B4-C 选中"])
    ax.set_ylabel("美元/人")
    ax.set_title("④ 预测增量与实验观察增量对照", fontsize=11, fontweight="bold", color=NAVY, loc="left")
    ax.legend(frameon=False, fontsize=8.8, loc="upper right")
    style_ax(ax, "y")

    fig.text(0.01, 0.005, "来源：phase6_1_b4c_diagnostics.csv、phase6_policy_overlap.csv；事后画像诊断，无法单独识别名单分歧的原因",
             fontsize=8.5, color=GRAY)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    save(fig, "fig04_customer_selection")


# ---------------------------------------------------------------- Fig05
def fig05():
    m = pd.read_csv(REP / "phase7_marginal_returns.csv")
    d = m[(np.isclose(m.g, 0.4)) & (np.isclose(m.c, 0.05))].sort_values("q_to").reset_index(drop=True)
    labels = ["0%→10%", "10%→20%", "20%→30%", "30%→50%", "50%→100%"]
    cols = [TEAL if lo > 0 else ORANGE for lo in d.ci_low_marginal_revenue]
    cols = [TEAL if v > 0 and lo > 0 else (BLUE if v > 0 else ORANGE)
            for v, lo in zip(d.marginal_revenue_per_send, d.ci_low_marginal_revenue)]

    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    x = np.arange(len(d))
    ax.axhline(0, color=GRAY, lw=1.2, ls="--")
    ax.errorbar(x, d.marginal_revenue_per_send,
                yerr=[d.marginal_revenue_per_send - d.ci_low_marginal_revenue,
                      d.ci_high_marginal_revenue - d.marginal_revenue_per_send],
                fmt="o", color=NAVY, ecolor=GRAY, elinewidth=2.0, capsize=5, markersize=8, zorder=3)
    for i, (_, r) in enumerate(d.iterrows()):
        ax.text(i, r.ci_high_marginal_revenue + 0.16, f"${r.marginal_revenue_per_send:+.2f}",
                ha="center", fontsize=10, fontweight="bold", color=DARK)
    for i in range(len(d) - 1):
        ax.plot([i, i + 1], [d.marginal_revenue_per_send.iloc[i], d.marginal_revenue_per_send.iloc[i + 1]],
                color="#CBD3DD", lw=1.2, ls=":", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylabel("相邻预算档位边际收入（美元/新增发送封）", fontsize=10.5)
    ax.set_ylim(-2.9, 5.6)
    ax.set_yticks([-2, -1, 0, 1, 2, 3, 4, 5])
    ax.set_yticklabels(["-2", "-1", "0", "1", "2", "3", "4", "5"])
    ax.set_title("沿冻结 B1 名单扩张：20% 后边际收益总体下降且不确定性较大",
                 fontsize=13.5, fontweight="bold", color=NAVY, pad=28, loc="left")
    ax.text(0, 1.04, "离散预算档位对照，非连续优化曲线；不宣称存在唯一最优预算（事后探索）",
            transform=ax.transAxes, fontsize=9.2, color=GRAY)
    style_ax(ax, "y")
    fig.text(0.01, -0.02, "来源：phase7_marginal_returns.csv；95% CI 显示，路径依赖冻结的 B1 历史消费排序名单",
             fontsize=8.5, color=GRAY)
    save(fig, "fig05_marginal_returns")


# ---------------------------------------------------------------- Fig06
def fig06():
    t20 = pd.read_csv(REP / "phase7_top20_vs_full.csv")
    t = t20[(np.isclose(t20.g, 0.4)) & (np.isclose(t20.c, 0.05))].iloc[0]
    s = pd.read_csv(REP / "phase7_profit_scenarios.csv")
    p1 = s[(s.scenario == "A_full_marketing") & (s.strategy == "P1") &
           np.isclose(s.g, 0.4) & np.isclose(s.c, 0.05)].iloc[0]
    b1 = s[(s.scenario == "B_budget") & (s.strategy == "B1__q20") &
           (s.baseline == "P0") & np.isclose(s.g, 0.4) & np.isclose(s.c, 0.05)].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.suptitle("发送量可减少 80%，贡献利润改善仍需进一步验证",
                 fontsize=15, fontweight="bold", color=NAVY, x=0.02, ha="left", y=0.98)

    # Left: structured comparison table
    ax = axes[0]
    ax.axis("off")
    rows = [
        ("发送量（封）", "12,800", "2,560", "−10,240（−80%）"),
        ("假设发送成本", "$640", "$128", "−$512"),
        ("预计人均收入", "$1.3184", "$1.3439", "+$0.0256"),
        ("预计增量贡献利润", "$1,772.66", "$2,415.54", "+$642.88"),
    ]
    col_x = [0.02, 0.34, 0.55, 0.76]
    ax.add_patch(mpatches.Rectangle((0.0, 0.85), 1.0, 0.15, facecolor=NAVY, edgecolor="none"))
    ax.text(0.02, 0.91, "指标", fontsize=10.5, fontweight="bold", color="white", va="center")
    ax.text(0.34, 0.91, "全量营销 P1", fontsize=10.5, fontweight="bold", color="white", ha="center", va="center")
    ax.text(0.55, 0.91, "历史消费排序 B1", fontsize=10.5, fontweight="bold", color="white", ha="center", va="center")
    ax.text(0.76, 0.91, "B1 − P1", fontsize=10.5, fontweight="bold", color="white", ha="center", va="center")
    for i, (k, v1, v2, dv) in enumerate(rows):
        y = 0.72 - i * 0.18
        if i % 2 == 0:
            ax.add_patch(mpatches.Rectangle((0.0, y - 0.08), 1.0, 0.17, facecolor=LIGHT, edgecolor="none"))
        ax.text(0.02, y, k, fontsize=10.2, color=DARK, va="center")
        ax.text(0.34, y, v1, fontsize=10.2, color=DARK, ha="center", va="center")
        ax.text(0.55, y, v2, fontsize=10.2, fontweight="bold", color=NAVY, ha="center", va="center")
        ax.text(0.76, y, dv, fontsize=10.2, color=TEAL if i < 2 else ORANGE, ha="center", va="center")
    ax.text(0.01, 0.03, "假设情景：商品毛利率 g=40%、单封边际成本 c=$0.05；非企业真实成本/利润",
            fontsize=8.8, color=GRAY)
    ax.set_title("① 方案对照（样本 12,800 人）", fontsize=11.5, fontweight="bold", color=NAVY, loc="left", pad=10)

    # Right: contribution profit difference uncertainty
    ax = axes[1]
    lo_a, hi_a = t["ci_low_profit_asymptotic"], t["ci_high_profit_asymptotic"]
    lo_b, hi_b = t["ci_low_profit_bootstrap"], t["ci_high_profit_bootstrap"]
    y = [1, 0]
    ax.axvline(0, color=GRAY, lw=1.2, ls="--")
    ax.hlines(y, [lo_a, lo_b], [hi_a, hi_b], color=[BLUE, TEAL], lw=3.0)
    ax.scatter([t["delta_profit"]] * 2, y, s=95, color=NAVY, edgecolor="white", linewidth=1.2, zorder=4)
    for yi, lo, hi in zip(y, [lo_a, lo_b], [hi_a, hi_b]):
        ax.text(hi + 0.012, yi, f"[{lo:+.3f}, {hi:+.3f}]", va="center", fontsize=9.3, color=DARK)
    ax.set_yticks(y)
    ax.set_yticklabels(["渐近 95% CI", "Bootstrap 95% CI"], fontsize=10.5)
    ax.set_xlim(-0.24, 0.56)
    ax.set_xlabel("B1 − P1 人均增量贡献利润差（美元/人）", fontsize=10)
    ax.set_title("② 贡献利润差 95% CI 均跨零", fontsize=11.5, fontweight="bold", color=NAVY, loc="left")
    ax.text(0.02, -0.28, f"点估计 +${t['delta_profit']:.4f}/人（样本 +${t['total_profit_change']:,.2f}）；尚未证明利润显著提升",
            transform=ax.transAxes, fontsize=9, color=ORANGE)
    style_ax(ax, "x")

    fig.text(0.01, 0.005, "来源：phase7_top20_vs_full.csv、phase7_profit_scenarios.csv；收入差渐近 CI [−$0.5505, +$0.6016]/人，未证收入非劣",
             fontsize=8.5, color=GRAY)
    fig.tight_layout(rect=[0, 0.03, 1, 0.92])
    save(fig, "fig06_profit_tradeoff")


if __name__ == "__main__":
    fig01()
    fig02()
    fig03()
    fig04()
    fig05()
    fig06()
