"""Generate the budget-scenario figure for the decision report (P9).

Data source: reports/phase6_budget_strategies.csv (frozen holdout budget scenarios)
and reports/final_metrics_registry.csv (MG001-MG005 marginal returns per send).
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from portfolio_definitions import COLORS
from report_fonts import resolve_cjk_fonts

ROOT = Path(__file__).resolve().parents[1]
REG = pd.read_csv(ROOT / "reports" / "final_metrics_registry.csv").set_index("metric_id")
BUD = pd.read_csv(ROOT / "reports" / "phase6_budget_strategies.csv")
OUT = ROOT / "assets" / "portfolio" / "fig04_budget_scenarios.png"

reg, _ = resolve_cjk_fonts()
matplotlib.rcParams["font.sans-serif"] = [reg.stem, "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

b1 = BUD[BUD.strategy.str.startswith("B1__")].sort_values("budget_share")
b3 = BUD[BUD.strategy.str.startswith("B3__")].sort_values("budget_share")
b4c = BUD[BUD.strategy.str.startswith("B4-C__")].sort_values("budget_share")
shares = [f"{int(s * 100)}%" for s in b1.budget_share]
x = np.arange(len(shares))
w = 0.24

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.9), dpi=180)
fig.patch.set_facecolor("white")

# Panel A: B1 vs B0 by budget tier, with 95% CI error bars
for series, offset, color, label in [
    (b1, -w, COLORS["NAVY"], "历史消费金额排序"),
    (b3, 0, COLORS["MIDBLUE"], "营销后购买概率排序"),
    (b4c, w, COLORS["ORANGE"], "分臂线性增量模型"),
]:
    est = series.uplift_vs_b0_dr.to_numpy()
    lo = series.ci_low_vs_b0.to_numpy()
    hi = series.ci_high_vs_b0.to_numpy()
    err = np.vstack([est - lo, hi - est])
    ax1.bar(x + offset, est, w, color=color, label=label, edgecolor="white", linewidth=0.6)
    ax1.errorbar(x + offset, est, yerr=err, fmt="none", ecolor=COLORS["DARK"],
                 elinewidth=0.9, capsize=2.5, alpha=0.8)
ax1.axhline(0, color=COLORS["GRAY"], linewidth=0.9)
ax1.set_xticks(x)
ax1.set_xticklabels(shares)
ax1.set_xlabel("触达预算占总候选客户比例")
ax1.set_ylabel("相对同预算随机触达人均收入差（美元/人）")
ax1.set_title("A · 不同预算档位的策略表现（探索性比较）", fontsize=11, fontweight="bold", color=COLORS["NAVY"])
ax1.legend(fontsize=8, frameon=False, loc="upper left")
ax1.grid(axis="y", color="#E6ECF2", linewidth=0.7)
ax1.set_axisbelow(True)

# Panel B: marginal revenue per additional send
mg_ids = ["MG001", "MG002", "MG003", "MG004", "MG005"]
mg_labels = ["0→10%", "10→20%", "20→30%", "30→50%", "50→100%"]
mg_vals = [float(REG.loc[mid, "value"]) for mid in mg_ids]
mg_lo = [float(REG.loc[mid, "ci_low"]) for mid in mg_ids]
mg_hi = [float(REG.loc[mid, "ci_high"]) for mid in mg_ids]
mg_x = np.arange(len(mg_ids))
mg_err = np.vstack([np.array(mg_vals) - np.array(mg_lo), np.array(mg_hi) - np.array(mg_vals)])
cols = [COLORS["TEAL"] if val >= 0 else COLORS["ORANGE"] for val in mg_vals]
ax2.bar(mg_x, mg_vals, 0.56, color=cols, edgecolor="white", linewidth=0.6)
ax2.errorbar(mg_x, mg_vals, yerr=mg_err, fmt="o", color=COLORS["DARK"],
             markersize=3.5, elinewidth=0.9, capsize=2.5, alpha=0.85)
ax2.axhline(0, color=COLORS["GRAY"], linewidth=0.9)
for i, val in enumerate(mg_vals):
    ax2.text(i, val + (0.32 if val >= 0 else -0.55), f"{val:+.2f}",
             ha="center", fontsize=8, color=COLORS["DARK"])
ax2.set_xticks(mg_x)
ax2.set_xticklabels(mg_labels, fontsize=8.5)
ax2.set_xlabel("预算扩档区间（历史消费排序）")
ax2.set_ylabel("每新增一封邮件的边际收入差点（美元/封）")
ax2.set_title("B · 边际收益随预算扩张递减", fontsize=11, fontweight="bold", color=COLORS["NAVY"])
ax2.grid(axis="y", color="#E6ECF2", linewidth=0.7)
ax2.set_axisbelow(True)

fig.tight_layout(pad=1.2)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("wrote", OUT)
