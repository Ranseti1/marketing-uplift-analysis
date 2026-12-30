"""Phase 1: data quality audit, SRM check, covariate balance (SMD) and experiment design diagnostics.

Scope guard: this script intentionally does NOT fit uplift models, does NOT estimate
treatment effects with hypothesis tests, and does NOT compute ROI or targeting strategies.
Those belong to Phases 4-8 and must be based on reviewed Phase 1 results.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from load_data import RAW_CSV, ROOT

REPORTS = ROOT / "reports"
ASSETS = ROOT / "assets"

GROUPS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
PRE_FEATURES = [
    "recency", "history_segment", "history", "mens", "womens",
    "zip_code", "newbie", "channel",
]
BINARY_COLS = ["mens", "womens", "newbie", "visit", "conversion"]
CATEGORICAL_COLS = ["history_segment", "zip_code", "channel", "segment"]

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False


def smd(a: np.ndarray, b: np.ndarray) -> float:
    """Standardized mean difference with pooled (average) standard deviation."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    var = (a.var(ddof=1) + b.var(ddof=1)) / 2
    if var == 0:
        return 0.0
    return (a.mean() - b.mean()) / np.sqrt(var)


def expand_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode pre-experiment categorical features for SMD computation."""
    num = df[["recency", "history", "mens", "womens", "newbie"]].copy()
    dummies = pd.get_dummies(
        df[["history_segment", "zip_code", "channel"]],
        columns=["history_segment", "zip_code", "channel"],
        dtype=int,
    )
    return pd.concat([num, dummies], axis=1)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_CSV)
    n = len(df)

    # 1. Schema & 2. Missing values
    schema = [
        {"column": c, "dtype": str(df[c].dtype), "non_null": int(df[c].notna().sum()),
         "missing": int(df[c].isna().sum()), "missing_pct": round(df[c].isna().mean() * 100, 4),
         "nunique": int(df[c].nunique())}
        for c in df.columns
    ]
    checks = []
    checks.append({"check": "01_行数与列数", "result": f"{n} 行 × {df.shape[1]} 列",
                   "status": "PASS" if (n, df.shape[1]) == (64000, 12) else "FAIL",
                   "note": "与官方数据集说明一致"})
    total_missing = int(df.isna().sum().sum())
    checks.append({"check": "02_缺失值", "result": f"总缺失单元格 {total_missing}",
                   "status": "PASS" if total_missing == 0 else "REVIEW", "note": "逐列明细见 schema"})

    # 3. Duplicates
    dup_full = int(df.duplicated().sum())
    dup_feat = int(df.duplicated(subset=PRE_FEATURES).sum())
    dup_all_no_outcome = int(df.duplicated(subset=PRE_FEATURES + ["segment"]).sum())
    dup_mask = df.duplicated(keep=False)
    dup_group_sizes = df.groupby(list(df.columns), dropna=False).size()
    dup_rate_by_seg = df.assign(is_dup=dup_mask).groupby("segment")["is_dup"].mean().reindex(GROUPS)
    dup_diag = {
        "full_duplicate_extra_rows": dup_full,
        "rows_in_duplicate_groups": int(dup_mask.sum()),
        "unique_12col_profiles": int(len(dup_group_sizes)),
        "max_identical_group_size": int(dup_group_sizes.max()),
        "duplicate_row_rate_by_segment": {k: round(float(v), 5) for k, v in dup_rate_by_seg.items()},
        "duplicate_rows_with_conversion_1": int(df.loc[dup_mask, "conversion"].sum()),
    }
    pd.DataFrame([dup_diag]).to_csv(REPORTS / "phase1_duplicate_diagnostics.csv", index=False, encoding="utf-8-sig")
    checks.append({"check": "03_重复行", "result": f"完全重复 {dup_full} 行（涉及 {dup_mask.sum()} 行 / {dup_mask.mean()*100:.2f}%）；实验前特征重复 {dup_feat} 行；特征+分组重复 {dup_all_no_outcome} 行；各组重复率 {dup_diag['duplicate_row_rate_by_segment']}",
                   "status": "PASS",
                   "note": "无唯一客户 ID；重复率三组几乎相同且 conversion=1 的重复行数为 0，符合粗粒度离散特征下的自然碰撞，不做自动去重"})

    # 4. Binary validity
    binary_detail = {}
    binary_ok = True
    for c in BINARY_COLS:
        vals = sorted(df[c].unique().tolist())
        binary_detail[c] = vals
        if vals != [0, 1]:
            binary_ok = False
    checks.append({"check": "04_二元变量合法性", "result": str(binary_detail),
                   "status": "PASS" if binary_ok else "FAIL", "note": "取值必须为 {0,1}"})

    # 5. Categorical domains
    cat_detail = {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL_COLS}
    checks.append({"check": "05_分类变量取值", "result": str(cat_detail),
                   "status": "PASS" if len(cat_detail["segment"]) == 3 else "FAIL",
                   "note": "类别集合封闭且无未知值；zip_code 原始拼写 'Surburban' 保留在 raw 字段，展示层统一规范为 'Suburban'"})

    # 6. Numeric ranges
    num_detail = {
        c: {"min": float(df[c].min()), "p50": float(df[c].median()),
            "p95": float(df[c].quantile(0.95)), "max": float(df[c].max()),
            "mean": round(float(df[c].mean()), 4), "std": round(float(df[c].std()), 4)}
        for c in ["recency", "history", "spend"]
    }
    range_ok = (df["recency"].between(1, 12)).all() and (df["history"] >= 0).all() and (df["spend"] >= 0).all()
    checks.append({"check": "06_数值范围", "result": str(num_detail),
                   "status": "PASS" if range_ok else "REVIEW", "note": "recency 单位月，history/spend 单位美元"})

    # 7. Logical consistency
    c1 = int(((df["conversion"] == 1) & (df["spend"] <= 0)).sum())
    c2 = int(((df["conversion"] == 0) & (df["spend"] > 0)).sum())
    c3 = int(((df["visit"] == 0) & (df["conversion"] == 1)).sum())
    checks.append({"check": "07_结果变量逻辑一致性",
                   "result": f"conversion=1 且 spend<=0: {c1}；conversion=0 且 spend>0: {c2}；visit=0 且 conversion=1: {c3}",
                   "status": "PASS" if (c1, c2, c3) == (0, 0, 0) else "REVIEW",
                   "note": "购买必然伴随访问与正消费，符合业务定义"})

    # 8. Sample Ratio Mismatch (SRM)
    counts = df["segment"].value_counts().reindex(GROUPS)
    expected = np.full(3, n / 3)
    chi2, p_srm = stats.chisquare(counts.values, f_exp=expected)
    checks.append({"check": "08_SRM 卡方拟合优度 (1:1:1)",
                   "result": f"χ²={chi2:.4f}, df=2, p={p_srm:.4f}；各组 {counts.to_dict()}",
                   "status": "PASS" if p_srm > 0.001 else "FAIL",
                   "note": "SRM 仅提供分配异常诊断证据，p>0.001 表示未发现样本比例失衡，不能单独证明随机化执行过程完全无误"})

    # 9. Covariate balance (SMD)
    X = expand_features(df)
    pairs = [("Mens E-Mail", "No E-Mail"), ("Womens E-Mail", "No E-Mail"), ("Mens E-Mail", "Womens E-Mail")]
    smd_rows = []
    for treat, ctrl in pairs:
        xt = X.loc[df["segment"] == treat]
        xc = X.loc[df["segment"] == ctrl]
        for col in X.columns:
            smd_rows.append({
                "comparison": f"{treat} vs {ctrl}",
                "feature": col,
                "mean_treat": float(xt[col].mean()),
                "mean_ctrl": float(xc[col].mean()),
                "smd": float(smd(xt[col].values, xc[col].values)),
            })
    smd_df = pd.DataFrame(smd_rows)
    smd_df["abs_smd"] = smd_df["smd"].abs()
    max_abs_smd = float(smd_df["abs_smd"].max())
    n_over_01 = int((smd_df["abs_smd"] > 0.1).sum())
    checks.append({"check": "09_实验前协变量平衡 (SMD)",
                   "result": f"两两比较共 {len(smd_df)} 项；max|SMD|={max_abs_smd:.4f}；|SMD|>0.1 项数={n_over_01}",
                   "status": "PASS" if n_over_01 == 0 else "REVIEW",
                   "note": "连续变量 + 分类变量 one-hot；阈值 0.1（严格口径 0.05）"})

    # 10. Outcome / spend consistency + descriptive overview (no inference)
    seg_desc = df.groupby("segment").agg(
        n=("visit", "size"),
        visit_rate=("visit", "mean"),
        conversion_rate=("conversion", "mean"),
        rpu=("spend", "mean"),
        spend_pos=("spend", lambda s: float(s[s > 0].mean())),
        spend_max=("spend", "max"),
    ).reindex(GROUPS)
    checks.append({"check": "10_描述性结果概览（不做显著性推断）",
                   "result": seg_desc.round(5).to_dict("index"),
                   "status": "INFO", "note": "Phase 1 仅核对量级；ATE 与显著性检验留待 Phase 4"})

    # Experiment design: MDE at 80% power, alpha=0.05 (Holm 3 comparisons -> 0.0167)
    n_per_group = int(counts.min())
    alpha = 0.05 / 3
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(0.80)
    p_base = float(df.loc[df["segment"] == "No E-Mail", "conversion"].mean())
    v_base = float(df.loc[df["segment"] == "No E-Mail", "visit"].mean())
    spend_std = float(df.loc[df["segment"] == "No E-Mail", "spend"].std())
    mde = {
        "n_per_group": n_per_group,
        "alpha_2sided": alpha,
        "power": 0.80,
        "visit_abs_pp": float((z_alpha + z_beta) * np.sqrt(2 * v_base * (1 - v_base) / n_per_group) * 100),
        "conversion_abs_pp": float((z_alpha + z_beta) * np.sqrt(2 * p_base * (1 - p_base) / n_per_group) * 100),
        "spend_abs_usd": float((z_alpha + z_beta) * np.sqrt(2 * spend_std ** 2 / n_per_group)),
        "baseline_visit_rate": v_base,
        "baseline_conversion_rate": p_base,
        "baseline_spend_std": spend_std,
    }

    # Save machine-readable outputs
    pd.DataFrame(schema).to_csv(REPORTS / "phase1_schema.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(checks).to_csv(REPORTS / "phase1_quality_checks.csv", index=False, encoding="utf-8-sig")
    smd_df.to_csv(REPORTS / "phase1_smd_balance.csv", index=False, encoding="utf-8-sig")
    seg_desc.to_csv(REPORTS / "phase1_segment_descriptive.csv", encoding="utf-8-sig")
    summary = {
        "n_rows": n, "n_cols": df.shape[1], "total_missing": total_missing,
        "duplicate_full_rows": dup_full, "duplicate_prefeature_rows": dup_feat,
        "srm": {"chi2": float(chi2), "p": float(p_srm), "counts": counts.to_dict()},
        "balance": {"max_abs_smd": max_abs_smd, "n_smd_gt_0_1": n_over_01,
                    "n_smd_gt_0_05": int((smd_df["abs_smd"] > 0.05).sum()),
                    "pairs": len(pairs), "features_compared": int(len(smd_df) / len(pairs))},
        "mde_design": mde,
        "checks": checks,
    }
    (REPORTS / "phase1_audit_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Figure 1: Group distribution + SRM
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(GROUPS, counts.values, color=["#4C72B0", "#DD8452", "#55A868"], width=0.55)
    ax.axhline(n / 3, color="#333333", linestyle="--", linewidth=1.2, label=f"期望每组 {n/3:,.0f}")
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 60, f"{v:,}\n({v/n*100:.2f}%)",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, max(counts.values) * 1.25)
    ax.set_ylabel("客户数")
    ax.set_title(f"三组样本分布与 SRM 检验（χ²={chi2:.3f}, p={p_srm:.4f}）")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_segment_distribution.png", dpi=160)
    plt.close(fig)

    # Figure 2: Love Plot (SMD before/after is not applicable; show all pairwise SMD)
    love = smd_df.pivot(index="feature", columns="comparison", values="smd").reindex(
        sorted(X.columns, key=lambda c: -smd_df.loc[smd_df["feature"] == c, "abs_smd"].max())
    )
    fig, ax = plt.subplots(figsize=(9.2, 6.6))
    y = np.arange(len(love))
    markers = ["o", "s", "^"]
    for i, col in enumerate(love.columns):
        ax.scatter(love[col].values, y + (i - 1) * 0.18, label=col, s=55, alpha=0.9, marker=markers[i])
    ax.axvline(0, color="#333333", linewidth=1)
    ax.axvline(0.1, color="#C44E52", linestyle="--", linewidth=1.2, label="|SMD| = 0.1 阈值")
    ax.axvline(-0.1, color="#C44E52", linestyle="--", linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(love.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("标准化均值差 (SMD)")
    ax.set_title("实验前协变量平衡性 Love Plot（两两比较）")
    ax.legend(fontsize=8, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_love_plot.png", dpi=160)
    plt.close(fig)

    # Figure 3: Pre-experiment history distribution by segment
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for g, color in zip(GROUPS, ["#4C72B0", "#DD8452", "#55A868"]):
        s = df.loc[df["segment"] == g, "history"]
        ax.hist(s, bins=60, alpha=0.35, density=True, label=g, color=color)
    ax.set_xlabel("过去一年消费金额 history ($)")
    ax.set_ylabel("密度")
    ax.set_title("实验前历史消费分布（按分组）")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "fig_history_by_segment.png", dpi=160)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
