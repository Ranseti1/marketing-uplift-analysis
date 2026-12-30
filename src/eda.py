"""Phase 2: Exploratory Data Analysis (7 modules) + 6 figure groups (PNG & SVG).

Scope: descriptive only. No ATE hypothesis test, no HTE, no uplift model, no ROI.
CUPED diagnostics are computed on the locked dev set (80%) only; the test set is untouched.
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
from phase1_1_supplement import normalize_zip, product_preference

PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
ASSETS = ROOT / "assets"

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def load_analysis_frame() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV)
    df.insert(0, "row_id", np.arange(len(df)))
    df["zip_display"] = normalize_zip(df["zip_code"])
    df["product_preference"] = product_preference(df)
    df["recency_band"] = pd.cut(
        df["recency"], bins=[0, 3, 6, 9, 12],
        labels=["1-3月(近期)", "4-6月(中期)", "7-9月(较久)", "10-12月(长期)"],
    ).astype(str)
    df["history_band"] = df["history_segment"].str.extract(r"^\d+\)\s*(.+)$")[0]
    split = pd.read_csv(PROC / "split_indices.csv")
    return df.merge(split[["row_id", "split"]], on="row_id", how="left")


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    cum = np.concatenate([[0.0], np.cumsum(x)])
    cum = cum / cum[-1]
    lorenz_area = np.trapz(cum, np.linspace(0, 1, n + 1))
    return float(1 - 2 * lorenz_area)


def save_fig(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ASSETS / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def profile_table(df: pd.DataFrame, dim: str, order: list[str] | None = None) -> pd.DataFrame:
    g = df.groupby(dim).agg(
        n=("history", "size"),
        avg_history=("history", "mean"),
        median_history=("history", "median"),
        avg_recency=("recency", "mean"),
        median_recency=("recency", "median"),
        newbie_rate=("newbie", "mean"),
        multichannel_rate=("channel", lambda s: (s == "Multichannel").mean()),
        mens_only_rate=("product_preference", lambda s: (s == "Mens Only").mean()),
        womens_only_rate=("product_preference", lambda s: (s == "Womens Only").mean()),
        both_rate=("product_preference", lambda s: (s == "Both").mean()),
        neither_rate=("product_preference", lambda s: (s == "Neither").mean()),
    )
    if order:
        g = g.reindex(order)
    g.insert(1, "share_pct", g["n"] / len(df) * 100)
    return g.round(5).reset_index().rename(columns={dim: "cohort"}).assign(dimension=dim)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    df = load_analysis_frame()
    n = len(df)

    # ========== Module 1: 历史消费价值与集中度 ==========
    h = df["history"]
    quantiles = {f"p{q}": float(h.quantile(q / 100)) for q in [10, 25, 50, 75, 90, 95, 99]}
    hist_summary = {
        "mean": float(h.mean()), "std": float(h.std()), "min": float(h.min()), "max": float(h.max()),
        "skew": float(h.skew()), "kurtosis": float(h.kurtosis()), "quantiles": quantiles,
        "gini": gini(h.values),
    }
    h_sorted = np.sort(h.values)[::-1]
    total_h = h_sorted.sum()
    top_contrib = {f"top{pct}pct": {
        "n": int(len(h_sorted) * pct / 100),
        "share_of_history_pct": round(float(h_sorted[:int(len(h_sorted) * pct / 100)].sum() / total_h * 100), 4),
    } for pct in [1, 5, 10, 20]}
    top20_history = h.value_counts().head(20).rename_axis("history").reset_index(name="count")
    top20_history["share_pct"] = (top20_history["count"] / n * 100).round(4)

    # Lorenz & cumulative contribution curve
    h_asc = np.sort(h.values)
    pop = np.linspace(0, 1, len(h_asc) + 1)
    cum_h = np.concatenate([[0.0], np.cumsum(h_asc)]) / total_h
    # cumulative contribution when sorted descending (top x% users)
    cum_desc = np.concatenate([[0.0], np.cumsum(h_sorted)]) / total_h
    pop_desc = np.linspace(0, 1, len(h_sorted) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    ax = axes[0]
    ax.hist(h, bins=80, color=COLORS[0], alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.axvline(29.99, color=COLORS[3], linestyle="--", linewidth=1.6, label="29.99 美元聚集点 (7,947人, 12.42%)")
    ax.set_xlim(0, 1200)
    ax.set_xlabel("过去一年消费金额 history ($)")
    ax.set_ylabel("客户数")
    ax.set_title("Fig1-A 历史消费金额分布（截断至 $1,200 显示长尾）")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    ax.plot(pop * 100, cum_h * 100, color=COLORS[0], linewidth=2, label="洛伦兹曲线（由低到高）")
    ax.plot([0, 100], [0, 100], color="#888888", linestyle=":", label="完全平等线")
    ax.plot(pop_desc * 100, cum_desc * 100, color=COLORS[1], linewidth=2, label="高价值用户累计贡献")
    for pct in [20, 80]:
        idx = int(round(len(h_sorted) * pct / 100))
        ax.scatter([pct], [cum_desc[idx] * 100], color=COLORS[1], s=42, zorder=5)
        ax.annotate(f"Top {pct}% → {cum_desc[idx]*100:.1f}%",
                    (pct, cum_desc[idx] * 100), textcoords="offset points", xytext=(8, -18), fontsize=9)
    ax.set_xlabel("客户累计占比 (%)")
    ax.set_ylabel("历史消费累计占比 (%)")
    ax.set_title(f"Fig1-B 消费集中度（Gini = {hist_summary['gini']:.3f}）")
    ax.legend(frameon=False, fontsize=9)
    save_fig(fig, "fig1_history_distribution")

    # ========== Module 2: 购买间隔与生命周期 (R-M) ==========
    recency_profile = profile_table(df, "recency_band",
        ["1-3月(近期)", "4-6月(中期)", "7-9月(较久)", "10-12月(长期)"])
    rm_pivot = df.pivot_table(index="history_band", columns="recency", values="row_id",
                              aggfunc="count", fill_value=0)
    rm_pct = rm_pivot.div(rm_pivot.sum(axis=0), axis=1) * 100
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    ax = axes[0]
    sns.heatmap(rm_pivot, cmap="Blues", annot=True, fmt="d", ax=ax, cbar_kws={"label": "客户数"})
    ax.set_title("Fig2-A 购买间隔 × 历史消费分档（R-M 二维分布）")
    ax.set_xlabel("距上次购买月数 recency")
    ax.set_ylabel("历史消费分档")
    ax = axes[1]
    sns.heatmap(rm_pct.round(1), cmap="YlGnBu", annot=True, fmt=".1f", ax=ax,
                cbar_kws={"label": "列内占比 (%)"})
    ax.set_title("Fig2-B 各 recency 月份内的消费分档结构 (%)")
    ax.set_xlabel("距上次购买月数 recency")
    ax.set_ylabel("历史消费分档")
    save_fig(fig, "fig2_recency_heatmap")

    # ========== Module 3: 商品购买偏好 ==========
    pref_candidates = ["Mens Only", "Womens Only", "Both", "Neither"]
    pref_order = [p for p in pref_candidates if p in set(df.product_preference)]
    pref_profile = profile_table(df, "product_preference", pref_order)
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    sizes = [int((df.product_preference == p).sum()) for p in pref_order]
    axes[0].bar(pref_order, sizes, color=COLORS[:len(pref_order)])
    axes[0].set_title("Fig3-A 商品偏好用户规模（数据中无 Neither 类）")
    axes[0].set_ylabel("客户数")
    for i, v in enumerate(sizes):
        axes[0].text(i, v + 120, f"{v:,}\n({v/n*100:.1f}%)", ha="center", fontsize=9)
    axes[0].set_ylim(0, max(sizes) * 1.25)
    g = df.groupby("product_preference")
    axes[1].boxplot([g.get_group(p).history.values for p in pref_order], labels=pref_order)
    axes[1].set_ylim(0, 700)
    axes[1].set_title("Fig3-B 各偏好人群历史消费分布")
    axes[1].set_ylabel("history ($)")
    rec_means = [g.get_group(p).recency.mean() for p in pref_order]
    axes[2].bar(pref_order, rec_means, color=COLORS[:len(pref_order)])
    axes[2].set_title("Fig3-C 平均购买间隔（月）")
    axes[2].set_ylabel("平均 recency")
    for i, v in enumerate(rec_means):
        axes[2].text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=9)
    for ax in axes:
        ax.tick_params(axis="x", rotation=15)
    save_fig(fig, "fig3_product_preference")

    # ========== Module 4: 渠道与地域 ==========
    channel_profile = profile_table(df, "channel", ["Web", "Phone", "Multichannel"])
    region_profile = profile_table(df, "zip_display", ["Urban", "Suburban", "Rural"])
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    for ax, prof, title in [(axes[0], channel_profile, "Fig4-A 购买渠道"),
                            (axes[1], region_profile, "Fig4-B 地区类型（展示层规范为 Suburban）")]:
        x = np.arange(len(prof))
        w = 0.36
        ax.bar(x - w/2, prof["median_history"], width=w, color=COLORS[0], label="历史消费中位数 ($)")
        ax.bar(x + w/2, prof["newbie_rate"] * 100, width=w, color=COLORS[1], label="新客户比例 (%)")
        ax.set_xticks(x); ax.set_xticklabels(prof["cohort"])
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=9)
        for i, r in prof.iterrows():
            ax.text(i - w/2, r["median_history"] + 2, f"{r['median_history']:.0f}", ha="center", fontsize=9)
            ax.text(i + w/2, r["newbie_rate"] * 100 + 1, f"{r['newbie_rate']*100:.1f}%", ha="center", fontsize=9)
    axes[0].set_ylabel("中位数 $ / 新客比例 %")
    save_fig(fig, "fig4_channel_region")

    # ========== Module 5: 实验后总体行为漏斗 ==========
    n_visit = int(df.visit.sum())
    n_conv = int(df.conversion.sum())
    n_spend = int((df.spend > 0).sum())
    funnel = pd.DataFrame([
        {"stage": "1_随机分配客户(含对照组)", "n": n, "pct_of_total": 100.0, "pct_of_prev": 100.0},
        {"stage": "2_两周内访问网站", "n": n_visit, "pct_of_total": round(n_visit/n*100, 4),
         "pct_of_prev": round(n_visit/n*100, 4)},
        {"stage": "3_两周内完成购买", "n": n_conv, "pct_of_total": round(n_conv/n*100, 4),
         "pct_of_prev": round(n_conv/n_visit*100, 4)},
        {"stage": "4_产生消费金额", "n": n_spend, "pct_of_total": round(n_spend/n*100, 4),
         "pct_of_prev": round(n_spend/n_conv*100, 4)},
    ])
    funnel_summary = {
        "overall_visit_rate": round(n_visit / n, 6),
        "overall_conversion_rate": round(n_conv / n, 6),
        "visit_to_purchase_rate": round(n_conv / n_visit, 6),
        "overall_rpu": round(float(df.spend.mean()), 6),
        "arppu": round(float(df.loc[df.spend > 0, "spend"].mean()), 4),
        "total_spend": round(float(df.spend.sum()), 2),
    }
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    stages = funnel["stage"].tolist()
    vals = funnel["n"].values
    bars = ax.barh(stages[::-1], vals[::-1], color=COLORS[:4][::-1], height=0.62)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 700, b.get_y() + b.get_height()/2, f"{v:,} ({v/n*100:.2f}%)",
                va="center", fontsize=10)
    ax.set_xlim(0, n * 1.22)
    ax.set_xlabel("客户数（括号内为占全量比例）")
    ax.set_title("Fig5 营销实验总体用户行为漏斗（含对照组，非触达漏斗）")
    save_fig(fig, "fig5_behavior_funnel")

    # ========== Module 6: 结果变量统计特征 ==========
    pos = df.loc[df.spend > 0, "spend"]
    spend_stats = {
        "zero_share_pct": round(float((df.spend == 0).mean() * 100), 4),
        "positive_n": int(len(pos)),
        "mean_all": round(float(df.spend.mean()), 4),
        "std_all": round(float(df.spend.std()), 4),
        "skew_all": round(float(df.spend.skew()), 4),
        "kurtosis_all": round(float(df.spend.kurtosis()), 4),
        "p95_all": float(df.spend.quantile(0.95)),
        "p99_all": float(df.spend.quantile(0.99)),
        "p999_all": float(df.spend.quantile(0.999)),
        "max_all": float(df.spend.max()),
        "count_499": int((df.spend == 499).sum()),
        "positive_mean": round(float(pos.mean()), 4),
        "positive_median": float(pos.median()),
        "positive_std": round(float(pos.std()), 4),
        "positive_skew": round(float(pos.skew()), 4),
        "positive_kurtosis": round(float(pos.kurtosis()), 4),
        "positive_p95": float(pos.quantile(0.95)),
        "positive_p99": float(pos.quantile(0.99)),
        "positive_top1pct_share_of_positive_spend": round(
            float(np.sort(pos.values)[::-1][:max(1, int(len(pos) * 0.01))].sum() / pos.sum() * 100), 4),
        "positive_top1pct_share_of_total_spend": round(
            float(np.sort(pos.values)[::-1][:max(1, int(len(pos) * 0.01))].sum() / df.spend.sum() * 100), 4),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    axes[0].pie([int((df.spend == 0).sum()), int((df.spend > 0).sum())],
                labels=None, autopct=lambda p: f"{p:.2f}%" if p > 5 else "",
                pctdistance=0.65, colors=["#D9E1F2", COLORS[0]], startangle=90,
                wedgeprops={"edgecolor": "white", "width": 0.55})
    axes[0].legend(["spend = 0（未购买）", "spend > 0（购买）"], loc="lower center",
                   bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=9)
    axes[0].set_title("Fig6-A 零值集中程度")
    axes[1].hist(pos, bins=40, color=COLORS[1], alpha=0.9, edgecolor="white", linewidth=0.4)
    axes[1].axvline(pos.mean(), color=COLORS[3], linestyle="--", label=f"均值 ${pos.mean():.2f}")
    axes[1].axvline(pos.median(), color=COLORS[2], linestyle="--", label=f"中位数 ${pos.median():.2f}")
    axes[1].set_xlabel("购买用户消费金额 ($)")
    axes[1].set_ylabel("购买用户数")
    axes[1].set_title(f"Fig6-B 仅购买用户消费分布 (n={len(pos)}, max=${pos.max():.0f})")
    axes[1].legend(frameon=False)
    save_fig(fig, "fig6_spend_distribution")

    # ========== Module 7: CUPED 适用性预评估 (dev set only) ==========
    dev = df[df.split == "dev"]
    cuped_rows = []
    for cov in ["history", "recency"]:
        for outcome in ["visit", "conversion", "spend"]:
            pear = float(stats.pearsonr(dev[cov], dev[outcome]).statistic)
            spear = float(stats.spearmanr(dev[cov], dev[outcome]).statistic)
            cuped_rows.append({
                "covariate": cov, "outcome": outcome,
                "pearson_r": round(pear, 6),
                "spearman_r": round(spear, 6),
                "theoretical_vr_pct": round(pear ** 2 * 100, 4),
                "dev_n": int(len(dev)),
            })
    cuped_df = pd.DataFrame(cuped_rows)
    cuped_df.to_csv(REPORTS / "phase2_cuped_diagnostics.csv", index=False, encoding="utf-8-sig")

    # ---- Save CSV / JSON deliverables ----
    profiles = pd.concat([profile_table(df, "newbie", [0, 1]).assign(dimension="newbie"),
                          recency_profile, pref_profile, channel_profile, region_profile], ignore_index=True)
    profiles["cohort"] = profiles["cohort"].astype(str)
    profiles.to_csv(REPORTS / "phase2_customer_profiles.csv", index=False, encoding="utf-8-sig")
    funnel.to_csv(REPORTS / "phase2_behavior_funnel.csv", index=False, encoding="utf-8-sig")

    consumption_rows = [{"metric": f"history_{k}", "value": v} for k, v in quantiles.items()]
    consumption_rows += [{"metric": f"history_{k}", "value": v} for k, v in
                         [("mean", hist_summary["mean"]), ("std", hist_summary["std"]),
                          ("gini", hist_summary["gini"])]] + \
                        [{"metric": f"history_{k}", "value": v["share_of_history_pct"]}
                         for k, v in top_contrib.items()] + \
                        [{"metric": f"spend_{k}", "value": v} for k, v in spend_stats.items()]
    pd.DataFrame(consumption_rows).to_csv(
        REPORTS / "phase2_consumption_distribution.csv", index=False, encoding="utf-8-sig")

    results = {
        "n": n, "dev_n": int(len(dev)), "test_n": int((df.split == "test").sum()),
        "module1_history": {**hist_summary, "top_contrib": top_contrib,
                            "top20_history": top20_history.to_dict("records")},
        "module2_recency": recency_profile.to_dict("records"),
        "module3_preference": pref_profile.to_dict("records"),
        "module4_channel": channel_profile.to_dict("records"),
        "module4_region": region_profile.to_dict("records"),
        "module5_funnel": {"stages": funnel.to_dict("records"), "summary": funnel_summary},
        "module6_spend": spend_stats,
        "module7_cuped": cuped_df.to_dict("records"),
    }
    (REPORTS / "phase2_eda_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
