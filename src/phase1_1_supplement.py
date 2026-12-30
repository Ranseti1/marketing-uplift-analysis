"""Phase 1.1: 29.99 USD deep dive, mechanical-dedup sensitivity, exact MDE, and locked stratifed split.

Does not modify the official analysis sample (full 64,000 rows).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats, optimize
from sklearn.model_selection import train_test_split

from load_data import RAW_CSV, RAW_GZ, ROOT, EXPECTED_MD5

REPORTS = ROOT / "reports"
PROC = ROOT / "data" / "processed"
GROUPS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def normalize_zip(s: pd.Series) -> pd.Series:
    """Display-layer normalization only; raw field stays 'Surburban'."""
    return s.replace({"Surburban": "Suburban"})


def product_preference(df: pd.DataFrame) -> pd.Series:
    return np.select(
        [(df.mens == 1) & (df.womens == 0),
         (df.mens == 0) & (df.womens == 1),
         (df.mens == 1) & (df.womens == 1)],
        ["Mens Only", "Womens Only", "Both"],
        default="Neither",
    )


def exact_mde_two_proportions(p0: float, n: int, alpha: float, power: float = 0.80) -> float:
    """Numerical solution allowing unequal variances under H0 and H1 for two proportions."""
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)

    def achieved_power(delta: float) -> float:
        p1 = p0 + delta
        p_bar = (p0 + p1) / 2
        se0 = np.sqrt(2 * p_bar * (1 - p_bar) / n)
        se1 = np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n)
        return (stats.norm.cdf((delta - z_a * se0) / se1)
                + stats.norm.cdf((-delta - z_a * se0) / se1))

    return float(optimize.brentq(lambda d: achieved_power(d) - power, 1e-6, 0.5))


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_CSV)
    n = len(df)
    exact_dups = df.duplicated()
    dup_mask = df.duplicated(keep=False)
    p2999 = df.history == 29.99

    # ---- 1. 29.99 USD deep dive ----
    top20 = df.history.value_counts().head(20).rename_axis("history").reset_index(name="count")
    top20["share_pct"] = (top20["count"] / n * 100).round(4)
    top20.to_csv(REPORTS / "phase1_1_history_top20.csv", index=False, encoding="utf-8-sig")

    df_diag = df.assign(
        zip_display=normalize_zip(df.zip_code),
        product_preference=product_preference(df),
        is_2999=p2999,
        in_exact_dup=exact_dups,
        in_dup_group=dup_mask,
    )
    sub = df_diag[df_diag.is_2999]
    oth = df_diag[~df_diag.is_2999]

    def group_profile(d: pd.DataFrame) -> dict:
        return {
            "n": int(len(d)),
            "share_pct": round(len(d) / n * 100, 4),
            "newbie_rate": round(float(d.newbie.mean()), 5),
            "avg_recency": round(float(d.recency.mean()), 4),
            "median_recency": float(d.recency.median()),
            "avg_history": round(float(d.history.mean()), 4),
            "median_history": float(d.history.median()),
            "multichannel_rate": round(float((d.channel == "Multichannel").mean()), 5),
            "web_rate": round(float((d.channel == "Web").mean()), 5),
            "phone_rate": round(float((d.channel == "Phone").mean()), 5),
            "in_dup_group_rows": int(d.in_dup_group.sum()),
            "in_dup_group_pct": round(float(d.in_dup_group.mean() * 100), 4),
            "extra_duplicate_rows": int(d.in_exact_dup.sum()),
            "visit_rate": round(float(d.visit.mean()), 6),
            "conversion_rate": round(float(d.conversion.mean()), 6),
            "rpu": round(float(d.spend.mean()), 6),
        }

    comparison = pd.DataFrame([
        {"cohort": "全量用户", **group_profile(df_diag)},
        {"cohort": "history=29.99", **group_profile(sub)},
        {"cohort": "其他历史消费", **group_profile(oth)},
    ])

    dist_2999 = {
        "segment": sub.segment.value_counts().reindex(GROUPS).to_dict(),
        "segment_share_pct": (sub.segment.value_counts(normalize=True).reindex(GROUPS) * 100).round(4).to_dict(),
        "newbie": sub.newbie.value_counts().sort_index().to_dict(),
        "channel": sub.channel.value_counts().to_dict(),
        "zip_display": sub.zip_display.value_counts().to_dict(),
        "product_preference": sub.product_preference.value_counts().to_dict(),
        "history_segment": sub.history_segment.value_counts().sort_index().to_dict(),
    }
    dup_extra_amounts = df_diag.loc[df_diag.in_exact_dup, "history"].value_counts().head(10)
    deep_dive = {
        "top20_history": top20.to_dict("records"),
        "n_2999": int(p2999.sum()),
        "share_2999_pct": round(float(p2999.mean() * 100), 4),
        "dup_group_rows": int(dup_mask.sum()),
        "dup_group_rows_2999": int((dup_mask & p2999).sum()),
        "dup_group_rows_2999_share_pct": round(float((dup_mask & p2999).sum() / dup_mask.sum() * 100), 4),
        "extra_dup_rows": int(exact_dups.sum()),
        "extra_dup_rows_2999": int((exact_dups & p2999).sum()),
        "extra_dup_rows_2999_share_pct": round(float((exact_dups & p2999).sum() / exact_dups.sum() * 100), 4),
        "extra_dup_amount_top10": {str(k): int(v) for k, v in dup_extra_amounts.items()},
        "comparison": comparison.to_dict("records"),
        "distribution_2999": dist_2999,
    }
    (REPORTS / "phase1_1_duplicate_deep_dive.json").write_text(
        json.dumps(deep_dive, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    comparison.to_csv(REPORTS / "phase1_1_2999_vs_others.csv", index=False, encoding="utf-8-sig")

    # ---- 2. Mechanical dedup sensitivity ----
    dedup = df.drop_duplicates()
    def overall_stats(d: pd.DataFrame) -> dict:
        return {
            "n": int(len(d)), "visit_rate": round(float(d.visit.mean()), 6),
            "conversion_rate": round(float(d.conversion.mean()), 6),
            "conversions": int(d.conversion.sum()),
            "rpu": round(float(d.spend.mean()), 6),
        }
    dedup_seg = dedup.groupby("segment").agg(
        n=("visit", "size"), visit_rate=("visit", "mean"),
        conversion_rate=("conversion", "mean"), rpu=("spend", "mean"),
    ).reindex(GROUPS).round(6)
    dedup_sens = {
        "full": overall_stats(df),
        "dedup": overall_stats(dedup),
        "cvr_rel_change_pct": round((dedup.conversion.mean() / df.conversion.mean() - 1) * 100, 4),
        "visit_rel_change_pct": round((dedup.visit.mean() / df.visit.mean() - 1) * 100, 4),
        "rpu_rel_change_pct": round((dedup.spend.mean() / df.spend.mean() - 1) * 100, 4),
        "by_segment": dedup_seg.to_dict("index"),
    }
    (REPORTS / "phase1_1_dedup_sensitivity.json").write_text(
        json.dumps(dedup_sens, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- 3. MDE: heteroskedastic normal-approximation numerical solution ----
    # 0.05/3 = 3 comparisons planning reference; 0.05/9 = conservative 9-test planning threshold.
    ctrl = df[df.segment == "No E-Mail"]
    n_min = int(df.segment.value_counts().min())
    mde_exact = {}
    for name, col in [("visit", "visit"), ("conversion", "conversion")]:
        p0 = float(ctrl[col].mean())
        entry = {"baseline": p0, "n_per_group": n_min, "power": 0.80}
        for tag, alpha in [("alpha_3_comparisons", 0.05 / 3), ("alpha_9_tests", 0.05 / 9)]:
            z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(0.80)
            approx = float((z_a + z_b) * np.sqrt(2 * p0 * (1 - p0) / n_min))
            solved = exact_mde_two_proportions(p0, n_min, alpha, 0.80)
            entry[tag] = {
                "alpha_2sided": round(alpha, 6),
                "approx_equal_var_abs_pp": round(approx * 100, 4),
                "heteroskedastic_normal_abs_pp": round(solved * 100, 4),
                "relative_to_baseline_pct": round(solved / p0 * 100, 2),
            }
        # Backward-compatible flat fields (0.05/3 planning reference)
        entry.update({
            "alpha_2sided": round(0.05 / 3, 6),
            "approx_abs_pp": entry["alpha_3_comparisons"]["approx_equal_var_abs_pp"],
            "heteroskedastic_normal_abs_pp": entry["alpha_3_comparisons"]["heteroskedastic_normal_abs_pp"],
            "exact_unequal_var_abs_pp": entry["alpha_3_comparisons"]["heteroskedastic_normal_abs_pp"],
            "relative_to_baseline_pct": entry["alpha_3_comparisons"]["relative_to_baseline_pct"],
        })
        mde_exact[name] = entry
    (REPORTS / "phase1_1_mde_exact.json").write_text(
        json.dumps(mde_exact, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- 4. Lock stratified dev/test split (80/20, random_state=42) ----
    strata = (df["segment"] + "|" + df["conversion"].astype(str)).values
    idx = np.arange(n)
    dev_idx, test_idx = train_test_split(
        idx, test_size=0.20, random_state=42, stratify=strata, shuffle=True
    )
    dev_idx, test_idx = np.sort(dev_idx), np.sort(test_idx)
    split_df = pd.DataFrame({"row_id": idx, "segment": df.segment, "conversion": df.conversion})
    split_df["split"] = np.where(np.isin(idx, dev_idx), "dev", "test")
    split_df.to_csv(PROC / "split_indices.csv", index=False, encoding="utf-8-sig")

    split_cfg = {
        "dataset": "Hillstrom Email Marketing (scikit-uplift hillstrom-v1)",
        "source_md5": EXPECTED_MD5,
        "raw_csv_md5": md5_of(RAW_CSV),
        "raw_gz_md5": md5_of(RAW_GZ),
        "n_rows": n,
        "stable_row_id": "0..63999 = original CSV row order (0-based)",
        "method": "train_test_split with stratify=segment|conversion, shuffle=True",
        "random_state": 42,
        "dev_size": 0.8,
        "test_size": 0.2,
        "dev_n": int(len(dev_idx)),
        "test_n": int(len(test_idx)),
        "dev_conversions": int(df.loc[dev_idx, "conversion"].sum()),
        "test_conversions": int(df.loc[test_idx, "conversion"].sum()),
        "dev_strata_counts": {f"{k[0]}|{k[1]}": int(v) for k, v in df.loc[dev_idx].groupby(["segment", "conversion"]).size().items()},
        "test_strata_counts": {f"{k[0]}|{k[1]}": int(v) for k, v in df.loc[test_idx].groupby(["segment", "conversion"]).size().items()},
        "usage_rule": "Full 64,000 for overall ATE/descriptive; dev for model fitting & tuning (CV only); test strictly held out for final strategy evaluation, never used for feature selection or tuning.",
    }
    (PROC / "split_config.json").write_text(
        json.dumps(split_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps({
        "29_99": {k: v for k, v in deep_dive.items() if k != "top20_history"},
        "dedup_sensitivity": dedup_sens,
        "mde_exact": mde_exact,
        "split": {k: v for k, v in split_cfg.items() if not k.endswith("counts")},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
