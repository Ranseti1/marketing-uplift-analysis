"""Phase 3: A/B experiment evaluation (full 64,000 ITT sample).

Modules:
  1. SQL / Python independent group metrics & reconciliation
  2. ATE: 3 comparisons x 3 metrics = 9 primary tests, Holm FWER=0.05
  3. Bootstrap (10,000 resamples) robustness for RPU
  4. RPU = CVR x ARPPU symmetric revenue decomposition
  5. CUPED sensitivity (history / recency, HC3 robust SE)
  6. High-spend ($499 and positive-spend high quantile cap) sensitivity
  7. Figures Fig7-Fig11 (PNG 180dpi + SVG)

Scope discipline: no HTE, no uplift model, no strategy ranking, no ROI.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from pathlib import Path

import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import statsmodels.api as sm

from load_data import RAW_CSV, ROOT

PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
ASSETS = ROOT / "assets"
SQL_FILE = ROOT / "sql" / "03_experiment_analysis.sql"
DB_FILE = PROC / "hillstrom.db"

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]

GROUPS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
GROUP_LABEL = {"No E-Mail": "No E-Mail", "Mens E-Mail": "Mens E-Mail", "Womens E-Mail": "Womens E-Mail"}
COMPARISONS = [
    ("Mens E-Mail", "No E-Mail", "Mens-Control"),
    ("Womens E-Mail", "No E-Mail", "Womens-Control"),
    ("Mens E-Mail", "Womens E-Mail", "Mens-Womens"),
]
METRICS = [("visit", "Visit"), ("conversion", "Conversion"), ("spend", "RPU")]
ALPHA = 0.05
N_BOOT = 10000
BOOT_SEED = 42


def load_data() -> pd.DataFrame:
    return pd.read_csv(RAW_CSV)


def sql_blocks() -> dict[str, str]:
    text = SQL_FILE.read_text(encoding="utf-8")
    return dict(re.findall(r"-- QUERY:(\w+)\n(.*?)-- END:\1", text, flags=re.S))


def run_sql(sql_text: str) -> pd.DataFrame:
    with sqlite3.connect(DB_FILE) as conn:
        conn.create_function("SQRT", 1, math.sqrt)  # Python's sqlite3 has no math extension by default
        return pd.read_sql_query(sql_text, conn)


def save_fig(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ASSETS / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def holm_adjust(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def wilson_ci(k: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(center - half), float(center + half)


def newcombe_diff_ci(k1: int, n1: int, k0: int, n0: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Newcombe hybrid Wilson score interval for p1 - p0 (method 10)."""
    p1, p0 = k1 / n1, k0 / n0
    l1, u1 = wilson_ci(k1, n1, alpha)
    l0, u0 = wilson_ci(k0, n0, alpha)
    lower = (p1 - p0) - np.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2)
    upper = (p1 - p0) + np.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)
    return float(lower), float(upper)


def prop_z_test(k1: int, n1: int, k0: int, n0: int, alpha: float = ALPHA) -> dict:
    """Main: unpooled-variance Wald Z (Newcombe hybrid Wilson CI).

    Sensitivity: pooled-proportion Score Z (H0 variance estimate), reported alongside
    without switching the primary method based on which p-value is smaller.
    """
    p1, p0 = k1 / n1, k0 / n0
    diff = p1 - p0
    se = float(np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0))
    z = diff / se
    p = float(2 * stats.norm.sf(abs(z)))
    lo, hi = newcombe_diff_ci(k1, n1, k0, n0, alpha)
    zb = stats.norm.ppf(1 - alpha / 18)  # Bonferroni simultaneous 95% CI over 9 tests
    p_pool = (k1 + k0) / (n1 + n0)
    se0 = float(np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n0)))
    z_score = diff / se0 if se0 > 0 else np.nan
    p_score = float(2 * stats.norm.sf(abs(z_score))) if se0 > 0 else np.nan
    return dict(mean_treat=p1, mean_ctrl=p0, ate=diff, rel_lift=diff / p0 if p0 else np.nan,
                se=se, p_raw=p, ci_low=lo, ci_high=hi,
                bonf_ci_low=diff - zb * se, bonf_ci_high=diff + zb * se,
                test_stat=z, test_name="Two-proportion Wald Z (unpooled variance; Newcombe CI)",
                score_se0=se0, score_z=z_score, score_p=p_score)


def welch_test(a: np.ndarray, b: np.ndarray, alpha: float = ALPHA) -> dict:
    n1, n0 = len(a), len(b)
    m1, m0 = float(np.mean(a)), float(np.mean(b))
    v1, v0 = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se = float(np.sqrt(v1 / n1 + v0 / n0))
    df = (v1 / n1 + v0 / n0) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v0 / n0) ** 2 / (n0 - 1))
    diff = m1 - m0
    t = diff / se
    p = float(2 * stats.t.sf(abs(t), df))
    tc = stats.t.ppf(1 - alpha / 2, df)
    tb = stats.t.ppf(1 - alpha / 18, df)
    return dict(mean_treat=m1, mean_ctrl=m0, ate=diff, rel_lift=diff / m0 if m0 else np.nan,
                se=se, p_raw=p, ci_low=diff - tc * se, ci_high=diff + tc * se,
                bonf_ci_low=diff - tb * se, bonf_ci_high=diff + tb * se,
                test_stat=t, df=df, test_name="Welch t")


# ---------- Module 1: group metrics & SQL/Python reconciliation ----------
def module1_group_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    sql = sql_blocks()
    sql_g = run_sql(sql["GROUP_METRICS"])
    sql_pair = run_sql(sql["PAIRWISE_RPU"])

    py_rows = []
    for g in GROUPS:
        d = df[df.segment == g]
        s = d.spend
        v = s.var(ddof=1)
        py_rows.append({
            "segment": g, "n": int(len(d)), "visits": int(d.visit.sum()),
            "conversions": int(d.conversion.sum()), "total_spend": round(float(s.sum()), 2),
            "visit_rate": float(d.visit.mean()),
            "conversion_rate": float(d.conversion.mean()),
            "visit_to_purchase_rate": float(d.loc[d.visit == 1, "conversion"].mean()),
            "rpu": float(s.mean()), "arppu": float(s[s > 0].mean()),
            "spend_mean": float(s.mean()), "spend_std": float(np.sqrt(v)),
            "spend_se": float(np.sqrt(v / len(d))),
            "n_499": int((s == 499).sum()), "spend_499": float(s[s == 499].sum()),
        })
    py_g = pd.DataFrame(py_rows)
    merged = py_g.merge(sql_g, on="segment", suffixes=("_py", "_sql"))
    numeric_cols = [c for c in py_g.columns if c != "segment"]
    max_abs_diff = {c: float(np.max(np.abs(merged[f"{c}_py"] - merged[f"{c}_sql"]))) for c in numeric_cols}
    tol = 1e-4
    reconcile_ok = all(v <= tol for v in max_abs_diff.values())
    out = py_g.copy()
    out["sql_python_max_abs_diff"] = [max(max_abs_diff[c] for c in numeric_cols)] * len(out)
    out["reconcile_status"] = "PASS" if reconcile_ok else "FAIL"
    out.to_csv(REPORTS / "phase3_group_metrics.csv", index=False, encoding="utf-8-sig")

    py_pair = {}
    for t, c, label in COMPARISONS:
        dt, dc = df[df.segment == t].spend.values, df[df.segment == c].spend.values
        py_pair[f"{t} - {c}"] = (float(dt.mean() - dc.mean()),
                                 float(np.sqrt(dt.var(ddof=1) / len(dt) + dc.var(ddof=1) / len(dc))))
    sql_pair_check = []
    for _, r in sql_pair.iterrows():
        label = r["comparison"].replace(" - ", "-")
        diff, se = py_pair[r["comparison"]]
        sql_pair_check.append({"comparison": label, "sql_rpu_diff": r["rpu_diff"],
                               "py_rpu_diff": round(diff, 6),
                               "sql_rpu_se": r["rpu_se"], "py_rpu_se": round(se, 8),
                               "max_abs_diff": round(max(abs(r["rpu_diff"] - diff), abs(r["rpu_se"] - se)), 8)})
    pair_ok = all(x["max_abs_diff"] <= tol for x in sql_pair_check)
    rec = {"group_metrics_pass": reconcile_ok, "pairwise_rpu_pass": pair_ok,
           "tolerance": tol, "max_abs_diff_by_column": max_abs_diff,
           "pairwise_check": sql_pair_check}
    return out, rec


# ---------- Module 2: ATE + Holm ----------
def module2_ate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t, c, label in COMPARISONS:
        dt, dc = df[df.segment == t], df[df.segment == c]
        for col, mlabel in METRICS:
            if col in ("visit", "conversion"):
                res = prop_z_test(int(dt[col].sum()), len(dt), int(dc[col].sum()), len(dc))
                res["fisher_p"] = float(stats.fisher_exact(
                    [[int(dt[col].sum()), len(dt) - int(dt[col].sum())],
                     [int(dc[col].sum()), len(dc) - int(dc[col].sum())]])[1])
            else:
                res = welch_test(dt[col].values, dc[col].values)
                res["fisher_p"] = np.nan
                res["score_se0"] = np.nan
                res["score_z"] = np.nan
                res["score_p"] = np.nan
            rows.append({
                "comparison": label, "treatment": t, "control": c, "metric": mlabel,
                "unit": "pp" if col != "spend" else "USD",
                "mean_treat": res["mean_treat"], "mean_ctrl": res["mean_ctrl"],
                "ate": res["ate"], "ate_display": res["ate"] * 100 if col != "spend" else res["ate"],
                "rel_lift": res["rel_lift"], "se": res["se"],
                "ci_low": res["ci_low"], "ci_high": res["ci_high"],
                "bonf_ci_low": res["bonf_ci_low"], "bonf_ci_high": res["bonf_ci_high"],
                "test_stat": res["test_stat"], "p_raw": res["p_raw"],
                "fisher_p_robustness": res["fisher_p"], "test_name": res["test_name"],
                "score_se0": res["score_se0"], "score_z": res["score_z"], "score_p": res["score_p"],
            })
    res_df = pd.DataFrame(rows)
    res_df["p_holm"] = holm_adjust(res_df["p_raw"].values)
    res_df["significant_holm"] = res_df["p_holm"] < ALPHA
    # Pooled-variance Score Z robustness family (same 9-test Holm scope)
    score_valid = res_df["score_p"].notna()
    res_df["score_p_holm"] = np.nan
    res_df.loc[score_valid, "score_p_holm"] = holm_adjust(res_df.loc[score_valid, "score_p"].values)
    res_df["score_significant_holm"] = np.where(
        score_valid, res_df["score_p_holm"] < ALPHA, np.nan)
    res_df["direction"] = np.where(
        ~res_df["significant_holm"], "未达显著",
        np.where(res_df["ate"] > 0, "正向显著", "负向显著"))
    unit_desc = {"Visit": "访问率", "Conversion": "购买转化率", "RPU": "人均消费 RPU"}
    interp = []
    for _, r in res_df.iterrows():
        val = r["ate_display"]
        s = f"{unit_desc[r['metric']]}绝对变化 {val:+.3f}{'pp' if r['unit']=='pp' else '美元'}（相对 {r['rel_lift']*100:+.1f}%），"
        if r["significant_holm"]:
            s += f"9 项 Holm 校正后显著（p={r['p_holm']:.4g}），方向为{r['direction']}。"
        else:
            s += f"9 项 Holm 校正后未达显著（p={r['p_holm']:.4g}），不能据此断言无效果；需结合置信区间与功效判断。"
        interp.append(s)
    res_df["business_interpretation"] = interp
    res_df.to_csv(REPORTS / "phase3_ate_results.csv", index=False, encoding="utf-8-sig")
    return res_df


# ---------- Module 3: Bootstrap ----------
def module3_bootstrap(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                      batch: int = 100) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    boot_means = {}
    for g in GROUPS:
        vals = df.loc[df.segment == g, "spend"].to_numpy(dtype=float)
        n = len(vals)
        means = np.empty(n_boot, dtype=float)
        for start in range(0, n_boot, batch):
            b = min(batch, n_boot - start)
            idx = rng.integers(0, n, size=(b, n))
            means[start:start + b] = vals[idx].mean(axis=1)
        boot_means[g] = means

    ate = pd.read_csv(REPORTS / "phase3_ate_results.csv")
    rows = []
    for t, c, label in COMPARISONS:
        diffs = boot_means[t] - boot_means[c]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        r = ate[(ate.comparison == label) & (ate.metric == "RPU")].iloc[0]
        welch_excl = (r["ci_low"] > 0) or (r["ci_high"] < 0)
        boot_excl = (lo > 0) or (hi < 0)
        n_le0 = int(np.sum(diffs <= 0))
        rows.append({
            "comparison": label, "n_boot": n_boot, "seed": seed,
            "point_estimate": float(r["ate"]), "welch_ci_low": float(r["ci_low"]),
            "welch_ci_high": float(r["ci_high"]),
            "bootstrap_se": float(diffs.std(ddof=1)),
            "bootstrap_ci_low": float(lo), "bootstrap_ci_high": float(hi),
            "ci_width_welch": float(r["ci_high"] - r["ci_low"]),
            "ci_width_bootstrap": float(hi - lo),
            "n_diff_le_0": n_le0,
            "prob_diff_le_0": float(np.mean(diffs <= 0)),
            "consistent_zero_exclusion": bool(welch_excl == boot_excl),
            "empirical_note": (f"{n_le0}/{n_boot} 次组内 Bootstrap 重抽样中 ΔRPU≤0，"
                               f"占 {n_le0/n_boot*100:.2f}%；为重抽样分布的经验比例，"
                               "不解释为真实效应方向的后验概率，也不是正式假设检验 P 值。"),
        })
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "phase3_bootstrap_results.csv", index=False, encoding="utf-8-sig")
    return out, boot_means


# ---------- Module 4: RPU revenue decomposition ----------
def module4_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t, c, label in COMPARISONS:
        dt, dc = df[df.segment == t], df[df.segment == c]
        cvr1, cvr0 = float(dt.conversion.mean()), float(dc.conversion.mean())
        a1, a0 = float(dt.loc[dt.spend > 0, "spend"].mean()), float(dc.loc[dc.spend > 0, "spend"].mean())
        rpu1, rpu0 = float(dt.spend.mean()), float(dc.spend.mean())
        actual = rpu1 - rpu0
        conv_contrib = (cvr1 - cvr0) * (a1 + a0) / 2
        arppu_contrib = (a1 - a0) * (cvr1 + cvr0) / 2
        # Signed shares: retain negative contribution direction and sum to 100%.
        # When net change is near zero, omit shares and report dollar contributions only.
        shares_valid = abs(actual) >= 1e-6
        cvr_share = conv_contrib / actual * 100 if shares_valid else np.nan
        arppu_share = arppu_contrib / actual * 100 if shares_valid else np.nan
        rows.append({
            "comparison": label,
            "cvr_treat": cvr1, "cvr_ctrl": cvr0, "arppu_treat": a1, "arppu_ctrl": a0,
            "rpu_ctrl": rpu0, "rpu_treat": rpu1, "rpu_actual_delta": actual,
            "cvr_contribution": conv_contrib, "arppu_contribution": arppu_contrib,
            "sum_of_contributions": conv_contrib + arppu_contrib,
            "absolute_check_error": abs(conv_contrib + arppu_contrib - actual),
            "check_pass": bool(abs(conv_contrib + arppu_contrib - actual) < 1e-9),
            "cvr_share_pct": cvr_share,
            "arppu_share_pct": arppu_share,
            "signed_share_sum_pct": cvr_share + arppu_share if shares_valid else np.nan,
            "shares_reported": bool(shares_valid),
            "cvr_share_of_abs_delta_pct": abs(conv_contrib) / abs(actual) * 100 if shares_valid else np.nan,
            "arppu_share_of_abs_delta_pct": abs(arppu_contrib) / abs(actual) * 100 if shares_valid else np.nan,
        })
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "phase3_revenue_decomposition.csv", index=False, encoding="utf-8-sig")
    return out


# ---------- Module 5: CUPED sensitivity ----------
def module5_cuped(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cov in ["history", "recency"]:
        for outcome, mlabel in METRICS:
            for t, c, label in COMPARISONS:
                sub = df[df.segment.isin([t, c])]
                dt, dc = sub[sub.segment == t], sub[sub.segment == c]
                y = sub[outcome].to_numpy(dtype=float)
                treat = (sub.segment == t).astype(float).to_numpy()
                xc = sub[cov].to_numpy(dtype=float)
                xc = xc - xc.mean()
                if outcome in ("visit", "conversion"):
                    p1, p0 = dt[outcome].mean(), dc[outcome].mean()
                    ate_un = float(p1 - p0)
                    se_un = float(np.sqrt(p1 * (1 - p1) / len(dt) + p0 * (1 - p0) / len(dc)))
                else:
                    w = welch_test(dt.spend.values, dc.spend.values)
                    ate_un, se_un = w["ate"], w["se"]
                X = sm.add_constant(np.column_stack([treat, xc]))
                fit = sm.OLS(y, X).fit(cov_type="HC3")
                ate_adj = float(fit.params[1])
                se_adj = float(fit.bse[1])
                vr = (1 - se_adj ** 2 / se_un ** 2) * 100
                z = stats.norm.ppf(0.975)
                # Sensitivity with identical HC3 SE estimation on both sides:
                # Y ~ treat (HC3) vs Y ~ treat + centered covariate (HC3).
                fit_base_hc3 = sm.OLS(y, sm.add_constant(treat)).fit(cov_type="HC3")
                se_un_hc3 = float(fit_base_hc3.bse[1])
                ate_un_hc3 = float(fit_base_hc3.params[1])
                vr_hc3 = (1 - se_adj ** 2 / se_un_hc3 ** 2) * 100
                rows.append({
                    "covariate": cov, "metric": mlabel, "comparison": label,
                    "ate_unadjusted": ate_un, "ate_adjusted": ate_adj,
                    "ate_shift": ate_adj - ate_un,
                    "se_unadjusted": se_un, "se_adjusted": se_adj,
                    "var_unadjusted": se_un ** 2, "var_adjusted": se_adj ** 2,
                    "variance_reduction_pct": vr,
                    "ci_width_unadjusted": 2 * z * se_un,
                    "ci_width_adjusted": 2 * z * se_adj,
                    "ci_width_change_pct": (se_adj / se_un - 1) * 100,
                    "ate_unadjusted_hc3": ate_un_hc3,
                    "se_unadjusted_hc3": se_un_hc3,
                    "ate_shift_hc3": ate_adj - ate_un_hc3,
                    "variance_reduction_hc3_pct": vr_hc3,
                    "ci_width_unadjusted_hc3": 2 * z * se_un_hc3,
                    "ci_width_change_hc3_pct": (se_adj / se_un_hc3 - 1) * 100,
                    "se_method": "OLS + HC3 heteroskedasticity-robust SE",
                    "se_method_consistency": "主口径：未调整 Wald/Welch vs 调整 OLS+HC3；敏感性：两侧统一 OLS+HC3",
                })
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "phase3_cuped_results.csv", index=False, encoding="utf-8-sig")
    return out


# ---------- Module 6: high-spend sensitivity ----------
def module6_high_spend(df: pd.DataFrame, ate_base: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    pos = df.loc[df.spend > 0, "spend"]
    cap_p98 = float(pos.quantile(0.98))
    cap_p95 = float(pos.quantile(0.95))
    scenarios = [("original", np.inf), ("cap_pos_p98", cap_p98), ("cap_pos_p95", cap_p95)]

    summary = {
        "count_499": int((df.spend == 499).sum()),
        "revenue_499": float(df.loc[df.spend == 499, "spend"].sum()),
        "share_of_total_revenue_pct": float(df.loc[df.spend == 499, "spend"].sum() / df.spend.sum() * 100),
        "by_group": {},
        "thresholds": {"cap_pos_p98": cap_p98, "cap_pos_p95": cap_p95},
        "scenarios": {},
    }
    for g in GROUPS:
        d = df[df.segment == g]
        d499 = d[d.spend == 499]
        summary["by_group"][g] = {
            "n_499": int(len(d499)),
            "revenue_499": float(d499.spend.sum()),
            "share_of_group_revenue_pct": float(d499.spend.sum() / d.spend.sum() * 100),
            "rpu_contribution_499": float(d499.spend.sum() / len(d)),
        }

    rows = []
    for scen, cap in scenarios:
        work = df.copy()
        if np.isfinite(cap):
            work["spend"] = work["spend"].clip(upper=cap)
        n_capped = int((df.spend > cap).sum()) if np.isfinite(cap) else 0
        scen_rows = []
        for t, c, label in COMPARISONS:
            dt, dc = work[work.segment == t], work[work.segment == c]
            res = welch_test(dt.spend.values, dc.spend.values)
            scen_rows.append({
                "scenario": scen, "threshold": cap if np.isfinite(cap) else np.nan,
                "comparison": label, "metric": "RPU", "ate": res["ate"],
                "se": res["se"], "p_raw": res["p_raw"],
                "ci_low": res["ci_low"], "ci_high": res["ci_high"],
                "n_capped": n_capped,
            })
        # visit/conversion unchanged; Pool all 9 tests for consistent Holm family
        unchanged = ate_base[ate_base.metric != "RPU"][["comparison", "metric", "p_raw"]].copy()
        unchanged["scenario"] = scen
        unchanged["threshold"] = cap if np.isfinite(cap) else np.nan
        unchanged["ate"] = np.nan
        unchanged["se"] = np.nan
        unchanged["ci_low"] = np.nan
        unchanged["ci_high"] = np.nan
        unchanged["n_capped"] = n_capped
        all_p = pd.concat([pd.DataFrame(scen_rows)[["p_raw"]], unchanged[["p_raw"]]], ignore_index=True)
        holm_all = holm_adjust(all_p["p_raw"].values)
        for idx, r in enumerate(scen_rows):
            r["p_holm"] = float(holm_all[idx])
            r["significant_holm"] = bool(r["p_holm"] < ALPHA)
            rows.append(r)
        summary["scenarios"][scen] = {
            "threshold": cap if np.isfinite(cap) else None,
            "n_capped": n_capped,
            "rpu_ate": {r["comparison"]: round(r["ate"], 6) for r in scen_rows},
            "rpu_p_holm": {r["comparison"]: round(r["p_holm"], 9) for r in scen_rows},
            "rpu_sig_holm": {r["comparison"]: bool(r["significant_holm"]) for r in scen_rows},
            "ranking_vs_control": sorted(
                [(r["comparison"], r["ate"]) for r in scen_rows if r["comparison"] != "Mens-Womens"],
                key=lambda x: -x[1]),
        }
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "phase3_sensitivity_results.csv", index=False, encoding="utf-8-sig")
    return out, summary


# ---------- Figures ----------
def make_fig7(df: pd.DataFrame, ate: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    for ax, (col, mlabel) in zip(axes, METRICS):
        xs, ys, errs = [], [], []
        for i, g in enumerate(GROUPS):
            d = df[df.segment == g]
            if col in ("visit", "conversion"):
                k, n = int(d[col].sum()), len(d)
                lo, hi = wilson_ci(k, n)
                val = k / n * 100
                ci = [(val - lo * 100), (hi * 100 - val)]
            else:
                val = d.spend.mean()
                hw = stats.t.ppf(0.975, len(d) - 1) * d.spend.std(ddof=1) / np.sqrt(len(d))
                ci = [hw, hw]
            xs.append(i); ys.append(val); errs.append(ci)
        ax.bar(xs, ys, color=COLORS[:3], width=0.58, alpha=0.9)
        ax.errorbar(xs, ys, yerr=np.array(errs).T, fmt="none", ecolor="#222222", capsize=4, linewidth=1.3)
        for i, (v, (dl, dh)) in enumerate(zip(ys, errs)):
            ax.text(i, v + dh + max(ys) * 0.02, f"{v:.3f}{'pp' if col!='spend' else '$'}",
                    ha="center", va="bottom", fontsize=9)
        comp_map = {"Mens E-Mail": "Mens-Control", "Womens E-Mail": "Womens-Control"}
        for i, g in enumerate(GROUPS[1:], start=1):
            row = ate[(ate.comparison == comp_map[g]) & (ate.metric == mlabel)].iloc[0]
            tag = "显著" if row.significant_holm else "未达显著"
            ax.text(i, max(ys) * 1.68, f"vs 对照\np={row.p_holm:.2g}\n({tag})",
                    ha="center", va="top", fontsize=8, color=COLORS[3] if row.significant_holm else "#555555")
        ax.set_xticks(xs, GROUPS, fontsize=9)
        ax.set_ylim(0, max(ys) * 1.78)
        ax.set_title(f"Fig7-{col[0].upper()} {mlabel}（95% 单项 CI）", fontsize=11)
        ax.set_ylabel("访问率 (pp)" if col == "visit" else "购买转化率 (pp)" if col == "conversion" else "RPU ($)")
    fig.suptitle("Fig7 三组营销效果与 95% 置信区间（全量 ITT，N=64,000）", fontsize=13, y=1.03)
    save_fig(fig, "fig7_group_effects_ci")


def make_fig8_with_dist(boot_means: dict) -> None:
    rows = pd.read_csv(REPORTS / "phase3_bootstrap_results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    for ax, (_, r) in zip(axes, rows.iterrows()):
        t, c, _ = next((t, c, lab) for t, c, lab in COMPARISONS if lab == r["comparison"])
        diffs = boot_means[t] - boot_means[c]
        ax.hist(diffs, bins=60, color=COLORS[0], alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.axvline(0, color=COLORS[3], linestyle="--", linewidth=1.5, label="零效应")
        ax.axvline(r["point_estimate"], color="#111111", linewidth=1.8, label="点估计")
        ax.axvline(r["bootstrap_ci_low"], color=COLORS[1], linestyle=":", linewidth=1.6)
        ax.axvline(r["bootstrap_ci_high"], color=COLORS[1], linestyle=":", linewidth=1.6,
                   label="Bootstrap 95% CI")
        ax.set_title(f"Fig8-{r['comparison']}\nΔRPU = {r['point_estimate']:+.3f}，95%CI [{r['bootstrap_ci_low']:.3f}, {r['bootstrap_ci_high']:.3f}]",
                     fontsize=10)
        ax.set_xlabel("人均消费增量 ΔRPU ($)")
        ax.set_ylabel("Bootstrap 频次")
        ax.legend(fontsize=8)
    fig.suptitle("Fig8 人均收入增量的 Bootstrap 经验分布（10,000 次，客户级重抽样，seed=42）", fontsize=13, y=1.04)
    save_fig(fig, "fig8_bootstrap_rpu")


def make_fig9(decomp: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    for ax, label in zip(axes, ["Mens-Control", "Womens-Control"]):
        r = decomp[decomp.comparison == label].iloc[0]
        start = r["rpu_ctrl"]
        steps = [("对照组 RPU", start, "total"),
                 ("转化率变化贡献", r["cvr_contribution"], "delta"),
                 ("ARPPU 变化贡献", r["arppu_contribution"], "delta"),
                 ("实验组 RPU", r["rpu_treat"], "total")]
        running = 0.0
        for i, (name, val, kind) in enumerate(steps):
            if kind == "total":
                ax.bar(i, val, color=COLORS[0] if i == 0 else COLORS[2], width=0.6)
                ax.text(i, val + 0.04, f"${val:.3f}", ha="center", fontsize=9)
                running = val
            else:
                color = COLORS[2] if val >= 0 else COLORS[3]
                ax.bar(i, val, bottom=running, color=color, width=0.6)
                ypos = running + val + (0.03 if val >= 0 else -0.12)
                ax.text(i, ypos, f"{val:+.3f}", ha="center", fontsize=9, color=color)
                running += val
        ax.axhline(start, color="#888888", linestyle="--", linewidth=0.9)
        ax.set_xticks(range(4), [s[0] for s in steps], fontsize=9)
        ax.set_ylabel("RPU ($)")
        ax.set_title(f"Fig9-{label}\n实际 ΔRPU={r['rpu_actual_delta']:+.3f}，两项贡献合计误差={r['absolute_check_error']:.1e}",
                     fontsize=10)
        ax.set_ylim(0, max(r["rpu_ctrl"], r["rpu_treat"]) * 1.28)
    fig.suptitle("Fig9 RPU 收入增量贡献瀑布图（对称分解，经营指标描述性拆解）", fontsize=13, y=1.04)
    save_fig(fig, "fig9_rpu_waterfall")


def make_fig10(ate: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    for ax, (col, mlabel) in zip(axes, METRICS):
        sub = ate[ate.metric == mlabel].reset_index(drop=True)
        scale = 100 if col != "spend" else 1
        ys = np.arange(len(sub))[::-1]
        vals = sub.ate_display.values
        lo = sub.ci_low.values * scale
        hi = sub.ci_high.values * scale
        colors = [COLORS[3] if s and v > 0 else COLORS[0] if s else "#999999"
                  for s, v in zip(sub.significant_holm, vals)]
        ax.errorbar(vals, ys, xerr=[vals - lo, hi - vals], fmt="o", color="#222222",
                    ecolor="#555555", capsize=3, markersize=6)
        ax.scatter(vals, ys, color=colors, s=55, zorder=3)
        ax.axvline(0, color=COLORS[3], linestyle="--", linewidth=1.2)
        for y, r in zip(ys, sub.itertuples()):
            ax.text(r.ate_display + (hi[list(ys).index(y)] - r.ate_display) * 0.12,
                    y + 0.18, f"Holm p={r.p_holm:.2g}" + (" *" if r.significant_holm else ""),
                    fontsize=8, ha="left")
        ax.set_yticks(ys, sub.comparison, fontsize=9)
        ax.set_ylim(-0.65, 2.75)
        ax.set_title(f"Fig10-{mlabel}（{'百分点' if col!='spend' else '美元'}，单项 95% CI）",
                     fontsize=10, pad=12)
        ax.set_xlabel("绝对处理效应 ATE (pp)" if col != "spend" else "绝对处理效应 ATE ($)")
        ax.set_xlim(min(lo.min(), 0) * 1.35, max(hi.max(), 0) * 1.62)
    fig.suptitle("Fig10 ATE 效应量森林图（9 项主检验 Holm 校正，* 表示 p<0.05）", fontsize=13, y=1.04)
    save_fig(fig, "fig10_ate_forest")


def make_fig11(cuped: pd.DataFrame, sens: pd.DataFrame, sens_summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.0))
    # Panel A: CUPED actual variance reduction by covariate x outcome
    grp = cuped.groupby(["covariate", "metric"])["variance_reduction_pct"].agg(["mean", "min", "max"]).reset_index()
    labels = [f"{r.covariate}\n→{r.metric}" for r in grp.itertuples()]
    x = np.arange(len(grp))
    axes[0].bar(x, grp["mean"], color=[COLORS[0], COLORS[1], COLORS[2], COLORS[3], COLORS[4], COLORS[5]], width=0.62)
    axes[0].errorbar(x, grp["mean"], yerr=[grp["mean"] - grp["min"], grp["max"] - grp["mean"]],
                     fmt="none", ecolor="#333333", capsize=3, linewidth=1.2)
    for i, v in enumerate(grp["mean"]):
        axes[0].text(i, v + 0.08, f"{v:+.2f}%", ha="center", fontsize=9)
    axes[0].set_xticks(x, labels, fontsize=8)
    axes[0].axhline(0, color="#444444", linewidth=0.9)
    axes[0].set_ylim(min(-0.4, grp["min"].min() - 0.2), max(0.8, grp["max"].max() + 0.35))
    axes[0].set_ylabel("实际估计方差缩减率 (%)")
    axes[0].set_title("Fig11-A CUPED 实际方差变化（OLS+HC3；柱=均值，须线=三组范围）", fontsize=10)

    # Panel B: high-spend sensitivity ΔRPU by scenario
    rpu_rows = sens[sens.metric == "RPU"]
    scen_order = ["original", "cap_pos_p98", "cap_pos_p95"]
    scen_label = {"original": "原始全量", "cap_pos_p98": "正消费 P98 截尾 (489.99)", "cap_pos_p95": "正消费 P95 截尾 (362.20)"}
    comp_order = ["Mens-Control", "Womens-Control", "Mens-Womens"]
    offsets = np.array([-0.2, 0.0, 0.2])
    for j, comp in enumerate(comp_order):
        xs = np.arange(3) + offsets[j]
        ys, los, his = [], [], []
        for i, scen in enumerate(scen_order):
            r = rpu_rows[(rpu_rows.scenario == scen) & (rpu_rows.comparison == comp)].iloc[0]
            ys.append(r.ate); los.append(r.ci_low); his.append(r.ci_high)
        axes[1].errorbar(xs, ys, yerr=[np.array(ys) - np.array(los), np.array(his) - np.array(ys)],
                         fmt="o", color=COLORS[j], ecolor=COLORS[j], capsize=3, label=comp)
    axes[1].axhline(0, color="#444444", linestyle="--", linewidth=1.0)
    axes[1].set_xticks(range(3), [scen_label[s] for s in scen_order], fontsize=9)
    axes[1].set_ylabel("ΔRPU ($) 与单项 95% CI")
    axes[1].set_title(f"Fig11-B 高额消费敏感性（$499 共 {sens_summary['count_499']} 人）", fontsize=11)
    axes[1].legend(fontsize=9)
    fig.suptitle("Fig11 CUPED 与高额消费敏感性对照（主结论仍使用未经调整的原始全量口径）", fontsize=13, y=1.04)
    save_fig(fig, "fig11_cuped_highspend_sensitivity")


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    df = load_data()
    print(f"Loaded {len(df)} rows")

    group_metrics, rec = module1_group_metrics(df)
    print("SQL/Python reconciliation:", rec["group_metrics_pass"], rec["pairwise_rpu_pass"])
    ate = module2_ate(df)
    print("ATE table:"); print(ate[["comparison", "metric", "ate_display", "p_raw", "p_holm", "direction"]].to_string(index=False))
    boot, boot_means = module3_bootstrap(df)
    print("Bootstrap:"); print(boot[["comparison", "bootstrap_ci_low", "bootstrap_ci_high", "consistent_zero_exclusion"]].to_string(index=False))
    decomp = module4_decomposition(df)
    print("Decomposition check:", decomp["check_pass"].all())
    cuped = module5_cuped(df)
    print("CUPED max actual VR:", round(cuped.variance_reduction_pct.max(), 4))
    sens, sens_summary = module6_high_spend(df, ate)
    print("High spend summary:", json.dumps(sens_summary, ensure_ascii=False))

    make_fig7(df, ate)
    make_fig8_with_dist(boot_means)
    make_fig9(decomp)
    make_fig10(ate)
    make_fig11(cuped, sens, sens_summary)

    summary = {
        "phase": "Phase 3 A/B Experiment Evaluation",
        "n_rows": int(len(df)), "alpha": ALPHA, "holm_family_size": 9,
        "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "unit": "customer", "includes_zero_spend": True},
        "sql_python_reconciliation": rec,
        "group_metrics": group_metrics.drop(columns=["reconcile_status"]).to_dict("records"),
        "ate_results": ate.to_dict("records"),
        "bootstrap_results": boot.to_dict("records"),
        "revenue_decomposition": decomp.to_dict("records"),
        "cuped_summary": cuped.groupby(["covariate", "metric"])["variance_reduction_pct"]
                              .agg(["mean", "min", "max"]).round(5).reset_index().to_dict("records"),
        "cuped_overall_max_vr_pct": float(cuped.variance_reduction_pct.max()),
        "cuped_hc3_consistent_summary": cuped.groupby(["covariate", "metric"])["variance_reduction_hc3_pct"]
                                            .agg(["mean", "min", "max"]).round(5).reset_index().to_dict("records"),
        "cuped_hc3_consistent_max_vr_pct": float(cuped.variance_reduction_hc3_pct.max()),
        "signed_share_sum_check_pass": bool(
            decomp["shares_reported"].all() and
            np.allclose(decomp["signed_share_sum_pct"].values, 100.0, atol=1e-9)),
        "score_z_sensitivity_all_significant": bool(
            ate.loc[ate.score_p_holm.notna(), "score_significant_holm"].all()),
        "high_spend_sensitivity": sens_summary,
        "figures": ["fig7_group_effects_ci", "fig8_bootstrap_rpu", "fig9_rpu_waterfall",
                    "fig10_ate_forest", "fig11_cuped_highspend_sensitivity"],
    }
    (REPORTS / "phase3_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print("Phase 3 outputs written.")


if __name__ == "__main__":
    main()
