"""Phase 4: Heterogeneous treatment effects & content-preference matching (DEV set only).

Data discipline:
  - Strictly uses the locked dev split (51,200 rows, 463 purchases) from split_indices.csv.
  - Verifies raw CSV MD5, row_id uniqueness, and segment/conversion alignment before use.
  - Never touches the 12,800-row test split for exploration, selection or tuning.

Modules:
  1. Data integrity + subgroup construction (7 dimensions)
  2. Subgroup x segment profiles & sparse-event diagnostics (+ SQL reconciliation)
  3. Subgroup ATE (3 comparisons x 3 outcomes) with BH-FDR within dimension families
  4. Joint Wald interaction tests Y ~ C(segment)*C(subgroup), LPM/OLS + HC3
     (RPU primary 3 dims: Holm; other/exploratory: BH-FDR)
  5. Content-preference matching DID linear contrast with HC3 robust SE (Holm over 3 outcomes)
  6. $29.99 special cohort专项 output
  7. Figures Fig12-Fig17 (PNG 180dpi + SVG)
  8. Phase 4.1: Logistic marginal-effect sensitivity + Q4 post-hoc robustness

Scope discipline: no uplift model, no final strategy ranking, no ROI.
"""
from __future__ import annotations

import hashlib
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
from scipy.special import expit
import statsmodels.api as sm
import statsmodels.formula.api as smf

from load_data import RAW_CSV, ROOT
from experiment import COMPARISONS, GROUPS, METRICS, holm_adjust, welch_test

PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
ASSETS = ROOT / "assets"
SQL_FILE = ROOT / "sql" / "04_customer_segments.sql"
DB_FILE = PROC / "hillstrom.db"
SPLIT_CSV = PROC / "split_indices.csv"
SPLIT_CFG = PROC / "split_config.json"

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#17A2B8"]

PRIMARY_DIMS = ["product_preference", "history_quintile", "recency_band"]
EXPLORE_DIMS = ["is_29_99", "newbie", "channel", "zip_code"]
ALL_DIMS = PRIMARY_DIMS + EXPLORE_DIMS
DIM_LABEL = {
    "product_preference": "历史商品偏好",
    "history_quintile": "历史消费五分位",
    "recency_band": "购买间隔",
    "is_29_99": "$29.99 特殊客群",
    "newbie": "新老客户",
    "channel": "历史渠道",
    "zip_code": "地区类型",
}
UNIT = {"Visit": "pp", "Conversion": "pp", "RPU": "USD"}


def bh_adjust(pvals) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted p-values (step-up)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adj_ranked = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    adj = np.empty(m, dtype=float)
    adj[order] = np.clip(adj_ranked, 0, 1)
    return adj


def sql_blocks() -> dict[str, str]:
    text = SQL_FILE.read_text(encoding="utf-8")
    return dict(re.findall(r"-- QUERY:(\w+)\n(.*?)-- END:\1", text, flags=re.S))


def run_sql(sql_text: str) -> pd.DataFrame:
    with sqlite3.connect(DB_FILE) as conn:
        conn.create_function("SQRT", 1, math.sqrt)
        return pd.read_sql_query(sql_text, conn)


def sync_split_table() -> None:
    """Idempotently expose the locked split index table to SQLite (no re-splitting)."""
    sp = pd.read_csv(SPLIT_CSV)
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("DROP TABLE IF EXISTS split_indices")
        conn.execute("""CREATE TABLE split_indices (
            row_id INTEGER PRIMARY KEY, segment TEXT, conversion INTEGER, split TEXT)""")
        conn.executemany("INSERT INTO split_indices VALUES (?,?,?,?)",
                         sp[["row_id", "segment", "conversion", "split"]].itertuples(index=False, name=None))
        conn.commit()


def save_fig(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ASSETS / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def load_dev() -> tuple[pd.DataFrame, dict]:
    cfg = json.loads(SPLIT_CFG.read_text(encoding="utf-8"))
    md5 = hashlib.md5(RAW_CSV.read_bytes()).hexdigest()
    assert md5 == cfg["raw_csv_md5"], f"Raw CSV MD5 mismatch: {md5} != {cfg['raw_csv_md5']}"
    df = pd.read_csv(RAW_CSV)
    sp = pd.read_csv(SPLIT_CSV)
    assert len(df) == cfg["n_rows"] == 64000
    assert sp.row_id.is_unique and sp.row_id.between(0, len(df) - 1).all()
    assert (sp.segment.values == df.segment.values).all()
    assert (sp.conversion.values == df.conversion.values).all()
    dev_ids = sp.loc[sp.split == "dev", "row_id"].to_numpy()
    test_ids = sp.loc[sp.split == "test", "row_id"].to_numpy()
    assert len(dev_ids) == cfg["dev_n"] == 51200
    assert len(test_ids) == cfg["test_n"] == 12800
    dev = df.loc[dev_ids].copy().reset_index(drop=True)
    dev.insert(0, "row_id", dev_ids)
    assert int(dev.conversion.sum()) == cfg["dev_conversions"] == 463
    assert int(dev.visit.sum()) == 7521

    sync_split_table()
    sql = sql_blocks()
    integrity = run_sql(sql["DEV_INTEGRITY"]).iloc[0]
    assert int(integrity.dev_n) == 51200 and int(integrity.dev_conversions) == 463
    # Order-statistic cutpoints on the dev set (identical to SQL window-function definition)
    ordered = np.sort(dev.history.to_numpy(dtype=float))
    n_dev = len(ordered)
    cuts = [float(ordered[int(p * n_dev) - 1]) for p in (0.2, 0.4, 0.6, 0.8)]
    sql_q = run_sql(sql["QUINTILE_CUTS"]).iloc[0]
    sql_cuts = [float(sql_q[c]) for c in ["q20", "q40", "q60", "q80"]]
    assert np.allclose(cuts, sql_cuts, atol=1e-9), f"Quintile cut mismatch {cuts} vs {sql_cuts}"

    dev["product_preference"] = np.where(
        dev.mens == 1,
        np.where(dev.womens == 1, "Both", "Mens Only"),
        np.where(dev.womens == 1, "Womens Only", "Neither"))
    dev["history_quintile"] = pd.cut(
        dev.history, bins=[-np.inf] + cuts + [np.inf],
        labels=["Q1", "Q2", "Q3", "Q4", "Q5"], right=True).astype(str)
    dev["recency_band"] = pd.cut(
        dev.recency, bins=[0, 3, 6, 9, 12],
        labels=["1-3月", "4-6月", "7-9月", "10-12月"]).astype(str)
    dev["is_29_99"] = np.where(dev.history.round(2).eq(29.99), "29.99特殊客群", "其他消费客群")
    dev["newbie"] = np.where(dev.newbie == 1, "新客", "老客")
    dev["zip_code"] = dev.zip_code.replace({"Surburban": "Suburban"})
    assert (dev.history.round(2).eq(29.99) == dev.history.eq(29.99)).all()

    dims = {
        "product_preference": ["Mens Only", "Womens Only", "Both"],
        "history_quintile": ["Q1", "Q2", "Q3", "Q4", "Q5"],
        "recency_band": ["1-3月", "4-6月", "7-9月", "10-12月"],
        "is_29_99": ["29.99特殊客群", "其他消费客群"],
        "newbie": ["新客", "老客"],
        "channel": ["Web", "Phone", "Multichannel"],
        "zip_code": ["Suburban", "Urban", "Rural"],
    }
    meta = {
        "raw_csv_md5": md5, "dev_n": len(dev), "dev_conversions": int(dev.conversion.sum()),
        "dev_visits": int(dev.visit.sum()), "dev_revenue": float(dev.spend.sum()),
        "quintile_cuts": dict(zip(["q20", "q40", "q60", "q80"], cuts)),
        "quintile_cuts_sql": dict(zip(["q20", "q40", "q60", "q80"], sql_cuts)),
        "dims": dims, "sql_integrity": integrity.to_dict(),
    }
    return dev, meta


def lpm_hc3(sub: pd.DataFrame, col: str, treat: str, ctrl: str) -> dict:
    """Linear probability / OLS with HC3 robust SE for a two-group difference."""
    d = sub[sub.segment.isin([treat, ctrl])]
    x = (d.segment == treat).astype(float).to_numpy()
    y = d[col].to_numpy(dtype=float)
    fit = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HC3")
    est = float(fit.params[1])
    se = float(fit.bse[1])
    p = float(fit.pvalues[1])
    ci = fit.conf_int()[1]
    return dict(ate=est, se=se, p_raw=p, ci_low=float(ci[0]), ci_high=float(ci[1]),
                mean_treat=float(d.loc[d.segment == treat, col].mean()),
                mean_ctrl=float(d.loc[d.segment == ctrl, col].mean()))


def diff_estimate(sub: pd.DataFrame, col: str, treat: str, ctrl: str) -> dict:
    if col in ("visit", "conversion"):
        return lpm_hc3(sub, col, treat, ctrl)
    dt = sub.loc[sub.segment == treat, col].to_numpy(dtype=float)
    dc = sub.loc[sub.segment == ctrl, col].to_numpy(dtype=float)
    w = welch_test(dt, dc)
    return dict(ate=w["ate"], se=w["se"], p_raw=w["p_raw"],
                ci_low=w["ci_low"], ci_high=w["ci_high"],
                mean_treat=w["mean_treat"], mean_ctrl=w["mean_ctrl"])


# ---------- Module 1: subgroup profiles ----------
def module1_profiles(dev: pd.DataFrame, dims: dict) -> tuple[pd.DataFrame, dict]:
    rows = []
    for dim, levels in dims.items():
        for lev in levels:
            g = dev[dev[dim] == lev]
            for seg in GROUPS:
                d = g[g.segment == seg]
                s = d.spend
                rows.append({
                    "dimension": dim, "dimension_label": DIM_LABEL[dim], "subgroup": lev, "segment": seg,
                    "n": int(len(d)), "visits": int(d.visit.sum()), "conversions": int(d.conversion.sum()),
                    "visit_rate": float(d.visit.mean()), "conversion_rate": float(d.conversion.mean()),
                    "rpu": float(s.mean()), "arppu": float(s[s > 0].mean()) if (s > 0).any() else np.nan,
                    "history_mean": float(d.history.mean()), "history_median": float(d.history.median()),
                    "small_sample": bool(len(d) < 1000),
                    "sparse_conversion": bool(d.conversion.sum() < 30),
                })
    out = pd.DataFrame(rows)
    sql_prof = run_sql(sql_blocks()["SUBGROUP_PROFILES"])
    # SQL uses original Surburban spelling for the zip_code dimension; align display layer
    m_zip = sql_prof.dimension == "zip_code"
    sql_prof.loc[m_zip, "subgroup"] = sql_prof.loc[m_zip, "subgroup"].replace({"Surburban": "Suburban"})
    sql_map = sql_prof
    shared = ["dimension", "subgroup", "segment", "n", "visits", "conversions",
              "visit_rate", "conversion_rate", "rpu", "arppu", "history_mean"]
    m = out.merge(sql_map, on=["dimension", "subgroup", "segment"], suffixes=("_py", "_sql"))
    max_diff = max(float(np.nanmax(np.abs(m[f"{c}_py"] - m[f"{c}_sql"]))) for c in shared[3:])
    recon = {"rows_py": len(out), "rows_sql": len(sql_prof), "matched_rows": len(m),
             "max_abs_diff": max_diff, "tolerance": 1e-4, "pass": bool(max_diff <= 1e-4 and len(m) == len(out))}
    out.to_csv(REPORTS / "phase4_subgroup_profiles.csv", index=False, encoding="utf-8-sig")
    return out, recon


# ---------- Module 2: subgroup ATE ----------
def module2_effects(dev: pd.DataFrame, dims: dict) -> pd.DataFrame:
    rows = []
    for dim, levels in dims.items():
        dim_rows = []
        for lev in levels:
            g = dev[dev[dim] == lev]
            for t, c, label in COMPARISONS:
                dt, dc = g[g.segment == t], g[g.segment == c]
                for col, mlabel in METRICS:
                    res = diff_estimate(g, col, t, c)
                    base = res["mean_ctrl"]
                    rel = res["ate"] / base if base else np.nan
                    # P0-2 fix: spend sums dollars, not purchase events.
                    # Conversion indicator counts purchase events for all three outcomes.
                    event_col = "conversion" if col == "spend" else col
                    ev_t, ev_c = int(dt[event_col].sum()), int(dc[event_col].sum())
                    assert 0 <= ev_t <= len(dt) and 0 <= ev_c <= len(dc), \
                        f"Invalid event counts: {ev_t}/{len(dt)}, {ev_c}/{len(dc)}"
                    if col == "spend":
                        assert int((dt.spend > 0).sum()) == ev_t and int((dc.spend > 0).sum()) == ev_c
                    span = (res["ci_high"] - res["ci_low"]) * (100 if col != "spend" else 1)
                    if min(ev_t, ev_c) < 30:
                        note = f"稀疏事件（两组事件数 {ev_t}/{ev_c}），点估计不稳定，只作探索性描述"
                    elif span > (2.0 if col != "spend" else 2.0):
                        note = f"区间较宽（跨度 {span:.2f}{'pp' if col!='spend' else '美元'}），证据强度有限"
                    else:
                        note = "事件数与区间宽度在可接受范围"
                    dim_rows.append({
                        "dimension": dim, "dimension_label": DIM_LABEL[dim], "subgroup": lev,
                        "comparison": label, "metric": mlabel, "unit": UNIT[mlabel],
                        "n_treat": int(len(dt)), "n_ctrl": int(len(dc)),
                        "events_treat": ev_t, "events_ctrl": ev_c,
                        "mean_treat": res["mean_treat"], "mean_ctrl": res["mean_ctrl"],
                        "ate": res["ate"], "ate_display": res["ate"] * 100 if col != "spend" else res["ate"],
                        "rel_lift": rel, "se": res["se"],
                        "ci_low": res["ci_low"], "ci_high": res["ci_high"],
                        "p_raw": res["p_raw"],
                        "test_method": "LPM + HC3" if col != "spend" else "Welch t",
                        "uncertainty_note": note,
                    })
        block = pd.DataFrame(dim_rows)
        block["p_adj_bh"] = bh_adjust(block["p_raw"].values)
        block["significant_bh"] = block["p_adj_bh"] < 0.05
        block["family"] = f"{dim}×3比较×3结局"
        rows.append(block)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(REPORTS / "phase4_subgroup_effects.csv", index=False, encoding="utf-8-sig")
    return out


# ---------- Module 3: joint interaction Wald tests ----------
def module3_interactions(dev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for dim in ALL_DIMS:
        ref = sorted(dev[dim].unique())[0] if dim != "history_quintile" else "Q1"
        if dim == "product_preference":
            ref = "Mens Only"
        elif dim == "recency_band":
            ref = "1-3月"
        elif dim == "is_29_99":
            ref = "其他消费客群"
        elif dim == "newbie":
            ref = "老客"
        elif dim == "channel":
            ref = "Web"
        elif dim == "zip_code":
            ref = "Suburban"
        for col, mlabel in METRICS:
            formula = (f'{col} ~ C(segment, Treatment("No E-Mail")) * '
                       f'C({dim}, Treatment("{ref}"))')
            fit = smf.ols(formula, data=dev).fit(cov_type="HC3")
            inter_terms = [p for p in fit.params.index if ":" in p]
            assert len(inter_terms) > 0, f"No interaction terms for {formula}"
            R = np.zeros((len(inter_terms), len(fit.params)))
            for i, term in enumerate(inter_terms):
                R[i, list(fit.params.index).index(term)] = 1.0
            ft = fit.f_test((R, np.zeros(len(inter_terms))))
            f_stat = float(np.asarray(ft.fvalue).ravel()[0])
            p_val = float(np.asarray(ft.pvalue).ravel()[0])
            df_num = int(ft.df_num)
            df_denom = int(ft.df_denom)
            rows.append({
                "dimension": dim, "dimension_label": DIM_LABEL[dim], "metric": mlabel,
                "reference_segment": "No E-Mail", "reference_subgroup": ref,
                "n_interaction_terms": len(inter_terms),
                "model": ("LPM + HC3" if col != "spend" else "OLS + HC3"),
                "F_stat": f_stat, "df_num": df_num, "df_denom": df_denom, "p_raw": p_val,
                "is_primary_rpu": bool(dim in PRIMARY_DIMS and mlabel == "RPU"),
                "family": "",
                "p_adj": np.nan, "method": "", "significant": False,
            })
    out = pd.DataFrame(rows)
    primary = out.is_primary_rpu
    out.loc[primary, "family"] = "主要检验族：3 项 RPU 交互联合检验"
    out.loc[primary, "p_adj"] = holm_adjust(out.loc[primary, "p_raw"].values)
    out.loc[primary, "method"] = "Holm"
    out.loc[~primary, "family"] = "探索性检验族：其余指标与非优先分群交互联合检验"
    out.loc[~primary, "p_adj"] = bh_adjust(out.loc[~primary, "p_raw"].values)
    out.loc[~primary, "method"] = "BH-FDR"
    out["significant"] = out["p_adj"] < 0.05
    out.to_csv(REPORTS / "phase4_interaction_tests.csv", index=False, encoding="utf-8-sig")
    summary = {
        "primary_holm_significant": int(out.loc[primary, "significant"].sum()),
        "primary_holm_total": int(primary.sum()),
        "exploratory_bh_significant": int(out.loc[~primary, "significant"].sum()),
        "exploratory_bh_total": int((~primary).sum()),
    }
    return out, summary


# ---------- Module 4: content-preference matching DID ----------
def module4_preference_matching(dev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    sub = dev[dev.segment.isin(["Mens E-Mail", "Womens E-Mail"]) &
              dev.product_preference.isin(["Mens Only", "Womens Only"])].copy()
    i_m = (sub.segment == "Mens E-Mail").astype(float).to_numpy()
    i_w = (sub.product_preference == "Womens Only").astype(float).to_numpy()
    X = sm.add_constant(np.column_stack([i_m, i_w, i_m * i_w]))
    # P0-1 fix: model is Y = b0 + b1*I_M + b2*I_W + b3*(I_M*I_W).
    # D_M = b1, D_W = b1 + b3  =>  DID = D_M - D_W = -b3 (NOT +b3).
    contrast = {"D_M (Mens Only: Mens-Womens)": np.array([0, 1, 0, 0.0]),
                "D_W (Womens Only: Mens-Womens)": np.array([0, 1, 0, 1.0]),
                "DID (D_M - D_W)": np.array([0, 0, 0, -1.0])}
    rows = []
    for col, mlabel in METRICS:
        fit = sm.OLS(sub[col].to_numpy(dtype=float), X).fit(cov_type="HC3")
        est_map = {}
        for qname, c in contrast.items():
            tt = fit.t_test(c)
            ci = np.asarray(tt.conf_int()).ravel()
            est = float(np.asarray(tt.effect).ravel()[0])
            est_map[qname] = est
            rows.append({
                "metric": mlabel, "unit": UNIT[mlabel], "quantity": qname,
                "estimate": est,
                "se": float(np.asarray(tt.sd).ravel()[0]),
                "ci_low": float(ci[0]), "ci_high": float(ci[1]),
                "p_raw": float(np.asarray(tt.pvalue).ravel()[0]),
                "n_mens_only": int((sub.product_preference == "Mens Only").sum()),
                "n_womens_only": int((sub.product_preference == "Womens Only").sum()),
                "model": "OLS + HC3" if col == "spend" else "LPM + HC3",
                "note": "随机实验交互效应线性对比，不涉及时间维度；非双重差分政策评估",
            })
        # Guard against sign regression: DID must equal D_M - D_W on every outcome.
        did_check = est_map["D_M (Mens Only: Mens-Womens)"] - est_map["D_W (Womens Only: Mens-Womens)"]
        assert abs(est_map["DID (D_M - D_W)"] - did_check) < 1e-10, \
            f"DID sign mismatch for {mlabel}: {est_map['DID (D_M - D_W)']} vs {did_check}"
    out = pd.DataFrame(rows)
    did_mask = out.quantity == "DID (D_M - D_W)"
    out["p_adj_holm"] = np.nan
    out.loc[did_mask, "p_adj_holm"] = holm_adjust(out.loc[did_mask, "p_raw"].values)
    out["significant_holm"] = np.where(did_mask, out["p_adj_holm"] < 0.05, np.nan)
    out.to_csv(REPORTS / "phase4_preference_matching.csv", index=False, encoding="utf-8-sig")
    # SQL cross-check on D_M / D_W (unpooled Wald/Welch)
    sql_pm = run_sql(sql_blocks()["PREFERENCE_MATCHING"]).set_index("subgroup")
    check = []
    for _, r in out.iterrows():
        if r.quantity.startswith("D_M") or r.quantity.startswith("D_W"):
            pref = "Mens Only" if "D_M" in r.quantity else "Womens Only"
            key = {"Visit": "ate_visit", "Conversion": "ate_conversion", "RPU": "ate_rpu"}[r.metric]
            check.append(abs(r.estimate - float(sql_pm.loc[pref, key])))
    return out, {"sql_python_max_abs_diff": float(max(check)), "check_pass": bool(max(check) < 1e-4)}


# ---------- Module 5: $29.99 special cohort ----------
def module5_special_2999(dev: pd.DataFrame, effects: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    e = effects[effects.dimension == "is_29_99"]
    for _, r in e.iterrows():
        irow = interactions[(interactions.dimension == "is_29_99") &
                            (interactions.metric == r.metric)].iloc[0]
        rows.append({
            "subgroup": r.subgroup, "comparison": r.comparison, "metric": r.metric,
            "unit": r.unit, "n_treat": r.n_treat, "n_ctrl": r.n_ctrl,
            "events_treat": r.events_treat, "events_ctrl": r.events_ctrl,
            "mean_ctrl": r.mean_ctrl, "mean_treat": r.mean_treat,
            "ate_display": r.ate_display, "ci_low": r.ci_low, "ci_high": r.ci_high,
            "p_raw": r.p_raw, "p_adj_bh_within_dim": r.p_adj_bh,
            "interaction_p_raw": irow.p_raw, "interaction_p_adj_bh": irow.p_adj,
            "exploratory_label": "探索性结论（EDA 后生成的研究假设）",
        })
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "phase4_special_2999.csv", index=False, encoding="utf-8-sig")
    return out


# ---------- Phase 4.1 Module 6: Logistic matching sensitivity (marginal probability scale) ----------
def module6_logistic_sensitivity() -> tuple[pd.DataFrame, dict]:
    """Logistic interaction sensitivity for preference matching.

    The saturated 2x2 logit model has interaction coefficient on the log-odds
    scale, which is NOT a probability-scale interaction. Report g-computation
    average marginal probability differences (D_M, D_W, DID) with delta-method
    HC3 standard errors instead.
    """
    dev, _ = load_dev()
    sub = dev[dev.segment.isin(["Mens E-Mail", "Womens E-Mail"]) &
              dev.product_preference.isin(["Mens Only", "Womens Only"])].copy()
    i_m = (sub.segment == "Mens E-Mail").astype(float).to_numpy()
    i_w = (sub.product_preference == "Womens Only").astype(float).to_numpy()
    X = sm.add_constant(np.column_stack([i_m, i_w, i_m * i_w]))
    base_X = np.column_stack([np.ones(len(sub)), np.zeros(len(sub)), i_w, np.zeros(len(sub))])  # I_M = 0
    alt_X = np.column_stack([np.ones(len(sub)), np.ones(len(sub)), i_w, i_w])                  # I_M = 1
    m_w0, m_w1 = (i_w == 0), (i_w == 1)
    qnames = ["D_M (Mens Only: Mens-Womens)", "D_W (Womens Only: Mens-Womens)", "DID (D_M - D_W)"]

    def g(beta: np.ndarray) -> np.ndarray:
        p0, p1 = expit(base_X @ beta), expit(alt_X @ beta)
        d_m = float(np.mean(p1[m_w0] - p0[m_w0]))
        d_w = float(np.mean(p1[m_w1] - p0[m_w1]))
        return np.array([d_m, d_w, d_m - d_w])

    rows = []
    for col, mlabel in [("visit", "Visit"), ("conversion", "Conversion")]:
        fit = sm.Logit(sub[col].to_numpy(dtype=float), X).fit(cov_type="HC3", disp=0)
        beta = np.asarray(fit.params, dtype=float)
        V = np.asarray(fit.cov_params())
        est = g(beta)
        h = 1e-6
        J = np.zeros((3, len(beta)))
        for j in range(len(beta)):
            e = np.zeros(len(beta))
            e[j] = h
            J[:, j] = (g(beta + e) - g(beta - e)) / (2 * h)
        se = np.sqrt(np.clip(np.diag(J @ V @ J.T), 0, None))
        p = 2 * stats.norm.sf(np.abs(est / se))
        for k, qn in enumerate(qnames):
            rows.append({
                "metric": mlabel, "quantity": qn,
                "estimate": est[k], "se": se[k],
                "ci_low": est[k] - 1.96 * se[k], "ci_high": est[k] + 1.96 * se[k],
                "p_raw": float(p[k]),
                "logodds_interaction_beta": float(beta[3]),
                "logodds_interaction_se": float(np.asarray(fit.bse).ravel()[3]),
                "logodds_interaction_p": float(np.asarray(fit.pvalues).ravel()[3]),
                "odds_ratio_interaction": float(np.exp(beta[3])),
                "model": "Logit + HC3 / g-computation 平均边际概率差 / Delta method",
                "note": "饱和 2×2 设计下边际概率差点估计与 LPM 一致属于模型尺度转换与实现正确性的数学必然，不作为两个独立模型共同证实结论的证据；Logit 交互系数是 log-odds 尺度，不可直接解释为概率尺度交互",
            })
    out = pd.DataFrame(rows)
    did_mask = out.quantity == "DID (D_M - D_W)"
    out["p_adj_holm"] = np.nan
    out.loc[did_mask, "p_adj_holm"] = holm_adjust(out.loc[did_mask, "p_raw"].values)
    lpm = pd.read_csv(REPORTS / "phase4_preference_matching.csv")
    lpm_did = lpm[(lpm.quantity == "DID (D_M - D_W)") & (lpm.metric.isin(["Visit", "Conversion"]))]
    max_diff = float(np.max(np.abs(out.loc[did_mask, "estimate"].to_numpy() - lpm_did["estimate"].to_numpy())))
    assert max_diff < 1e-9, f"Logit/LPM marginal DID mismatch: {max_diff}"
    out.to_csv(REPORTS / "phase4_1_logistic_sensitivity.csv", index=False, encoding="utf-8-sig")
    return out, {"lpm_logit_did_max_abs_diff": max_diff, "check_pass": True,
                 "interpretation": "饱和 2×2 下 Logit 边际概率差与 LPM 点估计一致是尺度转换与实现正确性的验证，不是独立模型相互印证"}


# ---------- Phase 4.1 Module 7: Q4 post-hoc sensitivity & stability ----------
def _content_contrast_fit(data: pd.DataFrame, qcol: str, levels: list[str], ref: str):
    """Saturated Mens/Womens x quantile OLS+HC3 model with explicit coefficient names."""
    d = data[data.segment.isin(["Mens E-Mail", "Womens E-Mail"])].copy()
    im = (d.segment == "Mens E-Mail").astype(float).to_numpy()
    # Full-rank encoding: I_Mens = Mens vs Womens in reference quantile;
    # G[l] = Womens quantile effect; Mx[l] = Mens-vs-Womens difference in quantile l.
    cols = {"const": np.ones(len(d)), "I_Mens": im}
    for l in [x for x in levels if x != ref]:
        g = (d[qcol] == l).astype(float).to_numpy()
        cols[f"G[{l}]"] = g
        cols[f"Mx[{l}]"] = im * g
    X = pd.DataFrame(cols)
    fit = sm.OLS(d.spend.to_numpy(dtype=float), X).fit(cov_type="HC3")
    return fit, list(X.columns)


def _contrast_vec(names: list[str], weights: dict[str, float]) -> np.ndarray:
    c = np.zeros(len(names))
    for k, v in weights.items():
        c[names.index(k)] = float(v)
    return c


def _contrast_result(fit, c: np.ndarray) -> dict:
    tt = fit.t_test(c)
    ci = np.asarray(tt.conf_int()).ravel()
    return {"estimate": float(np.asarray(tt.effect).ravel()[0]),
            "se": float(np.asarray(tt.sd).ravel()[0]),
            "ci_low": float(ci[0]), "ci_high": float(ci[1]),
            "p_raw": float(np.asarray(tt.pvalue).ravel()[0])}


def _d_and_l_contrasts(levels: list[str], ref: str, names: list[str]):
    """Return D_q (Mens-Womens RPU within q) and L_q (D_q - mean(other q)) contrasts."""
    def d_vec(q):
        w = {"I_Mens": 1.0}
        if q != ref:
            w[f"Mx[{q}]"] = 1.0
        return _contrast_vec(names, w)
    d_vecs = {q: d_vec(q) for q in levels}
    l_vecs = {}
    for q in levels:
        others = [x for x in levels if x != q]
        c = d_vecs[q].copy()
        for o in others:
            c -= d_vecs[o] / len(others)
        l_vecs[q] = c
    return d_vecs, l_vecs


def module7_q4_sensitivity(dev: pd.DataFrame, meta: dict) -> tuple[pd.DataFrame, dict]:
    """Post-hoc Q4 robustness (DEV only; explicitly not confirmatory)."""
    rows = []
    cuts = meta["quintile_cuts"]
    q4 = dev[dev.history_quintile == "Q4"].copy()
    qs = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    pos = dev.loc[dev.spend > 0, "spend"]
    cap_p98, cap_p95 = float(pos.quantile(0.98)), float(pos.quantile(0.95))

    def add(section, analysis, subgroup, metric, quantity, est, se=np.nan,
            ci_low=np.nan, ci_high=np.nan, p_raw=np.nan, p_adj=np.nan,
            method="", n=np.nan, note="", bootstrap_nonpositive_fraction=np.nan):
        rows.append({
            "section": section, "analysis": analysis, "subgroup": subgroup,
            "metric": metric, "quantity": quantity, "estimate": est, "se": se,
            "ci_low": ci_low, "ci_high": ci_high, "p_raw": p_raw, "p_adj": p_adj,
            "method": method, "n": n, "note": note,
            "bootstrap_nonpositive_fraction": bootstrap_nonpositive_fraction,
        })

    # 1) Q4 three-arm complete profile with true purchase event counts
    q4_profile = {}
    for seg in GROUPS:
        d = q4[q4.segment == seg]
        s = d.spend
        rec = {"n": int(len(d)), "visits": int(d.visit.sum()), "conversions": int(d.conversion.sum()),
               "visit_rate": float(d.visit.mean()), "conversion_rate": float(d.conversion.mean()),
               "total_spend": float(s.sum()), "rpu": float(s.mean()),
               "arppu": float(s[s > 0].mean()) if (s > 0).any() else np.nan,
               "history_mean": float(d.history.mean()), "history_median": float(d.history.median())}
        assert rec["conversions"] == int((s > 0).sum())
        q4_profile[seg] = rec
        for k, v in rec.items():
            add("q4_profile", "三组完整指标", seg, k, k, v, n=rec["n"],
                note="conversion 为真实购买人数，与 spend>0 一致" if k == "conversions" else "")

    # 2) Q4 pre-treatment covariate balance (max pairwise SMD + F-test p)
    num_vars = ["history", "recency", "mens", "womens", "newbie_num", "is_29_99_num"]
    q4["newbie_num"] = q4.newbie.eq("新客").astype(float)
    q4["is_29_99_num"] = q4.is_29_99.eq("29.99特殊客群").astype(float)
    cat_vars = {
        "channel": ["Web", "Phone", "Multichannel"],
        "zip_code": ["Suburban", "Urban", "Rural"],
        "product_preference": ["Mens Only", "Womens Only", "Both"],
        "history_segment": sorted(q4.history_segment.unique()),
    }
    balance_rows = []
    def _balance_row(label: str, v: str):
        if q4[v].nunique() < 2:
            return {"covariate": label, "max_abs_smd": 0.0, "f_stat": 0.0, "p_raw": 1.0}
        means = [q4.loc[q4.segment == s, v].mean() for s in GROUPS]
        vars_ = [q4.loc[q4.segment == s, v].var(ddof=1) for s in GROUPS]
        smds = [abs(means[i] - means[j]) / np.sqrt((vars_[i] + vars_[j]) / 2)
                if (vars_[i] + vars_[j]) > 0 else 0.0
                for i in range(3) for j in range(i + 1, 3)]
        ft = smf.ols(f"{v} ~ C(segment)", data=q4).fit()
        fv = float(ft.fvalue)
        fp = float(ft.f_pvalue)
        if not np.isfinite(fv):
            fv, fp = 0.0, 1.0
        return {"covariate": label, "max_abs_smd": float(max(smds)),
                "f_stat": fv, "p_raw": fp}

    for v in num_vars:
        balance_rows.append(_balance_row(v, v))
    for cv, levels in cat_vars.items():
        for li, l in enumerate(levels):
            v = f"ind_{cv}_{li}"
            q4[v] = q4[cv].eq(l).astype(float)
            balance_rows.append(_balance_row(f"{cv}={l}", v))
    for r in balance_rows:
        add("q4_balance", "组内实验前特征平衡", r["covariate"], "smd", "max_abs_smd",
            r["max_abs_smd"], se=r["f_stat"], p_raw=r["p_raw"], method="三组最大成对 SMD + 单因素 OLS F",
            n=len(q4), note="SMD>0.05 或 p<0.05 提示需关注")

    # 3) High-value purchase records distribution & contribution
    for seg in GROUPS:
        s = q4.loc[q4.segment == seg, "spend"].sort_values(ascending=False)
        total = float(s.sum())
        top = s.head(5).to_numpy(dtype=float)
        n_499 = int((s == 499).sum())
        for k, v in {"total_spend": total, "max_spend": float(s.iloc[0]) if len(s) else 0.0,
                     "top1_share": float(top[0] / total) if total else 0.0,
                     "top3_share": float(top[:3].sum() / total) if total else 0.0,
                     "top5_share": float(top.sum() / total) if total else 0.0,
                     "n_499": n_499, "share_499": float(s[s == 499].sum() / total) if total else 0.0,
                     "n_above_p95": int((s > cap_p95).sum()),
                     "share_above_p95": float(s[s > cap_p95].sum() / total) if total else 0.0,
                     "n_above_p98": int((s > cap_p98).sum()),
                     "share_above_p98": float(s[s > cap_p98].sum() / total) if total else 0.0}.items():
            add("q4_high_spend", "最高金额记录分布与贡献", seg, k, k, float(v), n=len(s),
                note=f"统一开发集正消费截尾阈值 P95={cap_p95:.2f} / P98={cap_p98:.2f}")

    # 4) Q4 Mens-Womens RPU difference: within-Q4 bootstrap (10,000)
    rng = np.random.default_rng(42)
    xm = q4.loc[q4.segment == "Mens E-Mail", "spend"].to_numpy(dtype=float)
    xw = q4.loc[q4.segment == "Womens E-Mail", "spend"].to_numpy(dtype=float)
    B = 10000
    bm = rng.choice(xm, size=(B, len(xm)), replace=True).mean(axis=1)
    bw = rng.choice(xw, size=(B, len(xw)), replace=True).mean(axis=1)
    bd = bm - bw
    point = float(xm.mean() - xw.mean())
    boot_se = float(bd.std(ddof=1))
    lo, hi = np.percentile(bd, [2.5, 97.5])
    nonpos_frac = float(np.mean(bd <= 0))
    add("q4_bootstrap", "Q4 邮件内容差异组内 Bootstrap", "Q4", "RPU", "D_Q4",
        point, se=boot_se, ci_low=float(lo), ci_high=float(hi),
        p_raw=np.nan,
        bootstrap_nonpositive_fraction=nonpos_frac,
        method="10,000 次有放回 Bootstrap / 百分位 95% CI / seed=42",
        n=len(xm) + len(xw),
        note=f"10,000 次 Bootstrap 重抽样中出现 {int((bd <= 0).sum())}/10000 次收入差异小于或等于 0；"
             "经验尾部比例单独保存为 bootstrap_nonpositive_fraction，不作为正式 p 值，"
             "正式统计检验使用 HC3 线性对比")

    # 5) Unified high-spend cap sensitivity across all quintiles & arms
    cap_summary = {}
    for scen, cap in [("original", np.inf), ("cap_pos_p98", cap_p98), ("cap_pos_p95", cap_p95)]:
        work = dev.copy()
        if np.isfinite(cap):
            work["spend"] = work.spend.clip(upper=cap)
        n_cap_dev = int((dev.spend > cap).sum()) if np.isfinite(cap) else 0
        n_cap_q4 = int((q4.spend > cap).sum()) if np.isfinite(cap) else 0
        fit, names = _content_contrast_fit(work, "history_quintile", qs, "Q1")
        d_vecs, l_vecs = _d_and_l_contrasts(qs, "Q1", names)
        d_q4 = _contrast_result(fit, d_vecs["Q4"])
        l_q4 = _contrast_result(fit, l_vecs["Q4"])
        inter_terms = [n for n in names if n.startswith("Mx[")]
        R = np.array([_contrast_vec(names, {t: 1.0}) for t in inter_terms])
        ft = fit.f_test((R, np.zeros(len(inter_terms))))
        cap_summary[scen] = {"threshold": None if not np.isfinite(cap) else cap,
                             "n_capped": n_cap_dev, "n_capped_dev_all": n_cap_dev,
                             "n_capped_q4": n_cap_q4,
                             "d_q4": d_q4, "l_q4": l_q4,
                             "joint_p": float(np.asarray(ft.pvalue).ravel()[0])}
        cap_note = f"全开发集截尾 {n_cap_dev} 条，其中 Q4 内部 {n_cap_q4} 条"
        add("cap_sensitivity", "统一高金额截尾敏感性", "Q4", "RPU", "D_Q4",
            d_q4["estimate"], se=d_q4["se"], ci_low=d_q4["ci_low"], ci_high=d_q4["ci_high"],
            p_raw=d_q4["p_raw"], method=f"{scen} (统一阈值={cap:.2f})" if np.isfinite(cap) else scen,
            n=len(q4), note=cap_note)
        add("cap_sensitivity", "统一高金额截尾敏感性", "Q4 vs 其余四组", "RPU", "L_Q4",
            l_q4["estimate"], se=l_q4["se"], ci_low=l_q4["ci_low"], ci_high=l_q4["ci_high"],
            p_raw=l_q4["p_raw"], method=f"{scen} / OLS+HC3 线性对比" if np.isfinite(cap) else "original / OLS+HC3 线性对比",
            n=len(dev), note=f"内容×分位联合检验 p={cap_summary[scen]['joint_p']:.4g}；{cap_note}")
        add("cap_sensitivity", "截尾记录数拆分", "Q4", "count", "n_capped_dev_all", n_cap_dev,
            method=f"{scen} 统一阈值", n=len(dev), note="开发集全部受截尾影响记录数")
        add("cap_sensitivity", "截尾记录数拆分", "Q4", "count", "n_capped_q4", n_cap_q4,
            method=f"{scen} 统一阈值", n=len(q4), note="其中属于 Q4 的受截尾影响记录数")

    # 6) Q4 vs other four quintiles: D_q and L_q with Holm (5 post-hoc contrasts)
    fit5, names5 = _content_contrast_fit(dev, "history_quintile", qs, "Q1")
    d5, l5 = _d_and_l_contrasts(qs, "Q1", names5)
    dq_rows = {q: _contrast_result(fit5, d5[q]) for q in qs}
    lq_rows = {q: _contrast_result(fit5, l5[q]) for q in qs}
    lq_holm = holm_adjust([lq_rows[q]["p_raw"] for q in qs])
    for i, q in enumerate(qs):
        add("q4_vs_others", "五分位组内邮件差异 D_q", q, "RPU", "D_q",
            dq_rows[q]["estimate"], se=dq_rows[q]["se"], ci_low=dq_rows[q]["ci_low"],
            ci_high=dq_rows[q]["ci_high"], p_raw=dq_rows[q]["p_raw"],
            method="OLS+HC3 线性对比 (Mens-Womens)", n=int((dev.history_quintile == q).sum()))
        add("q4_vs_others", "本组 vs 其余四组等权差异 L_q", q, "RPU", "L_q",
            lq_rows[q]["estimate"], se=lq_rows[q]["se"], ci_low=lq_rows[q]["ci_low"],
            ci_high=lq_rows[q]["ci_high"], p_raw=lq_rows[q]["p_raw"], p_adj=float(lq_holm[i]),
            method="OLS+HC3 线性对比 / 5 项 Holm", n=len(dev),
            note="事后探索比较；校正不能完全消除事后选择偏差，不可据此直接配置预算")

    # 7) Stability across grouping schemes: quartiles, quintiles, continuous history
    ordered = np.sort(dev.history.to_numpy(dtype=float))
    qcuts = [float(ordered[int(p * len(ordered)) - 1]) for p in (0.25, 0.5, 0.75)]
    dev_q = dev.copy()
    dev_q["history_quartile"] = pd.cut(dev.history, [-np.inf] + qcuts + [np.inf],
                                       labels=["Q1", "Q2", "Q3", "Q4"], right=True).astype(str)
    q4_levs = ["Q1", "Q2", "Q3", "Q4"]
    fit4, names4 = _content_contrast_fit(dev_q, "history_quartile", q4_levs, "Q1")
    d4, l4 = _d_and_l_contrasts(q4_levs, "Q1", names4)
    l4_holm = holm_adjust([_contrast_result(fit4, l4[q])["p_raw"] for q in q4_levs])
    inter4 = [n for n in names4 if n.startswith("Mx[")]
    R4 = np.array([_contrast_vec(names4, {t: 1.0}) for t in inter4])
    ft4 = fit4.f_test((R4, np.zeros(len(inter4))))
    for i, q in enumerate(q4_levs):
        dr = _contrast_result(fit4, d4[q])
        lr = _contrast_result(fit4, l4[q])
        add("grouping_stability", "四分位分组", q, "RPU", "D_q",
            dr["estimate"], se=dr["se"], ci_low=dr["ci_low"], ci_high=dr["ci_high"],
            p_raw=dr["p_raw"], method="四分位 OLS+HC3", n=int((dev_q.history_quartile == q).sum()),
            note=f"四分位切点={qcuts}")
        add("grouping_stability", "四分位分组", q, "RPU", "L_q",
            lr["estimate"], se=lr["se"], ci_low=lr["ci_low"], ci_high=lr["ci_high"],
            p_raw=lr["p_raw"], p_adj=float(l4_holm[i]), method="四分位 OLS+HC3 / 4 项 Holm",
            n=len(dev), note=f"内容×四分位联合检验 p={float(np.asarray(ft4.pvalue).ravel()[0]):.4g}")
    for i, q in enumerate(qs):
        dr = dq_rows[q]
        lr = lq_rows[q]
        add("grouping_stability", "五分位分组", q, "RPU", "D_q",
            dr["estimate"], se=dr["se"], ci_low=dr["ci_low"], ci_high=dr["ci_high"],
            p_raw=dr["p_raw"], method="五分位 OLS+HC3", n=int((dev.history_quintile == q).sum()),
            note=f"五分位切点={list(cuts.values())}")
        add("grouping_stability", "五分位分组", q, "RPU", "L_q",
            lr["estimate"], se=lr["se"], ci_low=lr["ci_low"], ci_high=lr["ci_high"],
            p_raw=lr["p_raw"], p_adj=float(lq_holm[i]), method="五分位 OLS+HC3 / 5 项 Holm", n=len(dev))
    for label, hvals in [("连续 history（标准化）", (dev.history - dev.history.mean()) / dev.history.std()),
                         ("连续 log1p(history)（标准化）",
                          (np.log1p(dev.history) - np.log1p(dev.history).mean()) / np.log1p(dev.history).std())]:
        d = dev[dev.segment.isin(["Mens E-Mail", "Womens E-Mail"])].copy()
        im = (d.segment == "Mens E-Mail").astype(float).to_numpy()
        hv = np.asarray(hvals)[d.index].astype(float)
        Xc = pd.DataFrame({"const": np.ones(len(d)), "I_Mens": im, "h": hv, "I_Mens_x_h": im * hv})
        fc = sm.OLS(d.spend.to_numpy(dtype=float), Xc).fit(cov_type="HC3")
        tt = fc.t_test(_contrast_vec(list(Xc.columns), {"I_Mens_x_h": 1.0}))
        ci = np.asarray(tt.conf_int()).ravel()
        add("grouping_stability", label, "全开发集", "RPU", "Mens-Womens 交互斜率/单位SD",
            float(np.asarray(tt.effect).ravel()[0]), se=float(np.asarray(tt.sd).ravel()[0]),
            ci_low=float(ci[0]), ci_high=float(ci[1]),
            p_raw=float(np.asarray(tt.pvalue).ravel()[0]),
            method="OLS+HC3 连续交互（共享基线，不挑选分界点）", n=len(d),
            note="表示 history 每增加 1 个标准差，Mens-Womens RPU 差异的变化")

    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "phase4_1_q4_sensitivity.csv", index=False, encoding="utf-8-sig")
    result = {
        "q4_profile": q4_profile, "quintile_cuts": cuts,
        "quartile_cuts": qcuts, "cap_thresholds": {"p95": cap_p95, "p98": cap_p98},
        "balance_max_smd": float(max(r["max_abs_smd"] for r in balance_rows)),
        "balance_min_p": float(min(r["p_raw"] for r in balance_rows)),
        "balance_n_smd_gt_005": int(sum(r["max_abs_smd"] > 0.05 for r in balance_rows)),
        "balance_n_p_lt_005": int(sum(r["p_raw"] < 0.05 for r in balance_rows)),
        "bootstrap": {"point": point, "se": boot_se, "ci_low": float(lo), "ci_high": float(hi),
                      "empirical_share_le_0": float(np.mean(bd <= 0)), "B": B},
        "cap_summary": cap_summary,
        "d_q": dq_rows, "l_q": lq_rows, "l_q_holm": {q: float(lq_holm[i]) for i, q in enumerate(qs)},
    }
    return out, result


# ---------- Figures Fig12-Fig17 ----------
def make_fig12(profiles: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16.8, 8.2))
    for ax, dim in zip(axes.ravel(), ALL_DIMS):
        sub = profiles[profiles.dimension == dim]
        lv = sorted(sub.subgroup.unique(), key=lambda x: (x not in ["Q1", "Q2", "Q3", "Q4", "Q5"]))
        if dim == "history_quintile":
            lv = ["Q1", "Q2", "Q3", "Q4", "Q5"]
        elif dim == "recency_band":
            lv = ["1-3月", "4-6月", "7-9月", "10-12月"]
        elif dim == "product_preference":
            lv = ["Mens Only", "Womens Only", "Both"]
        elif dim == "is_29_99":
            lv = ["29.99特殊客群", "其他消费客群"]
        elif dim == "newbie":
            lv = ["新客", "老客"]
        elif dim == "channel":
            lv = ["Web", "Phone", "Multichannel"]
        else:
            lv = ["Suburban", "Urban", "Rural"]
        xs = np.arange(len(lv))
        w = 0.26
        for j, seg in enumerate(GROUPS):
            vals = [int(sub[(sub.subgroup == l) & (sub.segment == seg)].n.iloc[0]) for l in lv]
            conv = [int(sub[(sub.subgroup == l) & (sub.segment == seg)].conversions.iloc[0]) for l in lv]
            pos = xs + (j - 1) * w
            ax.bar(pos, vals, width=w, color=COLORS[j], label=seg, alpha=0.9)
            for p, v, c in zip(pos, vals, conv):
                ax.text(p, v + max(vals) * 0.02, f"购{c}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(xs, lv, fontsize=8, rotation=20 if dim == "is_29_99" else 0)
        ax.set_title(f"Fig12-{DIM_LABEL[dim]}（柱=样本量，标注=购买人数）", fontsize=9)
        ax.set_ylabel("客户数")
        ax.set_ylim(0, max(sub.n) * 1.28)
    axes.ravel()[-1].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Fig12 各分群 × 三组随机实验的样本量与购买事件分布（开发集 n=51,200，463 次购买）",
                 fontsize=13, y=1.02)
    save_fig(fig, "fig12_subgroup_sample_events")


def make_fig13(effects: pd.DataFrame) -> None:
    sub = effects[(effects.dimension == "product_preference") & (effects.metric == "RPU")]
    levels = ["Mens Only", "Womens Only", "Both"]
    comps = ["Mens-Control", "Womens-Control", "Mens-Womens"]
    mat = np.zeros((3, 3))
    txt = []
    for i, lv in enumerate(levels):
        for j, comp in enumerate(comps):
            r = sub[(sub.subgroup == lv) & (sub.comparison == comp)].iloc[0]
            mat[i, j] = r.ate_display
            txt.append(f"{r.ate_display:+.3f}\n[{r.ci_low:+.3f},{r.ci_high:+.3f}]\nBH p={r.p_adj_bh:.3g}")
    txt = np.array(txt).reshape(3, 3)
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    vmax = float(np.max(np.abs(mat))) * 1.15
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(3), comps, fontsize=10)
    ax.set_yticks(range(3), levels, fontsize=10)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, txt[i, j], ha="center", va="center", fontsize=8.5,
                    color="white" if abs(mat[i, j]) > vmax * 0.55 else "#111111")
    ax.set_xlabel("处理组比较（ΔRPU，美元）")
    ax.set_ylabel("历史商品偏好")
    ax.set_title("Fig13 商品偏好 × 邮件内容增量效果矩阵\n"
                 "（格内：点估计 / 单项 95% CI / 分群内 BH-FDR P；不确定性展示，不据此直接贴最优策略标签）",
                 fontsize=11, pad=12)
    fig.colorbar(im, ax=ax, label="ΔRPU ($)", shrink=0.85)
    save_fig(fig, "fig13_preference_uplift_matrix")


def make_fig14(effects: pd.DataFrame, profiles: pd.DataFrame) -> None:
    sub = effects[(effects.dimension == "history_quintile") & (effects.metric == "Conversion")]
    prof = profiles[(profiles.dimension == "history_quintile") & (profiles.segment == "No E-Mail")]
    levels = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    xs = np.arange(5)
    base = [float(prof[prof.subgroup == q].conversion_rate.iloc[0]) * 100 for q in levels]
    total_n = [int(profiles[(profiles.dimension == "history_quintile") &
                            (profiles.subgroup == q)].n.sum()) for q in levels]
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 7.2), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.45], "hspace": 0.12})
    axes[0].bar(xs, base, width=0.55, color=COLORS[0], alpha=0.9)
    for i, v in enumerate(base):
        axes[0].text(i, v + 0.03, f"{v:.3f}%", ha="center", fontsize=9)
    axes[0].set_ylabel("对照组自然购买率 (%)")
    axes[0].set_ylim(0, max(base) * 1.35)
    axes[0].set_title("Fig14-A 自然购买倾向（无营销）", fontsize=10)

    w = 0.32
    for k, (comp, color) in enumerate([("Mens-Control", COLORS[1]), ("Womens-Control", COLORS[2])]):
        vals = [sub[(sub.subgroup == q) & (sub.comparison == comp)].iloc[0].ate_display for q in levels]
        lo = [sub[(sub.subgroup == q) & (sub.comparison == comp)].iloc[0].ci_low * 100 for q in levels]
        hi = [sub[(sub.subgroup == q) & (sub.comparison == comp)].iloc[0].ci_high * 100 for q in levels]
        pos = xs + (k - 0.5) * w
        axes[1].bar(pos, vals, width=w, color=color, alpha=0.9, label=comp)
        axes[1].errorbar(pos, vals, yerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)],
                         fmt="none", ecolor="#222222", capsize=3, linewidth=1.1)
        for p, v, h, l in zip(pos, vals, hi, lo):
            axes[1].text(p, (h if v >= 0 else l) + (0.05 if v >= 0 else -0.12),
                         f"{v:+.2f}", ha="center", fontsize=7.5)
    axes[1].axhline(0, color="#444444", linewidth=0.9)
    axes[1].set_ylabel("营销增量转化率 (pp)")
    axes[1].set_ylim(-1.0, 1.9)
    axes[1].legend(fontsize=9, loc="upper right")
    axes[1].set_title("Fig14-B 营销增量转化率（单项 95% CI）", fontsize=10)
    axes[1].set_xticks(xs, [f"{q}\n(n={n:,})" for q, n in zip(levels, total_n)], fontsize=9)
    axes[1].set_xlabel("历史消费五分位组（开发集顺序统计量切点；n 为该分位组总样本量）")
    fig.suptitle("Fig14 历史消费分层：自然购买率与营销增量转化率对照（两面板同轴单位独立）",
                 fontsize=12, y=1.01)
    save_fig(fig, "fig14_history_natural_vs_incremental")


def make_fig15(effects: pd.DataFrame) -> None:
    sub = effects[(effects.dimension == "recency_band") & (effects.metric == "RPU")]
    levels = ["1-3月", "4-6月", "7-9月", "10-12月"]
    comps = ["Mens-Control", "Womens-Control", "Mens-Womens"]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.6), sharey=True)
    for ax, comp in zip(axes, comps):
        rows = [sub[(sub.subgroup == l) & (sub.comparison == comp)].iloc[0] for l in levels]
        ys = np.arange(len(levels))[::-1]
        vals = [r.ate_display for r in rows]
        lo = [r.ci_low for r in rows]
        hi = [r.ci_high for r in rows]
        ax.errorbar(vals, ys, xerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)],
                    fmt="o", color=COLORS[0], ecolor="#555555", capsize=3, markersize=7)
        ax.axvline(0, color=COLORS[3], linestyle="--", linewidth=1.2)
        for y, r in zip(ys, rows):
            ax.text(r.ci_high + 0.08, y + 0.08, f"BH p={r.p_adj_bh:.2g}", fontsize=7.8, ha="left")
        ax.set_yticks(ys, [f"{l}\n(购 {r.events_treat}/{r.events_ctrl})" for l, r in zip(levels, rows)], fontsize=8.5)
        ax.set_title(f"Fig15-{comp}（ΔRPU 美元，单项 95% CI）", fontsize=10, pad=10)
        ax.set_xlabel("绝对处理效应 ΔRPU ($)")
        ax.set_ylim(-0.6, 3.65)
        ax.set_xlim(min(lo) - 0.35, max(hi) + 1.25)
    fig.suptitle("Fig15 购买间隔与营销响应异质性森林图（开发集；点估计与区间并列，不直接判定最优分群）",
                 fontsize=12.5, y=1.03)
    save_fig(fig, "fig15_recency_heterogeneity_forest")


def make_fig16(special: pd.DataFrame, profiles: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))
    prof = profiles[profiles.dimension == "is_29_99"]
    xs = np.arange(2)
    w = 0.26
    for j, seg in enumerate(GROUPS):
        vals = [float(prof[(prof.subgroup == lev) & (prof.segment == seg)].conversion_rate.iloc[0]) * 100
                for lev in ["29.99特殊客群", "其他消费客群"]]
        axes[0].bar(xs + (j - 1) * w, vals, width=w, color=COLORS[j], label=seg)
        for p, v in zip(xs + (j - 1) * w, vals):
            axes[0].text(p, v + 0.02, f"{v:.3f}%", ha="center", fontsize=8)
    axes[0].set_xticks(xs, ["29.99 特殊客群", "其他消费客群"], fontsize=10)
    axes[0].set_ylabel("购买转化率 (%)")
    axes[0].set_ylim(0, 1.75)
    axes[0].set_title("Fig16-A 两组客群的三组购买转化率（开发集）", fontsize=10)
    axes[0].legend(fontsize=8)
    sub = special[special.metric == "RPU"]
    for j, comp in enumerate(["Mens-Control", "Womens-Control", "Mens-Womens"]):
        vals = [sub[(sub.subgroup == lev) & (sub.comparison == comp)].ate_display.iloc[0]
                for lev in ["29.99特殊客群", "其他消费客群"]]
        lo = [sub[(sub.subgroup == lev) & (sub.comparison == comp)].ci_low.iloc[0]
              for lev in ["29.99特殊客群", "其他消费客群"]]
        hi = [sub[(sub.subgroup == lev) & (sub.comparison == comp)].ci_high.iloc[0]
              for lev in ["29.99特殊客群", "其他消费客群"]]
        pos = xs + (j - 1) * w
        axes[1].bar(pos, vals, width=w, color=COLORS[j], label=comp)
        axes[1].errorbar(pos, vals, yerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)],
                         fmt="none", ecolor="#222222", capsize=3, linewidth=1.1)
        for p, v in zip(pos, vals):
            axes[1].text(p, (hi[list(pos).index(p)] if v >= 0 else lo[list(pos).index(p)]) + (0.08 if v >= 0 else -0.14),
                         f"{v:+.3f}", ha="center", fontsize=8)
    axes[1].axhline(0, color="#444444", linewidth=0.9)
    axes[1].set_xticks(xs, ["29.99 特殊客群", "其他消费客群"], fontsize=10)
    axes[1].set_ylabel("ΔRPU ($) 与单项 95% CI")
    axes[1].set_title("Fig16-B 增量收入对照（探索性结论）", fontsize=10)
    axes[1].legend(fontsize=8)
    fig.suptitle("Fig16 $29.99 特殊聚集客群专项效果对比（EDA 后假设，探索性；非确定性策略依据）",
                 fontsize=12.5, y=1.03)
    save_fig(fig, "fig16_special_2999_comparison")


def make_fig17(interactions: pd.DataFrame) -> None:
    d = interactions.copy()
    d["label"] = [f"{r.dimension_label} × {r.metric}" + (" [主]" if r.is_primary_rpu else "")
                  for r in d.itertuples()]
    d = d.sort_values("p_adj")
    ys = np.arange(len(d))[::-1]
    colors = [COLORS[3] if (r.significant and r.is_primary_rpu) else
              COLORS[2] if r.significant else "#9AA5B1" for r in d.itertuples()]
    fig, ax = plt.subplots(figsize=(10.6, 8.6))
    ax.barh(ys, -np.log10(np.clip(d.p_adj.values, 1e-12, 1)), color=colors, height=0.68)
    ax.axvline(-np.log10(0.05), color=COLORS[4], linestyle="--", linewidth=1.3, label="校正后 p=0.05")
    for y, r in zip(ys, d.itertuples()):
        ax.text(-np.log10(max(r.p_adj, 1e-12)) + 0.06, y,
                f"{r.p_adj:.3g} ({r.method})" + (" *" if r.significant else ""), va="center", fontsize=8)
    ax.set_yticks(ys, d.label, fontsize=8.5)
    ax.set_xlabel("−log10(多重校正后 P 值)")
    ax.set_xlim(0, float(-np.log10(np.clip(d.p_adj.min(), 1e-12, 1))) + 3.2)
    ax.set_title("Fig17 各分群维度交互效应联合 Wald 检验汇总\n"
                 "（主要 RPU 三维 Holm；其余探索性 BH-FDR；* 表示校正后 p<0.05）", fontsize=11, pad=12)
    ax.legend(fontsize=8.5, loc="lower right")
    save_fig(fig, "fig17_interaction_tests_summary")


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    dev, meta = load_dev()
    print(f"Dev split verified: n={len(dev)}, conversions={int(dev.conversion.sum())}, "
          f"quintile cuts={meta['quintile_cuts']}")

    profiles, recon = module1_profiles(dev, meta["dims"])
    print("Subgroup profiles SQL reconciliation:", recon)
    effects = module2_effects(dev, meta["dims"])
    print("Subgroup ATE rows:", len(effects))
    interactions, inter_sum = module3_interactions(dev)
    print("Interaction tests:", inter_sum)
    matching, match_recon = module4_preference_matching(dev)
    print("Preference matching SQL check:", match_recon)
    special = module5_special_2999(dev, effects, interactions)
    print("Special 29.99 rows:", len(special))
    logistic, logit_recon = module6_logistic_sensitivity()
    print("Logistic marginal-effect sensitivity check:", logit_recon)
    q4_sens, q4_summary = module7_q4_sensitivity(dev, meta)
    print("Q4 sensitivity rows:", len(q4_sens),
          "| D_Q4 - mean(other4) =", round(q4_summary["l_q"]["Q4"]["estimate"], 6),
          "| HC3 SE =", round(q4_summary["l_q"]["Q4"]["se"], 6))

    make_fig12(profiles)
    make_fig13(effects)
    make_fig14(effects, profiles)
    make_fig15(effects)
    make_fig16(special, profiles)
    make_fig17(interactions)

    summary = {
        "phase": "Phase 4 + Phase 4.1 Heterogeneous Treatment Effects (DEV set only)",
        "metadata": meta,
        "profiles_reconciliation": recon,
        "n_subgroup_profiles": len(profiles),
        "n_subgroup_effects": len(effects),
        "interaction_summary": inter_sum,
        "interaction_tests": interactions.to_dict("records"),
        "preference_matching": matching.to_dict("records"),
        "preference_matching_reconciliation": match_recon,
        "special_2999": special.to_dict("records"),
        "phase4_1_logistic_reconciliation": logit_recon,
        "phase4_1_logistic_sensitivity": logistic.to_dict("records"),
        "phase4_1_q4_sensitivity": q4_summary,
        "figures": ["fig12_subgroup_sample_events", "fig13_preference_uplift_matrix",
                    "fig14_history_natural_vs_incremental", "fig15_recency_heterogeneity_forest",
                    "fig16_special_2999_comparison", "fig17_interaction_tests_summary"],
        "discipline": "Dev-only exploration; test set 12,800 untouched; no uplift model / strategy ranking / ROI",
    }
    (REPORTS / "phase4_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print("Phase 4 outputs written.")


if __name__ == "__main__":
    main()
