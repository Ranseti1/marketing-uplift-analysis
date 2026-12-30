"""Phase 5B uplift ranking metrics and IPW/DR multi-arm policy value evaluation.

All calculations use locked dev-set OOF predictions only; test set untouched.
Binary uplift metrics (Uplift/Qini/AUUC) arecomputed on T in {0, t_hi} subsets
to avoid feeding three arms into binary-only functions.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_models import _fact_metrics
from features import ROOT, load_dev_frame

warnings.filterwarnings("ignore", category=FutureWarning)
REPORTS = ROOT / "reports"
E_PROB = 1.0 / 3.0  # known randomized assignment probability
DR_MAIN_MODEL = "M4-P_A_spend"
DR_SENS_MODEL = "M7-A_TwoPart"
CONV_MODEL = "M3_LogitInteract_A_conversion"
STRATEGIES = [f"P{i}" for i in range(7)]


# ---------- Binary Uplift / Qini / AUUC ----------

def binary_uplift_metrics(y: np.ndarray, t: np.ndarray, tau: np.ndarray,
                          t_hi: int, t_lo: int = 0, top_pcts=(20, 50)) -> tuple[dict, pd.DataFrame]:
    """Uplift(k)=(mean_hi(k)-mean_lo(k))*k; Qini(k)=Uplift(k)-ATE*k; AUUC=mean(Qini)/N."""
    mask = (t == t_lo) | (t == t_hi)
    y, t, tau = np.asarray(y, float)[mask], np.asarray(t, int)[mask], np.asarray(tau, float)[mask]
    order = np.argsort(-tau, kind="mergesort")
    y, t = y[order], t[order]
    n = len(y)
    hi = (t == t_hi).astype(float)
    lo = (t == t_lo).astype(float)
    ch, cl = np.cumsum(y * hi), np.cumsum(y * lo)
    nh, nl = np.cumsum(hi), np.cumsum(lo)
    k = np.arange(1, n + 1, dtype=float)
    valid = (nh > 0) & (nl > 0)
    uplift = np.full(n, np.nan)
    uplift[valid] = (ch[valid] / nh[valid] - cl[valid] / nl[valid]) * k[valid]
    ate = float(y[hi == 1].mean() - y[lo == 1].mean())
    qini = uplift - ate * k
    auuc = float(np.nanmean(qini[valid])) / n  # random baseline == 0
    rec = {
        "ate": ate, "auuc": auuc, "n": int(n),
        "n_hi": int(hi.sum()), "n_lo": int(lo.sum()),
        "uplift_full": float(uplift[-1]) if np.isfinite(uplift[-1]) else np.nan,
        "qini_full": float(qini[-1]) if np.isfinite(qini[-1]) else np.nan,
    }
    for p in top_pcts:
        kk = int(round(n * p / 100.0))
        sub = slice(0, kk)
        a = y[sub][t[sub] == t_hi]
        c = y[sub][t[sub] == t_lo]
        act = float(a.mean() - c.mean())
        se = float(np.sqrt(a.var(ddof=1) / len(a) + c.var(ddof=1) / len(c)))
        rec[f"top{p}_actual_uplift"] = act
        rec[f"top{p}_ci_low"] = act - 1.96 * se
        rec[f"top{p}_ci_high"] = act + 1.96 * se
        rec[f"top{p}_events_hi"] = int(np.sum(a > 0))
        rec[f"top{p}_events_lo"] = int(np.sum(c > 0))
        rec[f"top{p}_uplift_norm"] = float(uplift[kk - 1]) / kk if np.isfinite(uplift[kk - 1]) else np.nan
        rec[f"top{p}_qini_norm"] = float(qini[kk - 1]) / kk if np.isfinite(qini[kk - 1]) else np.nan
    curve = pd.DataFrame({
        "fraction": k / n, "uplift": uplift, "qini": qini,
        "random_baseline": 0.0, "ate": ate,
    })
    curve = curve.iloc[::max(1, n // 100)].copy()  # ~100 points per curve
    return rec, curve


# ---------- Policy definitions (fixed before evaluation) ----------

def build_strategy_actions(dev: pd.DataFrame, mu_spend: np.ndarray,
                           mu_conv: np.ndarray, model_name: str) -> dict[str, np.ndarray]:
    """P0..P6 deterministic actions in {0,1,2}; Both -> Mens (fixed rule for P3)."""
    n = len(dev)
    p0 = np.zeros(n, dtype=int)
    p1 = np.ones(n, dtype=int)
    p2 = np.full(n, 2, dtype=int)
    mens_only = (dev.mens.to_numpy() == 1) & (dev.womens.to_numpy() == 0)
    womens_only = (dev.mens.to_numpy() == 0) & (dev.womens.to_numpy() == 1)
    p3 = np.where(mens_only, 1, np.where(womens_only, 2, 1)).astype(int)  # Both -> 1
    # P4: argmax predicted post-marketing purchase probability
    p4 = np.where(mu_conv[:, 1] >= mu_conv[:, 2], 1, 2).astype(int)
    # P5: choose email content by predicted spend uplift (must send one)
    p5 = np.where(mu_spend[:, 1] - mu_spend[:, 0] >= mu_spend[:, 2] - mu_spend[:, 0], 1, 2).astype(int)
    # P6: dynamic three-arm choice including no send
    tau_m = mu_spend[:, 1] - mu_spend[:, 0]
    tau_w = mu_spend[:, 2] - mu_spend[:, 0]
    best = np.where(tau_m >= tau_w, 1, 2)
    p6 = np.where(np.maximum(tau_m, tau_w) > 0, best, 0).astype(int)
    for name, a in [("P0", p0), ("P1", p1), ("P2", p2), ("P3", p3),
                    ("P4", p4), ("P5", p5), ("P6", p6)]:
        assert set(np.unique(a)).issubset({0, 1, 2})
    return {"P0": p0, "P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "P6": p6}


def policy_value_components(t: np.ndarray, y: np.ndarray, mu_eval: np.ndarray,
                            pi: np.ndarray, e: float = E_PROB) -> dict:
    """Per-sample IPW and DR influence values for a deterministic policy."""
    idx = np.arange(len(t))
    mu_pi = mu_eval[idx, pi]
    mu_t = mu_eval[idx, t]
    matched = (t == pi).astype(float)
    ipw_i = matched * y / e
    dr_i = mu_pi + matched * (y - mu_t) / e
    return {
        "v_ipw": float(np.mean(ipw_i)), "v_dr": float(np.mean(dr_i)),
        "ipw_i": ipw_i, "dr_i": dr_i,
        "n_matched": int(matched.sum()),
        "n_matched_conversions": int(np.sum((matched == 1) & (y > 0))),
        "matched_spend_sum": float(np.sum(matched * y)),
        "shares": {int(a): float(np.mean(pi == a)) for a in (0, 1, 2)},
    }


def paired_diff(dr_a: np.ndarray, dr_b: np.ndarray) -> dict:
    d = dr_a - dr_b
    se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
    mean = float(np.mean(d))
    return {"diff": mean, "se": se, "ci_low": mean - 1.96 * se,
            "ci_high": mean + 1.96 * se}


def evaluate_all(oof: pd.DataFrame, dev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return uplift metrics, uplift curves, and policy value table."""
    t_all = dev.t.to_numpy(dtype=int)
    y_spend = dev.spend.to_numpy(dtype=float)
    y_visit = dev.visit.to_numpy(dtype=float)
    y_conv = dev.conversion.to_numpy(dtype=float)
    dev_by_id = dev.set_index("row_id")

    # Stage-1 conversion OOF (shared for P4 across all spend models)
    base = pd.read_parquet(REPORTS / "phase5a_oof_predictions.parquet")
    c1 = base[base.model_name == CONV_MODEL].set_index("row_id").loc[dev.row_id.to_numpy()]
    mu_conv = c1[["mu_control", "mu_mens", "mu_womens"]].to_numpy(dtype=float)

    spend_models = sorted(oof.loc[oof.target == "spend", "model_name"].unique())
    aux_models = sorted(oof.loc[oof.target != "spend", "model_name"].unique())
    uplift_rows, curve_rows, policy_rows = [], [], []

    # Fact metrics for all 5B models
    fact_rows = []
    for (name, target), g in oof.groupby(["model_name", "target"], sort=False):
        g = g.set_index("row_id").loc[dev.row_id.to_numpy()].reset_index()
        t = g.actual_treatment.to_numpy()
        mu_act = np.where(t == 0, g.mu_control.to_numpy(),
                          np.where(t == 1, g.mu_mens.to_numpy(), g.mu_womens.to_numpy()))
        rec = {"model_name": name, "feature_version": g.feature_version.iloc[0],
               "target": target, "model_family": name.split("_")[0],
               **_fact_metrics(g.actual_outcome.to_numpy(), mu_act,
                               "binary" if target != "spend" else "continuous")}
        if target == "spend":
            mu_nn = np.clip(mu_act, 0, None)
            from sklearn.metrics import mean_absolute_error, mean_squared_error
            rec["clipped_mae"] = float(mean_absolute_error(g.actual_outcome.to_numpy(), mu_nn))
            rec["clipped_rmse"] = float(np.sqrt(mean_squared_error(g.actual_outcome.to_numpy(), mu_nn)))
        fact_rows.append(rec)
    fact = pd.DataFrame(fact_rows)
    fact.to_csv(REPORTS / "phase5b_model_metrics.csv", index=False, encoding="utf-8-sig")

    # Uplift / Qini / AUUC for spend models and key auxiliary binary models
    eval_targets = [(name, "spend", y_spend) for name in spend_models] + \
                   [(name, "visit", y_visit) for name in aux_models if name.endswith("_visit")] + \
                   [(name, "conversion", y_conv) for name in aux_models if name.endswith("_conversion")]
    for name, target, y_all in eval_targets:
        g = oof[(oof.model_name == name) & (oof.target == target)].set_index("row_id").loc[dev.row_id.to_numpy()]
        for tau_col, t_hi, cname in [("tau_mens", 1, "Mens-No E-Mail"),
                                     ("tau_womens", 2, "Womens-No E-Mail")]:
            rec, curve = binary_uplift_metrics(y_all, t_all, g[tau_col].to_numpy(dtype=float), t_hi)
            uplift_rows.append({"model_name": name, "target": target, "comparison": cname,
                                "method": "binary T in {0,t_hi}; Qini=Uplift-ATE*k; AUUC=mean(Qini)/N",
                                **rec})
            curve.insert(0, "comparison", cname)
            curve.insert(0, "target", target)
            curve.insert(0, "model_name", name)
            curve_rows.append(curve)
    uplift = pd.DataFrame(uplift_rows)
    uplift.to_csv(REPORTS / "phase5b_uplift_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(curve_rows, ignore_index=True).to_csv(
        REPORTS / "phase5b_uplift_curves.csv", index=False, encoding="utf-8-sig")

    # Policy value: DR uses one unified cross-fitted outcome model for fairness
    mu_by_model = {}
    for name in spend_models:
        g = oof[(oof.model_name == name) & (oof.target == "spend")].set_index("row_id").loc[dev.row_id.to_numpy()]
        mu_by_model[name] = g[["mu_control", "mu_mens", "mu_womens"]].to_numpy(dtype=float)
    assert DR_MAIN_MODEL in mu_by_model and DR_SENS_MODEL in mu_by_model
    mu_dr_main = mu_by_model[DR_MAIN_MODEL]
    mu_dr_sens = mu_by_model[DR_SENS_MODEL]

    # P0..P3 are model-independent; evaluate once under the unified DR model
    actions_shared = build_strategy_actions(dev, mu_dr_main, mu_conv, DR_MAIN_MODEL)
    comp = {s: policy_value_components(t_all, y_spend, mu_dr_main, actions_shared[s])
            for s in ("P0", "P1", "P2", "P3")}
    comp_sens = {s: policy_value_components(t_all, y_spend, mu_dr_sens, actions_shared[s])
                 for s in ("P0", "P1", "P2", "P3")}

    def add_policy_row(model_name, pi, dr_eval_model, component, sens_component,
                       base_p0, base_p1):
        d0 = paired_diff(component["dr_i"], base_p0["dr_i"])
        d1 = paired_diff(component["dr_i"], base_p1["dr_i"])
        i0 = paired_diff(component["ipw_i"], base_p0["ipw_i"])
        policy_rows.append({
            "model_name": model_name, "strategy": None,  # filled by caller
            "dr_eval_model": dr_eval_model,
            "action_share_T0": component["shares"][0],
            "action_share_T1": component["shares"][1],
            "action_share_T2": component["shares"][2],
            "v_ipw": component["v_ipw"], "v_dr": component["v_dr"],
            "v_ipw_minus_dr": component["v_ipw"] - component["v_dr"],
            "v_dr_sensitivity": sens_component["v_dr"],
            "uplift_vs_p0_dr": d0["diff"], "ci_low_vs_p0": d0["ci_low"], "ci_high_vs_p0": d0["ci_high"],
            "excess_vs_p1_dr": d1["diff"], "ci_low_vs_p1": d1["ci_low"], "ci_high_vs_p1": d1["ci_high"],
            "ipw_uplift_vs_p0": i0["diff"],
            "n_matched": component["n_matched"],
            "n_matched_conversions": component["n_matched_conversions"],
            "matched_spend_sum": component["matched_spend_sum"],
            "dr_se_vs_p0": d0["se"], "dr_se_vs_p1": d1["se"],
        })

    for s in ("P0", "P1", "P2", "P3"):
        add_policy_row("shared", actions_shared[s], DR_MAIN_MODEL,
                       comp[s], comp_sens[s], comp["P0"], comp["P1"])
        policy_rows[-1]["strategy"] = s

    for name in spend_models:
        actions = build_strategy_actions(dev, mu_by_model[name], mu_conv, name)
        comp_m = {s: policy_value_components(t_all, y_spend, mu_dr_main, actions[s])
                  for s in ("P4", "P5", "P6")}
        comp_m_sens = {s: policy_value_components(t_all, y_spend, mu_dr_sens, actions[s])
                       for s in ("P4", "P5", "P6")}
        for s in ("P4", "P5", "P6"):
            add_policy_row(name, actions[s], DR_MAIN_MODEL,
                           comp_m[s], comp_m_sens[s], comp["P0"], comp["P1"])
            policy_rows[-1]["strategy"] = s

    policies = pd.DataFrame(policy_rows)
    policies.to_csv(REPORTS / "phase5b_policy_values.csv", index=False, encoding="utf-8-sig")
    return fact, uplift, policies


if __name__ == "__main__":
    dev = load_dev_frame()
    oof = pd.read_parquet(REPORTS / "phase5b_oof_predictions.parquet")
    fact, uplift, policies = evaluate_all(oof, dev)
    print("Fact rows:", len(fact), "| uplift rows:", len(uplift), "| policy rows:", len(policies))
