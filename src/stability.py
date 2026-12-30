"""Phase 5B.1 full-pipeline stability diagnostics: 3 seeds x 5 folds (DEV only).

Fix for review P0-1: every seed independently performs
  1. segment x conversion stratified 5-fold split,
  2. fold-local FeatureBuilder + Stage-1 conversion logistic fit,
  3. fold-local Stage-2 positive-spend model fit (M7-A/B/C definitions unchanged),
  4. full OOF tau ranking and policy value recomputation.
No precomputed Phase 5A OOF conversion probabilities are reused across seeds.

Hyperparameters are held fixed at their Phase 5A/5B training-fold modes, so this
measures *fixed-hyperparameter full-pipeline stability*, not retuning stability.
Before-fix (reused-stage1) results are archived in
reports/phase5b_before_stability_fix/ for an explicit before/after comparison.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from features import ROOT, FeatureBuilder, build_interaction_design, load_dev_frame
from policy_evaluation import build_strategy_actions, policy_value_components
from two_part_model import _counterfactual_stage2_matrix, _tune_gamma
from uplift_models import (_fit_m4p, _hgb, _hgb_predict, _predict_m4p,
                           _tune_single_arm_linear, tree_features)

warnings.filterwarnings("ignore", category=FutureWarning)
REPORTS = ROOT / "reports"
SEEDS = [42, 2024, 7]
FIXED_PARAMS = {
    "M4-P_A_spend": ("A", 10000, 1000000),
    "M4-P_C_spend": ("C", 1000, 1000000),
    "M5_HGB_spend": (2, 500, 50),
    "M6-L_A_spend": 10000,
    "M6-T_HGB_spend": (2, 200, 50),
}
STAGE1_C = 0.1  # mode of M3_LogitInteract_A_conversion across all 5 outer folds
GAMMA_ALPHA_FIXED = 1.0
MODELS = ["M4-P_A_spend", "M4-P_C_spend", "M5_HGB_spend", "M6-L_A_spend",
          "M6-T_HGB_spend", "M7-A_TwoPart", "M7-B_TwoPart", "M7-C_TwoPart"]


def _folds(dev: pd.DataFrame, seed: int) -> np.ndarray:
    strata = (dev.segment.astype(str) + "|" + dev.conversion.astype(str)).to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_id = np.full(len(dev), -1, dtype=int)
    for k, (_, val_idx) in enumerate(skf.split(np.zeros(len(dev)), strata)):
        fold_id[val_idx] = k
    assert (fold_id >= 0).all() and np.array_equal(np.bincount(fold_id), [10240] * 5)
    return fold_id


def _fit_stage1(d_tr: pd.DataFrame, d_va: pd.DataFrame, seed: int) -> np.ndarray:
    """Fold-local Logistic conversion model -> (n_va, 3) P(Conversion | X, T=t)."""
    fb = FeatureBuilder("A").fit(d_tr)
    X_tr = fb.transform(d_tr)
    M_tr, _ = build_interaction_design(X_tr, d_tr.t.to_numpy(dtype=int))
    model = LogisticRegression(C=STAGE1_C, solver="lbfgs", max_iter=400,
                               random_state=seed).fit(
        M_tr, d_tr.conversion.to_numpy(dtype=int))
    X_va = fb.transform(d_va)
    out = []
    for t_arm in (0, 1, 2):
        M_va, _ = build_interaction_design(X_va, np.full(len(d_va), t_arm, dtype=int))
        out.append(model.predict_proba(M_va)[:, 1])
    p = np.column_stack(out)
    assert p.shape == (len(d_va), 3) and ((p >= 0) & (p <= 1)).all()
    return p


def _predict_fixed(name: str, d_tr: pd.DataFrame, d_va: pd.DataFrame, seed: int,
                   stage1_p: np.ndarray) -> np.ndarray:
    """Return (n_va, 3) three-arm mu predictions for spend using current-fold fits."""
    if name.startswith("M4-P"):
        v, ab, ai = FIXED_PARAMS[name]
        fit = _fit_m4p(d_tr, v, ab, ai, seed)
        return np.column_stack(_predict_m4p(fit, d_va))
    if name == "M5_HGB_spend":
        d, l, it = FIXED_PARAMS[name]
        model = _hgb("spend", d, l, it, seed).fit(tree_features(d_tr), d_tr.spend.to_numpy(dtype=float))
        out = []
        for t in (0, 1, 2):
            tmp = d_va.copy()
            tmp["t"] = t
            out.append(_hgb_predict(model, tree_features(tmp), "spend"))
        return np.column_stack(out)
    if name == "M6-L_A_spend":
        alpha = FIXED_PARAMS[name]
        out = []
        for t in (0, 1, 2):
            arm = d_tr[d_tr.t == t].reset_index(drop=True)
            fb = FeatureBuilder("A").fit(arm)
            m = __import__("sklearn.linear_model", fromlist=["Ridge"]).Ridge(
                alpha=alpha, random_state=seed).fit(
                fb.transform(arm).to_numpy(dtype=float), arm.spend.to_numpy(dtype=float))
            out.append(m.predict(fb.transform(d_va).to_numpy(dtype=float)))
        return np.column_stack(out)
    if name == "M6-T_HGB_spend":
        d, l, it = FIXED_PARAMS[name]
        out = []
        for t in (0, 1, 2):
            arm = d_tr[d_tr.t == t].reset_index(drop=True)
            m = _hgb("spend", d, l, it, seed).fit(tree_features(arm), arm.spend.to_numpy(dtype=float))
            out.append(_hgb_predict(m, tree_features(d_va), "spend"))
        return np.column_stack(out)
    if name.startswith("M7-"):
        pos = d_tr[d_tr.conversion == 1].reset_index(drop=True)
        a_global = float(pos.spend.mean())
        if name == "M7-A_TwoPart":
            a_hats = [a_global] * 3
        elif name == "M7-B_TwoPart":
            from two_part_model import SHRINK_M
            a_hats = []
            for t in (0, 1, 2):
                sub = pos[pos.t == t]
                a_hats.append((len(sub) * float(sub.spend.mean()) + SHRINK_M * a_global)
                              / (len(sub) + SHRINK_M))
        else:
            from sklearn.linear_model import GammaRegressor
            from sklearn.preprocessing import StandardScaler
            from two_part_model import GAMMA_CAP, _stage2_features
            X = _stage2_features(pos)
            sc = StandardScaler().fit(X)
            gm = GammaRegressor(alpha=GAMMA_ALPHA_FIXED, max_iter=1000,
                                solver="lbfgs").fit(sc.transform(X), pos.spend.to_numpy(dtype=float))
            a_hats = [np.clip(gm.predict(sc.transform(_counterfactual_stage2_matrix(d_va, t))),
                              0, GAMMA_CAP) for t in (0, 1, 2)]
        return np.column_stack([stage1_p[:, t] * a_hats[t] for t in (0, 1, 2)])
    raise ValueError(name)


def _top_bottom_gap(y: np.ndarray, t: np.ndarray, tau: np.ndarray) -> float:
    hi = np.argsort(-tau, kind="mergesort")[:int(round(0.2 * len(tau)))]
    lo = np.argsort(tau, kind="mergesort")[:int(round(0.2 * len(tau)))]

    def _uplift(idx):
        a = y[idx][t[idx] == 1]
        c = y[idx][t[idx] == 0]
        return float(a.mean() - c.mean())

    return _uplift(hi) - _uplift(lo)


def _top20_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    k = int(round(0.2 * len(a)))
    sa = set(np.argsort(-a, kind="mergesort")[:k])
    sb = set(np.argsort(-b, kind="mergesort")[:k])
    return len(sa & sb) / len(sa | sb)


def run_stability(dev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (per_seed_rows, cross_seed_summary, stage1_predictions)."""
    t_all = dev.t.to_numpy(dtype=int)
    y_all = dev.spend.to_numpy(dtype=float)
    results: dict[tuple[int, str], dict] = {}
    rows = []
    stage1_rows = []
    for seed in SEEDS:
        fold_id = _folds(dev, seed)
        p_conv = np.zeros((len(dev), 3), dtype=float)
        for k in range(5):
            tr_idx, va_idx = np.flatnonzero(fold_id != k), np.flatnonzero(fold_id == k)
            d_tr = dev.iloc[tr_idx].reset_index(drop=True)
            d_va = dev.iloc[va_idx].reset_index(drop=True)
            p_va = _fit_stage1(d_tr, d_va, seed + k)
            p_conv[va_idx] = p_va
            stage1_rows.append(pd.DataFrame({
                "seed": seed, "fold_id": k, "row_id": d_va.row_id.to_numpy(),
                "p_control": p_va[:, 0], "p_mens": p_va[:, 1], "p_womens": p_va[:, 2],
            }))
        assert len(stage1_rows) == (SEEDS.index(seed) + 1) * 5
        mu_by_model = {}
        for name in MODELS:
            mu = np.zeros((len(dev), 3), dtype=float)
            for k in range(5):
                tr_idx, va_idx = np.flatnonzero(fold_id != k), np.flatnonzero(fold_id == k)
                d_tr = dev.iloc[tr_idx].reset_index(drop=True)
                d_va = dev.iloc[va_idx].reset_index(drop=True)
                mu[va_idx] = _predict_fixed(name, d_tr, d_va, seed + k, p_conv[va_idx])
            mu_by_model[name] = mu
            tau_m = mu[:, 1] - mu[:, 0]
            acts = build_strategy_actions(dev, mu, p_conv, name)
            pi5, pi6 = acts["P5"], acts["P6"]
            gap = _top_bottom_gap(y_all, t_all, tau_m)
            # Unified DR outcome model for this seed (its own M4-P_A OOF)
            mu_dr = mu_by_model["M4-P_A_spend"]
            v_dr5 = policy_value_components(t_all, y_all, mu_dr, pi5)["v_dr"]
            v_dr6 = policy_value_components(t_all, y_all, mu_dr, pi6)["v_dr"]
            rows.append({
                "seed": seed, "model_name": name,
                "mean_tau_mens": float(tau_m.mean()), "tau_mens_sd": float(tau_m.std(ddof=1)),
                "p5_mens_share": float(np.mean(pi5 == 1)),
                "p6_mens_share": float(np.mean(pi6 == 1)),
                "no_send_share": float(np.mean(pi6 == 0)),
                "p5_changed_vs_p1": int(np.sum(pi5 != 1)),
                "p6_changed_vs_p1": int(np.sum(pi6 != 1)),
                "top_bottom_gap": gap, "v_dr_p5": v_dr5, "v_dr_p6": v_dr6,
            })
            results[(seed, name)] = {"tau": tau_m, "pi5": pi5, "pi6": pi6, "mu": mu}
        print(f"Stability full-pipeline seed {seed} completed", flush=True)

    df = pd.DataFrame(rows)
    stage1_df = pd.concat(stage1_rows, ignore_index=True)
    assert len(stage1_df) == len(SEEDS) * len(dev)
    comp_rows = []
    for name in MODELS:
        taus = [results[(s, name)]["tau"] for s in SEEDS]
        pi5s = [results[(s, name)]["pi5"] for s in SEEDS]
        pi6s = [results[(s, name)]["pi6"] for s in SEEDS]
        corrs, spears, jacc, agree5, agree6 = [], [], [], [], []
        for i in range(len(SEEDS)):
            for j in range(i + 1, len(SEEDS)):
                corrs.append(float(np.corrcoef(taus[i], taus[j])[0, 1]))
                spears.append(float(spearmanr(taus[i], taus[j]).statistic))
                jacc.append(_top20_jaccard(taus[i], taus[j]))
                agree5.append(float(np.mean(pi5s[i] == pi5s[j])))
                agree6.append(float(np.mean(pi6s[i] == pi6s[j])))
        v5 = df.loc[df.model_name == name, "v_dr_p5"].to_numpy(dtype=float)
        v6 = df.loc[df.model_name == name, "v_dr_p6"].to_numpy(dtype=float)
        gaps = df.loc[df.model_name == name, "top_bottom_gap"].to_numpy(dtype=float)
        comp_rows.append({
            "model_name": name, "n_seeds": len(SEEDS),
            "stability_scope": "fixed_hyperparameters_full_pipeline_refit",
            "tau_pearson_mean": float(np.mean(corrs)), "tau_pearson_min": float(np.min(corrs)),
            "tau_spearman_mean": float(np.mean(spears)), "tau_spearman_min": float(np.min(spears)),
            "top20_jaccard_mean": float(np.mean(jacc)), "top20_jaccard_min": float(np.min(jacc)),
            "action_agreement_p5_mean": float(np.mean(agree5)), "action_agreement_p5_min": float(np.min(agree5)),
            "action_agreement_p6_mean": float(np.mean(agree6)), "action_agreement_p6_min": float(np.min(agree6)),
            "v_dr_p5_mean": float(v5.mean()), "v_dr_p5_sd": float(v5.std(ddof=1)),
            "v_dr_p6_mean": float(v6.mean()), "v_dr_p6_sd": float(v6.std(ddof=1)),
            "v_dr_p6_min": float(v6.min()), "v_dr_p6_max": float(v6.max()),
            "top_bottom_gap_mean": float(gaps.mean()),
            "top_bottom_gap_positive_seeds": int(np.sum(gaps > 0)),
        })
    summary = pd.DataFrame(comp_rows)
    df.to_csv(REPORTS / "phase5b_1_stability.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(REPORTS / "phase5b_1_stability_summary.csv", index=False, encoding="utf-8-sig")
    # Keep legacy filenames synchronized with the corrected results
    df.to_csv(REPORTS / "phase5b_stability.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(REPORTS / "phase5b_stability_summary.csv", index=False, encoding="utf-8-sig")
    stage1_df.to_parquet(REPORTS / "phase5b_1_stability_stage1.parquet", index=False)
    return df, summary, stage1_df


if __name__ == "__main__":
    run_stability(load_dev_frame())
