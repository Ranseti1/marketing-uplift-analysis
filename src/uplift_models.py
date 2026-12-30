"""Phase 5B uplift models: M4-P partial ridge, M5 HGB S-Learner, M6 T-Learner.

Strict nested CV on the locked dev set; outer folds from src/cross_validation.py.
All models output three-arm potential outcomes (mu_control/mu_mens/mu_womens)
and derived uplifts (tau_mens/tau_womens/tau_mens_vs_womens).
Test set 12,800 rows is never touched.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error

from baseline_models import C_GRID, _oof_frame
from cross_validation import inner_cv
from features import (FEATURE_VERSIONS, ROOT, FeatureBuilder,
                      build_interaction_design, load_dev_frame)

warnings.filterwarnings("ignore", category=FutureWarning)
REPORTS = ROOT / "reports"

M4P_ALPHA_BASE = [10, 100, 1000, 10000]
M4P_ALPHA_INT = [100, 1000, 10000, 100000, 1000000]
RIDGE_ALPHA_GRID = [0.1, 1, 10, 100, 1000, 3000, 10000, 30000, 100000]
HGB_M5_SPEND_GRID = [
    (d, l, it) for d in (2, 3) for l in (200, 500, 1000) for it in (50, 200)
]
HGB_M5_BIN_GRID = [
    (d, l, it) for d in (2, 3) for l in (500, 1000) for it in (100,)
]
HGB_M6T_GRID = [
    (2, l, it) for l in (200, 500) for it in (50, 100)
]


def _strata(df: pd.DataFrame) -> np.ndarray:
    return (df.segment.astype(str) + "|" + df.conversion.astype(str)).to_numpy()


# ---------- M4-P: partially penalized income interaction model ----------

def _fit_m4p(d_tr: pd.DataFrame, version: str, alpha_base: float,
             alpha_int: float, seed: int):
    """Unpenalized intercept + treatment main effects; separate L2 on X and interactions."""
    df = d_tr.reset_index(drop=True)
    fb = FeatureBuilder(version).fit(df)
    X = fb.transform(df).to_numpy(dtype=float)
    t = df.t.to_numpy(dtype=int)
    y = df.spend.to_numpy(dtype=float)
    im = (t == 1).astype(float)
    iw = (t == 2).astype(float)
    A = np.column_stack([np.ones(len(df)), im, iw])
    gamma = np.linalg.lstsq(A, y, rcond=None)[0]
    y_res = y - A @ gamma  # remove unpenalized intercept + treatment main effects
    scale = float(np.sqrt(alpha_base / alpha_int))
    Z = np.column_stack([X, X * (im * scale)[:, None], X * (iw * scale)[:, None]])
    ridge = Ridge(alpha=alpha_base, fit_intercept=True, random_state=seed).fit(Z, y_res)
    return fb, gamma, ridge, scale


def _predict_m4p(params, X_va: pd.DataFrame) -> list[np.ndarray]:
    fb, gamma, ridge, scale = params
    X = fb.transform(X_va).to_numpy(dtype=float)
    n = len(X)
    out = []
    for t in (0, 1, 2):
        im, iw = float(t == 1), float(t == 2)
        Z = np.column_stack([X, X * (im * scale), X * (iw * scale)])
        out.append(gamma[0] + gamma[1] * im + gamma[2] * iw + ridge.predict(Z))
    return out


def _tune_m4p(d_tr: pd.DataFrame, version: str, seed: int):
    df = d_tr.reset_index(drop=True)
    strata = _strata(df)
    cv = inner_cv(random_state=seed)
    grid_rows = []
    for ab in M4P_ALPHA_BASE:
        for ai in M4P_ALPHA_INT:
            mses = []
            for a, b in cv.split(np.zeros(len(df)), strata):
                p = _fit_m4p(df.iloc[a], version, ab, ai, seed)
                _, _, _, pred = _predict_m4p_per_row(p, df.iloc[b], 1)
                mses.append(mean_squared_error(df.iloc[b].spend.to_numpy(dtype=float), pred))
            grid_rows.append({"alpha_base": ab, "alpha_int": ai,
                              "inner_cv_mse": float(np.mean(mses))})
    best = min(grid_rows, key=lambda r: r["inner_cv_mse"])
    ab, ai = best["alpha_base"], best["alpha_int"]
    return ab, ai, best["inner_cv_mse"], _fit_m4p(df, version, ab, ai, seed), grid_rows


def _predict_m4p_per_row(params, d_va: pd.DataFrame, t_arm: int):
    fb, gamma, ridge, scale = params
    X = fb.transform(d_va).to_numpy(dtype=float)
    im, iw = float(t_arm == 1), float(t_arm == 2)
    Z = np.column_stack([X, X * (im * scale), X * (iw * scale)])
    pred = gamma[0] + gamma[1] * im + gamma[2] * iw + ridge.predict(Z)
    return None, None, None, pred


# ---------- M5 / M6-T: HistGradientBoosting helpers ----------

def tree_features(df: pd.DataFrame) -> np.ndarray:
    """Raw pre-experiment features + treatment indicators (no fold-dependent transforms)."""
    h = df.history.to_numpy(dtype=float)
    cols = [
        h, np.log1p(h), df.recency.to_numpy(dtype=float),
        df.mens.to_numpy(dtype=float), df.womens.to_numpy(dtype=float),
        df.newbie.to_numpy(dtype=float),
        df.channel.eq("Phone").to_numpy(dtype=float),
        df.channel.eq("Multichannel").to_numpy(dtype=float),
        df.zip_code.eq("Urban").to_numpy(dtype=float),
        df.zip_code.eq("Rural").to_numpy(dtype=float),
        (df.t.to_numpy() == 1).astype(float),
        (df.t.to_numpy() == 2).astype(float),
    ]
    M = np.column_stack(cols)
    assert np.isfinite(M).all()
    return M


def _hgb(target: str, depth: int, leaf: int, iters: int, seed: int):
    kw = dict(max_depth=depth, min_samples_leaf=leaf, max_iter=iters,
              learning_rate=0.05, l2_regularization=5.0,
              early_stopping=False, random_state=seed)
    if target == "spend":
        return HistGradientBoostingRegressor(loss="squared_error", **kw)
    return HistGradientBoostingClassifier(loss="log_loss", **kw)


def _hgb_predict(model, M: np.ndarray, target: str) -> np.ndarray:
    if target == "spend":
        return np.asarray(model.predict(M), dtype=float)
    return np.asarray(model.predict_proba(M)[:, 1], dtype=float)


def _counterfactual_hgb(model, d_va: pd.DataFrame, target: str) -> list[np.ndarray]:
    out = []
    for t in (0, 1, 2):
        d = d_va.copy()
        d["t"] = t
        out.append(_hgb_predict(model, tree_features(d), target))
    return out


def _tune_hgb(d_tr: pd.DataFrame, target: str, grid: list[tuple], seed: int):
    df = d_tr.reset_index(drop=True)
    strata = _strata(df)
    cv = inner_cv(random_state=seed)
    M_all = tree_features(df)
    y = df[target].to_numpy(dtype=float)
    rows = []
    for depth, leaf, iters in grid:
        scores = []
        for a, b in cv.split(M_all, strata):
            m = _hgb(target, depth, leaf, iters, seed).fit(M_all[a], y[a])
            p = _hgb_predict(m, M_all[b], target)
            scores.append(log_loss(y[b], np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1])
                          if target != "spend" else mean_squared_error(y[b], p))
        rows.append({"max_depth": depth, "min_samples_leaf": leaf,
                     "max_iter": iters, "inner_cv_score": float(np.mean(scores))})
    metric = "log_loss" if target != "spend" else "mse"
    best = min(rows, key=lambda r: r["inner_cv_score"])
    model = _hgb(target, best["max_depth"], best["min_samples_leaf"],
                 best["max_iter"], seed).fit(M_all, y)
    return best, model, rows, metric


# ---------- M6-L: single-arm regularized linear T-Learner ----------

def _tune_single_arm_linear(d_arm: pd.DataFrame, target: str, seed: int):
    """Strict nested CV: FeatureBuilder fitted inside each inner training fold."""
    df = d_arm.reset_index(drop=True)
    strata = _strata(df)
    cv = inner_cv(random_state=seed)
    grid = C_GRID if target != "spend" else RIDGE_ALPHA_GRID
    rows = []
    for val in grid:
        scores = []
        for a, b in cv.split(np.zeros(len(df)), strata):
            fb = FeatureBuilder("A").fit(df.iloc[a])
            Xa = fb.transform(df.iloc[a]).to_numpy(dtype=float)
            Xb = fb.transform(df.iloc[b]).to_numpy(dtype=float)
            ya, yb = df.iloc[a][target].to_numpy(dtype=float), df.iloc[b][target].to_numpy(dtype=float)
            if target == "spend":
                m = Ridge(alpha=val, random_state=seed).fit(Xa, ya)
                p = m.predict(Xb)
                scores.append(mean_squared_error(yb, p))
            else:
                m = LogisticRegression(C=val, solver="lbfgs", max_iter=400,
                                       random_state=seed).fit(Xa, ya.astype(int))
                p = m.predict_proba(Xb)[:, 1]
                scores.append(log_loss(yb, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1]))
        rows.append({"param_value": val, "inner_cv_score": float(np.mean(scores))})
    metric = "log_loss" if target != "spend" else "mse"
    best = min(rows, key=lambda r: (r["inner_cv_score"],
                                    -r["param_value"] if target != "spend" else r["param_value"]))
    val = best["param_value"]
    fb = FeatureBuilder("A").fit(df)
    X = fb.transform(df).to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)
    if target == "spend":
        model = Ridge(alpha=val, random_state=seed).fit(X, y)
    else:
        model = LogisticRegression(C=val, solver="lbfgs", max_iter=400,
                                   random_state=seed).fit(X, y.astype(int))
    return val, fb, model, rows, metric


def run_uplift_models(dev: pd.DataFrame, fold_id: np.ndarray):
    oof_rows, param_rows, grid_rows, aux_rows = [], [], [], []
    n = len(dev)
    for k in range(5):
        seed = 42 + k
        d_tr = dev.loc[fold_id != k].reset_index(drop=True)
        d_va = dev.loc[fold_id == k].reset_index(drop=True)

        # ---- M4-P (A and C) ----
        for v in ("A", "C"):
            name = f"M4-P_{v}_spend"
            ab, ai, sc, fit, gr = _tune_m4p(d_tr, v, seed)
            mu = _predict_m4p(fit, d_va)
            param_rows.append({"fold_id": k, "model_name": name, "feature_version": v,
                               "target": "spend", "param_name": "alpha_base/alpha_int",
                               "param_value": f"{ab}/{ai}", "inner_cv_score": sc,
                               "inner_cv_metric": "mse"})
            for r in gr:
                grid_rows.append({"fold_id": k, "model_name": name, **r})
            oof_rows.append(_oof_frame(d_va, k, name, v, "spend", *mu))

        # ---- M5 HGB S-Learner (spend, visit, conversion) ----
        for target, grid in [("spend", HGB_M5_SPEND_GRID), ("visit", HGB_M5_BIN_GRID),
                             ("conversion", HGB_M5_BIN_GRID)]:
            name = f"M5_HGB_{target}"
            best, model, gr, metric = _tune_hgb(d_tr, target, grid, seed)
            mu = _counterfactual_hgb(model, d_va, target)
            param_rows.append({"fold_id": k, "model_name": name, "feature_version": "tree",
                               "target": target, "param_name": "depth/leaf/iter",
                               "param_value": f"{best['max_depth']}/{best['min_samples_leaf']}/{best['max_iter']}",
                               "inner_cv_score": best["inner_cv_score"], "inner_cv_metric": metric})
            for r in gr:
                grid_rows.append({"fold_id": k, "model_name": name, **r})
            oof_rows.append(_oof_frame(d_va, k, name, "tree", target, *mu))
            aux_rows.append({
                "fold_id": k, "model_name": name,
                "mean_mu_control": float(np.mean(mu[0])),
                "mean_mu_mens": float(np.mean(mu[1])),
                "mean_mu_womens": float(np.mean(mu[2])),
                "mean_tau_mens": float(np.mean(mu[1] - mu[0])),
                "share_tau_mens_nonzero": float(np.mean(np.abs(mu[1] - mu[0]) > 1e-9)),
                "share_tau_womens_nonzero": float(np.mean(np.abs(mu[2] - mu[0]) > 1e-9)),
            })

        # ---- M6-L: independent arm linear T-Learner ----
        arms = {}
        for t_arm in (0, 1, 2):
            arm_tr = d_tr[d_tr.t == t_arm].reset_index(drop=True)
            for target in ("spend", "visit", "conversion"):
                val, fb, model, gr, metric = _tune_single_arm_linear(arm_tr, target, seed)
                arms[(t_arm, target)] = (fb, model)
                name = f"M6-L_A_{target}"
                param_rows.append({"fold_id": k, "model_name": name, "feature_version": "A",
                                   "target": target, "param_name": "C" if target != "spend" else "alpha",
                                   "param_value": val, "inner_cv_score": min(r["inner_cv_score"] for r in gr),
                                   "inner_cv_metric": metric, "train_arm": t_arm,
                                   "train_arm_positives": int(arm_tr[target].gt(0).sum())})
                for r in gr:
                    grid_rows.append({"fold_id": k, "model_name": name, "train_arm": t_arm, **r})
        for target in ("spend", "visit", "conversion"):
            name = f"M6-L_A_{target}"
            mu = []
            for t_arm in (0, 1, 2):
                fb, model = arms[(t_arm, target)]
                p = model.predict_proba(fb.transform(d_va).to_numpy(dtype=float))[:, 1] \
                    if target != "spend" else model.predict(fb.transform(d_va).to_numpy(dtype=float))
                mu.append(np.asarray(p, dtype=float))
            oof_rows.append(_oof_frame(d_va, k, name, "A", target, *mu))

        # ---- M6-T: independent arm shallow HGB T-Learner (spend) ----
        arm_models = {}
        for t_arm in (0, 1, 2):
            arm_tr = d_tr[d_tr.t == t_arm].reset_index(drop=True)
            best, model, gr, metric = _tune_hgb(arm_tr, "spend", HGB_M6T_GRID, seed)
            arm_models[t_arm] = model
            param_rows.append({"fold_id": k, "model_name": "M6-T_HGB_spend",
                               "feature_version": "tree", "target": "spend",
                               "param_name": "depth/leaf/iter", "train_arm": t_arm,
                               "param_value": f"{best['max_depth']}/{best['min_samples_leaf']}/{best['max_iter']}",
                               "inner_cv_score": best["inner_cv_score"], "inner_cv_metric": metric,
                               "train_arm_positives": int(arm_tr.spend.gt(0).sum())})
            for r in gr:
                grid_rows.append({"fold_id": k, "model_name": "M6-T_HGB_spend",
                                  "train_arm": t_arm, **r})
        mu = [_hgb_predict(arm_models[t], tree_features(d_va), "spend") for t in (0, 1, 2)]
        oof_rows.append(_oof_frame(d_va, k, "M6-T_HGB_spend", "tree", "spend", *mu))

        print(f"Phase 5B fold {k} uplift models completed", flush=True)

    oof = pd.concat(oof_rows, ignore_index=True)
    params = pd.DataFrame(param_rows)
    grid = pd.DataFrame(grid_rows)
    aux = pd.DataFrame(aux_rows)
    expected = 2 + 3 + 3 + 1  # M4-P(A,C) + M5(3) + M6-L(3) + M6-T(1) = 9
    assert oof.groupby(["model_name", "target"]).ngroups == expected
    assert len(oof) == expected * n
    assert oof.duplicated(["row_id", "model_name", "target"]).sum() == 0
    oof.to_parquet(REPORTS / "phase5b_1_uplift_oof.parquet", index=False)
    params.to_csv(REPORTS / "phase5b_1_selected_parameters.csv", index=False, encoding="utf-8-sig")
    grid.to_csv(REPORTS / "phase5b_1_tuning_grid.csv", index=False, encoding="utf-8-sig")
    aux.to_csv(REPORTS / "phase5b_1_treatment_signal.csv", index=False, encoding="utf-8-sig")
    return oof, params, grid, aux


if __name__ == "__main__":
    dev = load_dev_frame()
    fold_id = pd.read_csv(ROOT / "data" / "processed" / "dev_fold_indices.csv").fold_id.to_numpy()
    run_uplift_models(dev, fold_id)
