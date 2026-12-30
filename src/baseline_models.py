"""Phase 5A: feature-engineered baseline uplift modeling on the locked dev set.

Models:
  M0 history ranking, M1 natural conversion probability (Control only),
  M2 marketing response probability (Mens / Womens separately),
  M3 L2-regularized Logistic interaction (visit, conversion; A/B/C),
  M4 Ridge interaction on raw spend (A/B/C).

All preprocessing and hyperparameter selection happen strictly inside each
outer training fold (inner 3-fold stratified CV). Test set 12,800 is untouched.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, mean_absolute_error, mean_squared_error,
                             roc_auc_score)

from cross_validation import inner_cv, make_folds
from features import (FEATURE_VERSIONS, ROOT, T_TO_SEGMENT,
                      FeatureBuilder, build_interaction_design, load_dev_frame)

warnings.filterwarnings("ignore", category=FutureWarning)
ASSETS = ROOT / "assets"
REPORTS = ROOT / "reports"

C_GRID = [0.01, 0.1, 1, 10]
ALPHA_GRID = [0.1, 1, 10, 100, 1000, 3000, 10000, 30000, 100000]
M3_NAMES = {("A", "visit"): "M3_LogitInteract_A_visit",
            ("B", "visit"): "M3_LogitInteract_B_visit",
            ("C", "visit"): "M3_LogitInteract_C_visit",
            ("A", "conversion"): "M3_LogitInteract_A_conversion",
            ("B", "conversion"): "M3_LogitInteract_B_conversion",
            ("C", "conversion"): "M3_LogitInteract_C_conversion"}
M4_NAMES = {v: f"M4_RidgeInteract_{v}_spend" for v in FEATURE_VERSIONS}
TARGETS = ["visit", "conversion", "spend"]
COMPARISONS = [("tau_mens", 1, 0, "Mens-No E-Mail"),
               ("tau_womens", 2, 0, "Womens-No E-Mail"),
               ("tau_mens_vs_womens", 1, 2, "Mens-Womens")]

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def save_fig(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ASSETS / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def _select_logistic(M: np.ndarray, y: np.ndarray, strata: np.ndarray,
                     seed: int) -> tuple[float, float, LogisticRegression]:
    cv = inner_cv(random_state=seed)
    best = None
    for C in C_GRID:
        losses = []
        for a, b in cv.split(M, strata):
            m = LogisticRegression(C=C, solver="lbfgs", max_iter=400, random_state=seed)
            m.fit(M[a], y[a])
            p = m.predict_proba(M[b])[:, 1]
            losses.append(log_loss(y[b], np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1]))
        score = float(np.mean(losses))
        if best is None or score < best[1] - 1e-12:
            best = (C, score)
    C, score = best
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=400, random_state=seed).fit(M, y)
    return C, score, model


def _select_ridge(M: np.ndarray, y: np.ndarray, strata: np.ndarray,
                  seed: int) -> tuple[float, float, Ridge]:
    cv = inner_cv(random_state=seed)
    best = None
    for alpha in ALPHA_GRID:
        mses = []
        for a, b in cv.split(M, strata):
            m = Ridge(alpha=alpha, random_state=seed).fit(M[a], y[a])
            mses.append(mean_squared_error(y[b], m.predict(M[b])))
        score = float(np.mean(mses))
        if best is None or score < best[1] - 1e-12:
            best = (alpha, score)
    alpha, score = best
    model = Ridge(alpha=alpha, random_state=seed).fit(M, y)
    return alpha, score, model


def _strata_of(df: pd.DataFrame) -> np.ndarray:
    return (df.segment.astype(str) + "|" + df.conversion.astype(str)).to_numpy()


def _select_logistic_nested(d_tr: pd.DataFrame, version: str, target: str,
                            seed: int, grid: list[float] | None = None):
    """Strict nested CV: fit FeatureBuilder inside each inner training fold only."""
    df = d_tr.reset_index(drop=True)
    strata = _strata_of(df)
    cv = inner_cv(random_state=seed)
    grid = grid or C_GRID
    grid_rows = []
    for C in grid:
        losses = []
        for a, b in cv.split(np.zeros(len(df)), strata):
            fb = FeatureBuilder(version).fit(df.iloc[a])
            Ma, _ = build_interaction_design(fb.transform(df.iloc[a]), df.iloc[a].t.to_numpy())
            Mb, _ = build_interaction_design(fb.transform(df.iloc[b]), df.iloc[b].t.to_numpy())
            m = LogisticRegression(C=C, solver="lbfgs", max_iter=400, random_state=seed)
            m.fit(Ma, df.iloc[a][target].to_numpy(dtype=int))
            p = m.predict_proba(Mb)[:, 1]
            losses.append(log_loss(df.iloc[b][target].to_numpy(dtype=int),
                                   np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1]))
        score = float(np.mean(losses))
        grid_rows.append({"param_value": C, "inner_cv_score": score, "fold_scores": losses})
    best = min(grid_rows, key=lambda r: (r["inner_cv_score"], -r["param_value"]))
    fb_full = FeatureBuilder(version).fit(df)
    M_full, _ = build_interaction_design(fb_full.transform(df), df.t.to_numpy())
    model = LogisticRegression(C=best["param_value"], solver="lbfgs",
                               max_iter=400, random_state=seed).fit(
        M_full, df[target].to_numpy(dtype=int))
    return best["param_value"], best["inner_cv_score"], model, fb_full, grid_rows


def _select_ridge_nested(d_tr: pd.DataFrame, version: str, seed: int,
                         grid: list[float] | None = None):
    """Strict nested CV for Ridge spend interaction models."""
    df = d_tr.reset_index(drop=True)
    strata = _strata_of(df)
    cv = inner_cv(random_state=seed)
    grid = grid or ALPHA_GRID
    grid_rows = []
    for alpha in grid:
        mses = []
        for a, b in cv.split(np.zeros(len(df)), strata):
            fb = FeatureBuilder(version).fit(df.iloc[a])
            Ma, _ = build_interaction_design(fb.transform(df.iloc[a]), df.iloc[a].t.to_numpy())
            Mb, _ = build_interaction_design(fb.transform(df.iloc[b]), df.iloc[b].t.to_numpy())
            m = Ridge(alpha=alpha, random_state=seed).fit(Ma, df.iloc[a]["spend"].to_numpy(dtype=float))
            mses.append(mean_squared_error(df.iloc[b]["spend"].to_numpy(dtype=float), m.predict(Mb)))
        score = float(np.mean(mses))
        grid_rows.append({"param_value": alpha, "inner_cv_score": score, "fold_scores": mses})
    best = min(grid_rows, key=lambda r: (r["inner_cv_score"], r["param_value"]))
    fb_full = FeatureBuilder(version).fit(df)
    M_full, _ = build_interaction_design(fb_full.transform(df), df.t.to_numpy())
    model = Ridge(alpha=best["param_value"], random_state=seed).fit(
        M_full, df["spend"].to_numpy(dtype=float))
    return best["param_value"], best["inner_cv_score"], model, fb_full, grid_rows


def _select_logistic_single_arm_nested(d_arm: pd.DataFrame, version: str,
                                       target: str, seed: int,
                                       grid: list[float] | None = None):
    """Single-arm (constant treatment) model: plain X only, no duplicate interaction columns."""
    df = d_arm.reset_index(drop=True)
    strata = _strata_of(df)
    cv = inner_cv(random_state=seed)
    grid = grid or C_GRID
    grid_rows = []
    for C in grid:
        losses = []
        for a, b in cv.split(np.zeros(len(df)), strata):
            fb = FeatureBuilder(version).fit(df.iloc[a])
            Xa = fb.transform(df.iloc[a]).to_numpy(dtype=float)
            Xb = fb.transform(df.iloc[b]).to_numpy(dtype=float)
            m = LogisticRegression(C=C, solver="lbfgs", max_iter=400, random_state=seed)
            m.fit(Xa, df.iloc[a][target].to_numpy(dtype=int))
            p = m.predict_proba(Xb)[:, 1]
            losses.append(log_loss(df.iloc[b][target].to_numpy(dtype=int),
                                   np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1]))
        score = float(np.mean(losses))
        grid_rows.append({"param_value": C, "inner_cv_score": score, "fold_scores": losses})
    best = min(grid_rows, key=lambda r: (r["inner_cv_score"], -r["param_value"]))
    fb_full = FeatureBuilder(version).fit(df)
    X_full = fb_full.transform(df).to_numpy(dtype=float)
    model = LogisticRegression(C=best["param_value"], solver="lbfgs",
                               max_iter=400, random_state=seed).fit(
        X_full, df[target].to_numpy(dtype=int))
    return best["param_value"], best["inner_cv_score"], model, fb_full, grid_rows


def _predict_three_arms(model, X_va: pd.DataFrame, t_va: np.ndarray,
                        is_prob: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(X_va)
    out = []
    for t in (0, 1, 2):
        M, _ = build_interaction_design(X_va, np.full(n, t, dtype=int))
        p = model.predict_proba(M)[:, 1] if is_prob else model.predict(M)
        out.append(np.asarray(p, dtype=float))
    return out[0], out[1], out[2]


def _fact_metrics(y: np.ndarray, p: np.ndarray, kind: str) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    rec = {"n": int(len(y)), "actual_mean": float(y.mean()), "pred_mean": float(p.mean())}
    if kind == "binary":
        rec.update({
            "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
            "average_precision": float(average_precision_score(y, p)) if y.sum() > 0 else np.nan,
            "log_loss": float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1])),
            "brier_score": float(brier_score_loss(y, np.clip(p, 0, 1))),
            "actual_rate": float(y.mean()), "mean_pred_prob": float(p.mean()),
            "n_positive": int(y.sum()),
        })
    else:
        rec.update({
            "mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "mean_pred_bias": float(np.mean(p - y)),
            "negative_pred_fraction": float(np.mean(p < 0)),
            "negative_pred_min": float(np.min(p)) if (p < 0).any() else 0.0,
            "negative_pred_max": float(np.max(p)) if (p < 0).any() else 0.0,
        })
    return rec


def run_cv_models(dev: pd.DataFrame, fold_id: np.ndarray, fold_summary: pd.DataFrame):
    """Strict nested CV: inner preprocessing fitted per inner fold; outer refit for OOF."""
    from features import feature_diagnostics

    oof_rows, param_rows, rank_rows, grid_rows, feature_audit = [], [], [], [], []
    n = len(dev)
    t_all = dev.t.to_numpy()
    strata_all = _strata_of(dev)

    d0 = dev.iloc[fold_id != 0].reset_index(drop=True)
    for v in FEATURE_VERSIONS:
        X0 = FeatureBuilder(v).fit(d0).transform(d0)
        rec = feature_diagnostics(X0)
        rec["feature_version"] = v
        feature_audit.append(rec)

    def add_grid(k: int, name: str, v: str, target: str, param_name: str,
                 rows: list[dict], selected: float, metric: str) -> None:
        vals = [r["param_value"] for r in rows]
        lo, hi = min(vals), max(vals)
        for r in rows:
            grid_rows.append({
                "fold_id": k, "model_name": name, "feature_version": v, "target": target,
                "param_name": param_name, "param_value": r["param_value"],
                "inner_cv_score": r["inner_cv_score"], "inner_cv_metric": metric,
                "selected": bool(r["param_value"] == selected),
                "is_grid_boundary": bool(r["param_value"] in (lo, hi)),
            })

    for k in range(5):
        tr_idx = np.flatnonzero(fold_id != k)
        va_idx = np.flatnonzero(fold_id == k)
        seed = 42 + k
        d_tr = dev.iloc[tr_idx].reset_index(drop=True)
        d_va = dev.iloc[va_idx].reset_index(drop=True)
        t_tr, t_va = d_tr.t.to_numpy(), d_va.t.to_numpy()

        # M0: history ranking (no fitted parameters)
        rank_rows.append(pd.DataFrame({
            "row_id": d_va.row_id, "fold_id": k, "model_name": "M0_HistoryRank",
            "score": d_va.history.to_numpy(dtype=float),
            "actual_treatment": t_va, "conversion": d_va.conversion.to_numpy(),
            "spend": d_va.spend.to_numpy(), "visit": d_va.visit.to_numpy(),
        }))

        # M1: natural conversion probability (Control only, plain X, strict nested CV)
        m1_tr = d_tr[d_tr.t == 0].reset_index(drop=True)
        C1, s1, mod1, fb1, gr1 = _select_logistic_single_arm_nested(
            m1_tr, "A", "conversion", seed)
        p1 = mod1.predict_proba(fb1.transform(d_va).to_numpy(dtype=float))[:, 1]
        param_rows.append({"fold_id": k, "model_name": "M1_NaturalConversion",
                           "feature_version": "A", "target": "conversion",
                           "param_name": "C", "param_value": C1, "inner_cv_score": s1,
                           "inner_cv_metric": "log_loss"})
        add_grid(k, "M1_NaturalConversion", "A", "conversion", "C", gr1, C1, "log_loss")
        rank_rows.append(pd.DataFrame({
            "row_id": d_va.row_id, "fold_id": k, "model_name": "M1_NaturalConversion",
            "score": p1, "actual_treatment": t_va, "conversion": d_va.conversion.to_numpy(),
            "spend": d_va.spend.to_numpy(), "visit": d_va.visit.to_numpy(),
        }))

        # M2: marketing response probability (Mens/Womens separately, plain X)
        for t_arm, label in [(1, "M2_ResponseMens"), (2, "M2_ResponseWomens")]:
            arm_tr = d_tr[d_tr.t == t_arm].reset_index(drop=True)
            C2, s2, mod2, fb2, gr2 = _select_logistic_single_arm_nested(
                arm_tr, "A", "conversion", seed)
            p2 = mod2.predict_proba(fb2.transform(d_va).to_numpy(dtype=float))[:, 1]
            param_rows.append({"fold_id": k, "model_name": label, "feature_version": "A",
                               "target": "conversion", "param_name": "C", "param_value": C2,
                               "inner_cv_score": s2, "inner_cv_metric": "log_loss"})
            add_grid(k, label, "A", "conversion", "C", gr2, C2, "log_loss")
            rank_rows.append(pd.DataFrame({
                "row_id": d_va.row_id, "fold_id": k, "model_name": label,
                "score": p2, "actual_treatment": t_va, "conversion": d_va.conversion.to_numpy(),
                "spend": d_va.spend.to_numpy(), "visit": d_va.visit.to_numpy(),
            }))

        # M3 / M4 across Feature Set A/B/C (strict nested preprocessing)
        for v in FEATURE_VERSIONS:
            for target in ("visit", "conversion"):
                C, sc, mod, fb, gr = _select_logistic_nested(d_tr, v, target, seed)
                X_va = fb.transform(d_va)
                mu0, mu1, mu2 = _predict_three_arms(mod, X_va, t_va, is_prob=True)
                name = M3_NAMES[(v, target)]
                param_rows.append({"fold_id": k, "model_name": name,
                                   "feature_version": v, "target": target,
                                   "param_name": "C", "param_value": C,
                                   "inner_cv_score": sc, "inner_cv_metric": "log_loss"})
                add_grid(k, name, v, target, "C", gr, C, "log_loss")
                oof_rows.append(_oof_frame(d_va, k, name, v, target, mu0, mu1, mu2))
            alpha, sc, mod, fb, gr = _select_ridge_nested(d_tr, v, seed)
            X_va = fb.transform(d_va)
            mu0, mu1, mu2 = _predict_three_arms(mod, X_va, t_va, is_prob=False)
            name = M4_NAMES[v]
            param_rows.append({"fold_id": k, "model_name": name,
                               "feature_version": v, "target": "spend",
                               "param_name": "alpha", "param_value": alpha,
                               "inner_cv_score": sc, "inner_cv_metric": "mse"})
            add_grid(k, name, v, "spend", "alpha", gr, alpha, "mse")
            oof_rows.append(_oof_frame(d_va, k, name, v, "spend", mu0, mu1, mu2))
        print(f"Fold {k} completed (strict nested CV)", flush=True)

    oof = pd.concat(oof_rows, ignore_index=True)
    params = pd.DataFrame(param_rows)
    rankings = pd.concat(rank_rows, ignore_index=True)
    grid = pd.DataFrame(grid_rows)
    assert len(oof) == 9 * n
    assert oof[["row_id", "model_name", "feature_version", "target"]].drop_duplicates().shape[0] == 9 * n
    # Wide baseline rankings file requested by Codex for Phase 6 reuse
    wide = rankings.pivot_table(index=["row_id", "fold_id", "actual_treatment",
                                       "conversion", "spend", "visit"],
                                columns="model_name", values="score").reset_index()
    wide = wide.rename(columns={"M0_HistoryRank": "history_score",
                                "M1_NaturalConversion": "natural_conversion_score",
                                "M2_ResponseMens": "mens_response_score",
                                "M2_ResponseWomens": "womens_response_score"})
    req_cols = ["row_id", "fold_id", "history_score", "natural_conversion_score",
                "mens_response_score", "womens_response_score",
                "actual_treatment", "conversion", "spend", "visit"]
    wide = wide[req_cols].sort_values(["row_id"]).reset_index(drop=True)
    assert len(wide) == n and wide.row_id.is_unique and not wide[req_cols].isna().any().any()
    wide.to_parquet(REPORTS / "phase5a_baseline_rankings.parquet", index=False)
    grid.to_csv(REPORTS / "phase5a_1_tuning_grid.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(feature_audit).to_csv(REPORTS / "phase5a_1_feature_audit.csv",
                                       index=False, encoding="utf-8-sig")
    return oof, params, rankings, grid, feature_audit


def _oof_frame(d_va: pd.DataFrame, fold_id: int, model_name: str, version: str,
               target: str, mu0: np.ndarray, mu1: np.ndarray, mu2: np.ndarray) -> pd.DataFrame:
    mu0, mu1, mu2 = np.asarray(mu0, float), np.asarray(mu1, float), np.asarray(mu2, float)
    df = pd.DataFrame({
        "row_id": d_va.row_id.to_numpy(),
        "fold_id": fold_id,
        "model_name": model_name,
        "feature_version": version,
        "target": target,
        "actual_treatment": d_va.t.to_numpy(),
        "actual_outcome": d_va[target].to_numpy(),
        "mu_control": mu0, "mu_mens": mu1, "mu_womens": mu2,
        "tau_mens": mu1 - mu0, "tau_womens": mu2 - mu0,
        "tau_mens_vs_womens": mu1 - mu2,
        "mu_control_nonneg": np.clip(mu0, 0, None),
        "mu_mens_nonneg": np.clip(mu1, 0, None),
        "mu_womens_nonneg": np.clip(mu2, 0, None),
    })
    if target in ("visit", "conversion"):
        assert ((df[["mu_control", "mu_mens", "mu_womens"]] >= 0) &
                (df[["mu_control", "mu_mens", "mu_womens"]] <= 1)).all().all()
        assert np.allclose(df.tau_mens, df.mu_mens - df.mu_control)
        assert np.allclose(df.tau_womens, df.mu_womens - df.mu_control)
        assert np.allclose(df.tau_mens_vs_womens, df.mu_mens - df.mu_womens)
    return df


def factual_metrics(oof: pd.DataFrame, rankings: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (name, v, target), g in oof.groupby(["model_name", "feature_version", "target"], sort=False):
        t = g.actual_treatment.to_numpy()
        mu_act = np.where(t == 0, g.mu_control.to_numpy(),
                          np.where(t == 1, g.mu_mens.to_numpy(), g.mu_womens.to_numpy()))
        rec = {"model_name": name, "feature_version": v, "target": target,
               "model_family": "M3" if name.startswith("M3") else "M4"}
        rec.update(_fact_metrics(g.actual_outcome.to_numpy(), mu_act,
                                 "binary" if target != "spend" else "continuous"))
        if target == "spend":
            mu_nonneg = np.where(t == 0, g.mu_control_nonneg.to_numpy(),
                                 np.where(t == 1, g.mu_mens_nonneg.to_numpy(), g.mu_womens_nonneg.to_numpy()))
            rec["clipped_mae"] = float(mean_absolute_error(g.actual_outcome.to_numpy(), mu_nonneg))
            rec["clipped_rmse"] = float(np.sqrt(mean_squared_error(g.actual_outcome.to_numpy(), mu_nonneg)))
        rows.append(rec)

    # M0/M1/M2 factual metrics on conversion (only rows matching their actual treatment)
    for name, g in rankings.groupby("model_name", sort=False):
        if name == "M0_HistoryRank":
            continue
        mask = ((name == "M1_NaturalConversion") & (g.actual_treatment == 0)) | \
               ((name == "M2_ResponseMens") & (g.actual_treatment == 1)) | \
               ((name == "M2_ResponseWomens") & (g.actual_treatment == 2))
        sub = g[mask]
        rec = {"model_name": name, "feature_version": "A", "target": "conversion",
               "model_family": name[:2]}
        rec.update(_fact_metrics(sub.conversion.to_numpy(), sub.score.to_numpy(), "binary"))
        rows.append(rec)
    return pd.DataFrame(rows)


def _actual_ate(dev: pd.DataFrame, target: str, t_hi: int, t_lo: int) -> tuple[float, float]:
    a = dev.loc[dev.t == t_hi, target].to_numpy(dtype=float)
    b = dev.loc[dev.t == t_lo, target].to_numpy(dtype=float)
    est = float(a.mean() - b.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    return est, se


def incrementality_diagnostics(dev: pd.DataFrame, oof: pd.DataFrame,
                               rankings: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(section, **kw):
        rows.append({"section": section, **kw})

    # 1) ATE calibration + fold stability
    for (name, v, target), g in oof.groupby(["model_name", "feature_version", "target"], sort=False):
        for tau_col, t_hi, t_lo, cname in COMPARISONS:
            actual, actual_se = _actual_ate(dev, target, t_hi, t_lo)
            fold_means = g.groupby("fold_id")[tau_col].mean()
            pred = float(g[tau_col].mean())
            add("ate_calibration", model_name=name, feature_version=v, target=target,
                comparison=cname, tau=tau_col, predicted_mean=pred,
                actual_ate=actual, actual_se=actual_se, bias=pred - actual,
                fold_mean_sd=float(fold_means.std(ddof=1)),
                fold_min=float(fold_means.min()), fold_max=float(fold_means.max()),
                n=int(len(g)))
        # 2) tau distribution
        for tau_col, _, _, cname in COMPARISONS:
            x = g[tau_col].to_numpy(dtype=float)
            add("tau_distribution", model_name=name, feature_version=v, target=target,
                comparison=cname, tau=tau_col,
                p0=float(np.min(x)), p10=float(np.quantile(x, 0.10)),
                p25=float(np.quantile(x, 0.25)), p50=float(np.quantile(x, 0.50)),
                p75=float(np.quantile(x, 0.75)), p90=float(np.quantile(x, 0.90)),
                p100=float(np.max(x)), mean=float(x.mean()),
                share_positive=float(np.mean(x > 0)), share_negative=float(np.mean(x < 0)),
                n=int(len(x)))

    # 3) Predicted-uplift bin calibration (Visit deciles; Conversion/Spend quintiles)
    dev_by_id = dev.set_index("row_id")
    for (name, v, target), g in oof.groupby(["model_name", "feature_version", "target"], sort=False):
        n_bins = 10 if target == "visit" else 5
        for tau_col, t_hi, t_lo, cname in COMPARISONS:
            try:
                bins = pd.qcut(g[tau_col], n_bins, labels=False, duplicates="drop")
            except ValueError:
                continue
            g2 = g.assign(bin=bins)
            for b, sub in g2.groupby("bin"):
                rid = sub.row_id.to_numpy()
                dsub = dev_by_id.loc[rid]
                a = dsub.loc[dsub.t == t_hi, target].to_numpy(dtype=float)
                c = dsub.loc[dsub.t == t_lo, target].to_numpy(dtype=float)
                act = float(a.mean() - c.mean()) if len(a) and len(c) else np.nan
                se = float(np.sqrt(a.var(ddof=1) / len(a) + c.var(ddof=1) / len(c))) \
                    if len(a) > 1 and len(c) > 1 else np.nan
                add("bin_calibration", model_name=name, feature_version=v, target=target,
                    comparison=cname, tau=tau_col, bin=int(b), n_bins=n_bins,
                    n=int(len(sub)), n_hi=int(len(a)), n_lo=int(len(c)),
                    events_hi=int(dsub.loc[dsub.t == t_hi, "conversion"].sum()),
                    events_lo=int(dsub.loc[dsub.t == t_lo, "conversion"].sum()),
                    predicted_uplift=float(sub[tau_col].mean()), actual_uplift=act,
                    actual_se=se, ci_low=act - 1.96 * se if np.isfinite(se) else np.nan,
                    ci_high=act + 1.96 * se if np.isfinite(se) else np.nan)

    # 4) M0 / M1 / M2 ranking benchmark comparison (descriptive on dev, not policy evaluation)
    rk = rankings.pivot_table(index="row_id", columns="model_name", values="score")
    rk["conversion"] = dev_by_id.loc[rk.index, "conversion"].to_numpy()
    rk["spend"] = dev_by_id.loc[rk.index, "spend"].to_numpy()
    oof_spend_A = oof[(oof.model_name == M4_NAMES["A"]) & (oof.target == "spend")].set_index("row_id")
    rk["M4_RidgeInteract_A_tau_mens"] = oof_spend_A.tau_mens
    rk["M4_RidgeInteract_A_tau_womens"] = oof_spend_A.tau_womens
    for score_col in [c for c in rk.columns if c.startswith(("M0", "M1", "M2", "M4"))]:
        for k_pct in (20, 50):
            cut = rk[score_col].quantile(1 - k_pct / 100)
            top = rk[rk[score_col] >= cut]
            add("ranking_benchmark", model_name=score_col, top_pct=k_pct,
                n_top=int(len(top)), top_cvr=float(top.conversion.mean()),
                top_rpu=float(top.spend.mean()), top_conversions=int(top.conversion.sum()),
                overall_cvr=float(rk.conversion.mean()), overall_rpu=float(rk.spend.mean()))
        add("ranking_benchmark", model_name=score_col, top_pct=0,
            n_top=int(len(rk)), top_cvr=float(rk.conversion.mean()),
            top_rpu=float(rk.spend.mean()), top_conversions=int(rk.conversion.sum()),
            overall_cvr=float(rk.conversion.mean()), overall_rpu=float(rk.spend.mean()))

    # 5) Feature version stability (A vs B vs C correlations of tau and fact metrics)
    for name_prefix, target in [("M3_LogitInteract", "visit"), ("M3_LogitInteract", "conversion"),
                                ("M4_RidgeInteract", "spend")]:
        series = {}
        for v in FEATURE_VERSIONS:
            g = oof[(oof.feature_version == v) & (oof.target == target)]
            series[v] = g.set_index("row_id")[["tau_mens", "tau_womens", "tau_mens_vs_womens"]]
        for i, va in enumerate(FEATURE_VERSIONS):
            for vb in FEATURE_VERSIONS[i + 1:]:
                for tau_col in ["tau_mens", "tau_womens", "tau_mens_vs_womens"]:
                    x = series[va][tau_col].sort_index().to_numpy()
                    y = series[vb][tau_col].sort_index().to_numpy()
                    add("feature_version_stability", model_family=name_prefix, target=target,
                        version_a=va, version_b=vb, tau=tau_col,
                        pearson_r=float(np.corrcoef(x, y)[0, 1]),
                        mean_diff=float(x.mean() - y.mean()),
                        mean_a=float(x.mean()), mean_b=float(y.mean()))

    return pd.DataFrame(rows)


def calibration_extended(dev: pd.DataFrame, oof: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """Global vs fold-local quantile calibration + Top20%-Bottom20% gap and fold direction.

    Codex Phase 5A review: all later uplift ranking evaluations must keep both
    global OOF quantile grouping and within-fold quantile grouping, plus the
    Top20%-Bottom20% actual uplift gap with CI and fold-level direction stability.
    """
    dev_by_id = dev.set_index("row_id")
    rows = []
    for (name, v, target), g in oof.groupby(["model_name", "feature_version", "target"], sort=False):
        for tau_col, t_hi, t_lo, cname in COMPARISONS:
            for mode in ("global", "fold_local"):
                d = g.copy()
                if mode == "global":
                    try:
                        d["bin"] = pd.qcut(d[tau_col], n_bins, labels=False, duplicates="drop")
                    except ValueError:
                        continue
                else:
                    def _local(s):
                        try:
                            return pd.qcut(s, n_bins, labels=False, duplicates="drop").astype(float)
                        except ValueError:
                            return pd.Series(np.nan, index=s.index)
                    d["bin"] = d.groupby("fold_id")[tau_col].transform(_local)
                d = d.dropna(subset=["bin"])
                d["bin"] = d["bin"].astype(int)
                stats_by_bin = {}
                for b, sub in d.groupby("bin"):
                    dsub = dev_by_id.loc[sub.row_id.to_numpy()]
                    a = dsub.loc[dsub.t == t_hi, target].to_numpy(dtype=float)
                    c = dsub.loc[dsub.t == t_lo, target].to_numpy(dtype=float)
                    act = float(a.mean() - c.mean()) if len(a) and len(c) else np.nan
                    se = float(np.sqrt(a.var(ddof=1) / len(a) + c.var(ddof=1) / len(c))) \
                        if len(a) > 1 and len(c) > 1 else np.nan
                    rec = {
                        "model_name": name, "feature_version": v, "target": target,
                        "comparison": cname, "mode": mode, "bin": int(b),
                        "n": int(len(sub)), "n_hi": int(len(a)), "n_lo": int(len(c)),
                        "events_hi": int(dsub.loc[dsub.t == t_hi, "conversion"].sum()),
                        "events_lo": int(dsub.loc[dsub.t == t_lo, "conversion"].sum()),
                        "predicted_uplift": float(sub[tau_col].mean()),
                        "actual_uplift": act, "actual_se": se,
                        "ci_low": act - 1.96 * se if np.isfinite(se) else np.nan,
                        "ci_high": act + 1.96 * se if np.isfinite(se) else np.nan,
                    }
                    stats_by_bin[b] = rec
                    rows.append({"section": "quantile_calibration_" + mode, **rec})
                if len(stats_by_bin) >= 2:
                    b_lo, b_hi = min(stats_by_bin), max(stats_by_bin)
                    lo, hi = stats_by_bin[b_lo], stats_by_bin[b_hi]
                    gap = hi["actual_uplift"] - lo["actual_uplift"]
                    gap_se = float(np.hypot(hi["actual_se"], lo["actual_se"]))
                    fold_dirs = []
                    for k, fsub in d.groupby("fold_id"):
                        bmin, bmax = fsub["bin"].min(), fsub["bin"].max()
                        s_lo, s_hi = fsub[fsub["bin"] == bmin], fsub[fsub["bin"] == bmax]
                        dl = dev_by_id.loc[s_lo.row_id.to_numpy()]
                        dh = dev_by_id.loc[s_hi.row_id.to_numpy()]
                        al = dl.loc[dl.t == t_hi, target].to_numpy(dtype=float)
                        cl = dl.loc[dl.t == t_lo, target].to_numpy(dtype=float)
                        ah = dh.loc[dh.t == t_hi, target].to_numpy(dtype=float)
                        ch = dh.loc[dh.t == t_lo, target].to_numpy(dtype=float)
                        if len(al) and len(cl) and len(ah) and len(ch):
                            fold_dirs.append((ah.mean() - ch.mean()) - (al.mean() - cl.mean()))
                    rows.append({
                        "section": "top_bottom_gap", "model_name": name,
                        "feature_version": v, "target": target, "comparison": cname,
                        "mode": mode, "top_pct": 100 // n_bins, "bottom_pct": 100 // n_bins,
                        "n_top": hi["n"], "n_bottom": lo["n"],
                        "top_actual_uplift": hi["actual_uplift"],
                        "bottom_actual_uplift": lo["actual_uplift"],
                        "gap_top_minus_bottom": gap, "gap_se": gap_se,
                        "gap_ci_low": gap - 1.96 * gap_se, "gap_ci_high": gap + 1.96 * gap_se,
                        "n_folds_positive_gap": int(sum(x > 0 for x in fold_dirs)),
                        "n_folds_evaluated": int(len(fold_dirs)),
                        "fold_gaps": ";".join(f"{x:+.4f}" for x in fold_dirs),
                        "events_top_hi": hi["events_hi"], "events_top_lo": hi["events_lo"],
                        "events_bottom_hi": lo["events_hi"], "events_bottom_lo": lo["events_lo"],
                    })
    return pd.DataFrame(rows)


def make_figures(dev: pd.DataFrame, fold_summary: pd.DataFrame, oof: pd.DataFrame,
                 metrics: pd.DataFrame, diag: pd.DataFrame, rankings: pd.DataFrame) -> None:
    # Fig18: fold sample & purchase event distribution
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    bot = np.zeros(5)
    for t, col in zip((0, 1, 2), COLORS[:3]):
        vals = fold_summary[f"n_val_T{t}"].to_numpy()
        axes[0].bar(range(5), vals, bottom=bot, color=col, label=T_TO_SEGMENT[t])
        bot += vals
    axes[0].set_title("Fig18 开发集五折样本量（按处理组）\nsegment × conversion 分层 / seed=42")
    axes[0].set_xlabel("验证折 fold_id"); axes[0].set_ylabel("客户数")
    axes[0].set_xticks(range(5)); axes[0].legend(fontsize=9)
    bot = np.zeros(5)
    for t, col in zip((0, 1, 2), COLORS[:3]):
        vals = fold_summary[f"conv_val_T{t}"].to_numpy()
        axes[1].bar(range(5), vals, bottom=bot, color=col, label=T_TO_SEGMENT[t])
        bot += vals
    axes[1].set_title("每折实际购买事件数（总计 463）")
    axes[1].set_xlabel("验证折 fold_id"); axes[1].set_ylabel("购买人数")
    axes[1].set_xticks(range(5)); axes[1].legend(fontsize=9)
    save_fig(fig, "fig18_dev_folds_distribution")

    # Fig19: PR curves & calibration for base classification models (Feature Set A)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for row, target in enumerate(["visit", "conversion"]):
        g = oof[(oof.model_name == M3_NAMES[("A", target)])]
        y = g.actual_outcome.to_numpy()
        p = np.where(g.actual_treatment == 0, g.mu_control.to_numpy(),
                     np.where(g.actual_treatment == 1, g.mu_mens.to_numpy(), g.mu_womens.to_numpy()))
        axes[row, 0].plot([0, 1], [y.mean(), y.mean()], "k--", lw=1, label="随机基线")
        # PR curve
        order = np.argsort(-p)
        tp = np.cumsum(y[order]); pp = np.arange(1, len(y) + 1)
        axes[row, 0].plot(tp / tp[-1], pp / len(y), color=COLORS[0],
                          label=f"M3 A (AP={average_precision_score(y, p):.4f}, AUC={roc_auc_score(y, p):.4f})")
        if target == "conversion":
            rk = rankings.set_index("row_id")
            for nm, col in [("M1_NaturalConversion", COLORS[1]), ("M2_ResponseMens", COLORS[2])]:
                mask = ((nm == "M1_NaturalConversion") & (dev.set_index("row_id").loc[rk.index, "t"].to_numpy() == 0)) | \
                       ((nm == "M2_ResponseMens") & (dev.set_index("row_id").loc[rk.index, "t"].to_numpy() == 1))
                sub = rk[mask]
                yy = sub.conversion.to_numpy(); pp2 = sub.score.to_numpy()
                o2 = np.argsort(-pp2); tpc = np.cumsum(yy[o2]); ppc = np.arange(1, len(yy) + 1)
                axes[row, 0].plot(tpc / tpc[-1], ppc / len(yy), color=col,
                                  label=f"{nm} (AP={average_precision_score(yy, pp2):.4f})")
        axes[row, 0].set_title(f"Fig19 {target} PR 曲线（实际处理对应预测 / OOF / Feature A）")
        axes[row, 0].set_xlabel("Recall"); axes[row, 0].set_ylabel("Precision"); axes[row, 0].legend(fontsize=8)
        # Calibration
        bins = pd.qcut(pd.Series(p), 10, labels=False, duplicates="drop")
        cal = pd.DataFrame({"p": p, "y": y, "b": bins}).groupby("b").agg(mean_p=("p", "mean"), mean_y=("y", "mean"))
        axes[row, 1].plot([0, max(cal.mean_p.max(), cal.mean_y.max()) * 1.1],
                          [0, max(cal.mean_p.max(), cal.mean_y.max()) * 1.1], "k--", lw=1, label="完美校准")
        axes[row, 1].plot(cal.mean_p, cal.mean_y, "o-", color=COLORS[0], label="M3 A")
        axes[row, 1].set_title(f"{target} 概率校准（十分组）")
        axes[row, 1].set_xlabel("平均预测概率"); axes[row, 1].set_ylabel("实际发生率"); axes[row, 1].legend(fontsize=9)
    save_fig(fig, "fig19_pr_and_calibration")

    # Fig20: spend prediction error & negative predictions
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    for i, v in enumerate(FEATURE_VERSIONS):
        g = oof[oof.model_name == M4_NAMES[v]]
        t = g.actual_treatment.to_numpy()
        p = np.where(t == 0, g.mu_control.to_numpy(),
                     np.where(t == 1, g.mu_mens.to_numpy(), g.mu_womens.to_numpy()))
        err = p - g.actual_outcome.to_numpy()
        axes[0].hist(np.clip(err, -20, 20), bins=60, alpha=0.45, label=f"{v} (负预测 {np.mean(p < 0)*100:.1f}%)")
    axes[0].set_title("Fig20 Ridge 收入预测误差（截断显示 [-20,20]）\nOOF / 开发集 / 未截断原始预测")
    axes[0].set_xlabel("预测 − 实际（美元）"); axes[0].set_ylabel("频数"); axes[0].legend(fontsize=9)
    neg = metrics[metrics.target == "spend"].set_index("feature_version")
    axes[1].bar(FEATURE_VERSIONS, [neg.loc[v, "negative_pred_fraction"] * 100 for v in FEATURE_VERSIONS],
                color=COLORS[:3])
    for i, v in enumerate(FEATURE_VERSIONS):
        axes[1].text(i, neg.loc[v, "negative_pred_fraction"] * 100 + 0.6,
                     f"{neg.loc[v, 'negative_pred_fraction'] * 100:.2f}%\nmin {neg.loc[v, 'negative_pred_min']:.1f}",
                     ha="center", fontsize=9)
    axes[1].set_title("负收入预测比例与最小预测值")
    axes[1].set_ylabel("负预测占比 (%)"); axes[1].set_ylim(0, max(neg.negative_pred_fraction) * 115 + 3)
    save_fig(fig, "fig20_spend_error_negative_diagnostics")

    # Fig21: three-arm predicted potential outcome & uplift distributions (A)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for j, (target, name) in enumerate([("visit", M3_NAMES[("A", "visit")]),
                                        ("conversion", M3_NAMES[("A", "conversion")]),
                                        ("spend", M4_NAMES["A"])]):
        g = oof[oof.model_name == name]
        for mu, lab, col in [("mu_control", "No E-Mail", COLORS[0]), ("mu_mens", "Mens E-Mail", COLORS[1]),
                             ("mu_womens", "Womens E-Mail", COLORS[2])]:
            axes[0, j].hist(np.clip(g[mu], 0, 15 if target == "spend" else 1), bins=40, alpha=0.4,
                            label=lab, color=col)
        axes[0, j].set_title(f"{target}：三种动作条件均值\nFeature A / OOF")
        axes[0, j].legend(fontsize=8)
        for tau, lab, col in [("tau_mens", "Mens−Control", COLORS[1]), ("tau_womens", "Womens−Control", COLORS[2])]:
            axes[1, j].hist(g[tau], bins=40, alpha=0.5, label=lab, color=col)
        axes[1, j].axvline(0, color="k", ls="--", lw=1)
        axes[1, j].set_title(f"{target}：预测增量分布")
        axes[1, j].set_xlabel("预测增量"); axes[1, j].legend(fontsize=8)
    fig.suptitle("Fig21 三种营销动作的条件期望与预测增量分布（开发集 OOF / 非个体已观测因果效应）", y=1.01)
    save_fig(fig, "fig21_three_arm_uplift_distribution")

    # Fig22: OOF mean predicted uplift vs experimental ATE
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    cal = diag[diag.section == "ate_calibration"]
    for j, target in enumerate(TARGETS):
        sub = cal[cal.target == target]
        actual = sub[sub.comparison == "Mens-No E-Mail"].actual_ate.iloc[0]
        actual_se = sub[sub.comparison == "Mens-No E-Mail"].actual_se.iloc[0]
        axes[j].axhline(actual, color="k", lw=2, label=f"开发集实验均值差={actual:.4f}")
        axes[j].axhspan(actual - 1.96 * actual_se, actual + 1.96 * actual_se, color="gray", alpha=0.18)
        for k, (cname, col) in enumerate([("Mens-No E-Mail", COLORS[1]), ("Womens-No E-Mail", COLORS[2])]):
            s = sub[sub.comparison == cname]
            xs = np.arange(3) + (k - 0.5) * 0.22
            axes[j].errorbar(xs, s.predicted_mean, yerr=s.fold_mean_sd, fmt="o", color=col,
                             capsize=4, label=cname + "（折间 SD）")
        axes[j].set_xticks(range(3)); axes[j].set_xticklabels(FEATURE_VERSIONS)
        axes[j].set_title(f"Fig22 {target} OOF 平均增量 vs 实验均值差")
        axes[j].set_xlabel("特征版本"); axes[j].legend(fontsize=8)
    save_fig(fig, "fig22_oof_ate_vs_experimental")

    # Fig23: fold stability & feature-version correlation
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.3))
    sub = cal[(cal.target == "spend") & (cal.comparison == "Mens-No E-Mail")]
    for i, v in enumerate(FEATURE_VERSIONS):
        g = oof[(oof.model_name == M4_NAMES[v])]
        fm = g.groupby("fold_id").tau_mens.mean()
        axes[0].plot(fm.index, fm.values, "o-", color=COLORS[i], label=f"M4 {v}")
    axes[0].axhline(sub[sub.feature_version == "A"].actual_ate.iloc[0], color="k", ls="--", label="实验均值差")
    axes[0].set_title("Fig23 各折平均预测增量稳定性（Spend / Mens−Control）")
    axes[0].set_xlabel("fold_id"); axes[0].set_ylabel("平均预测增量（美元）")
    axes[0].set_xticks(range(5)); axes[0].legend(fontsize=9)
    st = diag[diag.section == "feature_version_stability"]
    s = st[(st.model_family == "M4_RidgeInteract") & (st.target == "spend") & (st.tau == "tau_mens")]
    mat = np.eye(3)
    for r in s.itertuples():
        ia, ib = FEATURE_VERSIONS.index(r.version_a), FEATURE_VERSIONS.index(r.version_b)
        mat[ia, ib] = mat[ib, ia] = r.pearson_r
    im = axes[1].imshow(mat, vmin=0, vmax=1, cmap="Blues")
    axes[1].set_xticks(range(3)); axes[1].set_xticklabels(FEATURE_VERSIONS)
    axes[1].set_yticks(range(3)); axes[1].set_yticklabels(FEATURE_VERSIONS)
    for i in range(3):
        for j in range(3):
            axes[1].text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                         color="white" if mat[i, j] > 0.6 else "black")
    axes[1].set_title("A/B/C 特征版本 OOF τ_Mens 相关性（Spend）")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    save_fig(fig, "fig23_fold_and_version_stability")


def main() -> None:
    dev = load_dev_frame()
    fold_id, fold_summary = make_folds(dev, save=True)
    oof, params, rankings, grid, feature_audit = run_cv_models(dev, fold_id, fold_summary)
    metrics = factual_metrics(oof, rankings)
    diag = incrementality_diagnostics(dev, oof, rankings, metrics)
    ext = calibration_extended(dev, oof)
    diag = pd.concat([diag, ext], ignore_index=True)

    oof.to_parquet(REPORTS / "phase5a_oof_predictions.parquet", index=False)
    params.to_csv(REPORTS / "phase5a_selected_parameters.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(REPORTS / "phase5a_model_metrics.csv", index=False, encoding="utf-8-sig")
    diag.to_csv(REPORTS / "phase5a_incrementality_diagnostics.csv", index=False, encoding="utf-8-sig")
    ext.to_csv(REPORTS / "phase5a_1_calibration_extended.csv", index=False, encoding="utf-8-sig")
    make_figures(dev, fold_summary, oof, metrics, diag, rankings)

    cal = diag[diag.section == "ate_calibration"]
    summary = {
        "phase": "Phase 5A.1 Corrected Baseline Uplift Modeling (DEV only, OOF)",
        "dev_n": int(len(dev)), "dev_conversions": int(dev.conversion.sum()),
        "test_n": 12800, "test_locked": True,
        "folds": fold_summary.to_dict("records"),
        "n_oof_rows": int(len(oof)), "n_model_combinations": int(oof.groupby(
            ["model_name", "feature_version", "target"]).ngroups),
        "ate_calibration": cal[["model_name", "feature_version", "target", "comparison",
                                "predicted_mean", "actual_ate", "bias", "fold_mean_sd"]].to_dict("records"),
        "metrics": metrics.to_dict("records"),
        "selected_parameters": params.to_dict("records"),
        "tuning_grid_rows": int(len(grid)),
        "tuning_grid_boundary_hits": int(grid.is_grid_boundary.sum()),
        "feature_audit": feature_audit,
        "top_bottom_gap": ext[ext.section == "top_bottom_gap"].to_dict("records"),
        "figures": ["fig18_dev_folds_distribution", "fig19_pr_and_calibration",
                    "fig20_spend_error_negative_diagnostics", "fig21_three_arm_uplift_distribution",
                    "fig22_oof_ate_vs_experimental", "fig23_fold_and_version_stability"],
        "discipline": "Dev-only training & OOF evaluation; test set 12,800 untouched; no policy ranking / ROI",
    }
    (REPORTS / "phase5a_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("Phase 5A baseline modeling complete.", flush=True)
    cols_bin = ["model_name", "feature_version", "target", "actual_rate", "roc_auc",
                "average_precision", "log_loss", "brier_score"]
    print("--- Binary factual metrics ---")
    print(metrics[metrics.target != "spend"][cols_bin].to_string(index=False))
    cols_sp = ["model_name", "feature_version", "target", "actual_mean", "pred_mean",
               "mae", "rmse", "mean_pred_bias", "negative_pred_fraction",
               "negative_pred_min", "clipped_mae", "clipped_rmse"]
    print("--- Spend factual metrics ---")
    print(metrics[metrics.target == "spend"][cols_sp].to_string(index=False))


if __name__ == "__main__":
    main()
