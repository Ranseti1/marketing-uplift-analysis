"""Phase 5B M7 Two-Part income model (DEV only, strict nested CV).

E[Spend | X, T] = P(Conversion=1 | X, T) * E[Spend | Conversion=1, X, T]

Stage 1 reuses the strictly nested OOF conversion probabilities from
M3_LogitInteract_A_conversion (Phase 5A.1), aligned by row_id on the same folds.
Stage 2 is fitted ONLY on positive-spend records of each training fold:
  M7-A: p_t(x) * overall positive mean
  M7-B: p_t(x) * arm-specific positive mean shrunk toward overall mean (m=50)
  M7-C: p_t(x) * regularized Gamma regression (log link, low-dim shared features)
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from baseline_models import _oof_frame
from cross_validation import inner_cv
from features import ROOT, load_dev_frame

warnings.filterwarnings("ignore", category=FutureWarning)
REPORTS = ROOT / "reports"
GAMMA_ALPHA_GRID = [0.1, 1, 10, 100, 1000]
SHRINK_M = 50.0
GAMMA_CAP = 500.0


def _stage2_features(df: pd.DataFrame) -> np.ndarray:
    h = np.log1p(df.history.to_numpy(dtype=float))
    r = df.recency.to_numpy(dtype=float)
    cols = [
        h, r,
        df.mens.to_numpy(dtype=float), df.womens.to_numpy(dtype=float),
        df.newbie.to_numpy(dtype=float),
        df.channel.eq("Multichannel").to_numpy(dtype=float),
        df.zip_code.eq("Urban").to_numpy(dtype=float),
        df.zip_code.eq("Rural").to_numpy(dtype=float),
        (df.t.to_numpy() == 1).astype(float),
        (df.t.to_numpy() == 2).astype(float),
    ]
    M = np.column_stack(cols)
    assert np.isfinite(M).all()
    return M


def _counterfactual_stage2_matrix(d_va: pd.DataFrame, t_arm: int) -> np.ndarray:
    d = d_va.copy()
    d["t"] = t_arm
    return _stage2_features(d)


def _tune_gamma(pos: pd.DataFrame, seed: int) -> tuple[float, StandardScaler, GammaRegressor, pd.DataFrame]:
    """Strict inner CV on positive-spend records only; standardize inside inner train."""
    X = _stage2_features(pos)
    y = pos.spend.to_numpy(dtype=float)
    strata = (pos.segment.astype(str) + "|" + pos.conversion.astype(str)).to_numpy()
    cv = inner_cv(random_state=seed)
    rows = []
    for alpha in GAMMA_ALPHA_GRID:
        mses = []
        for a, b in cv.split(X, strata):
            sc = StandardScaler().fit(X[a])
            m = GammaRegressor(alpha=alpha, max_iter=1000,
                               solver="lbfgs").fit(sc.transform(X[a]), y[a])
            p = np.clip(m.predict(sc.transform(X[b])), 0, GAMMA_CAP)
            mses.append(mean_squared_error(y[b], p))
        rows.append({"alpha": alpha, "inner_cv_mse": float(np.mean(mses))})
    best = min(rows, key=lambda r: r["inner_cv_mse"])
    sc = StandardScaler().fit(X)
    model = GammaRegressor(alpha=best["alpha"], max_iter=1000,
                           solver="lbfgs").fit(sc.transform(X), y)
    return best["alpha"], sc, model, pd.DataFrame(rows)


def run_two_part_models(dev: pd.DataFrame, fold_id: np.ndarray):
    base = pd.read_parquet(REPORTS / "phase5a_oof_predictions.parquet")
    stage1 = base[base.model_name == "M3_LogitInteract_A_conversion"].set_index("row_id")
    assert stage1.index.is_unique and len(stage1) == len(dev)
    assert set(stage1.index) == set(dev.row_id)
    p1 = stage1.loc[dev.row_id.to_numpy(), ["mu_control", "mu_mens", "mu_womens"]].to_numpy(dtype=float)
    assert ((p1 >= 0) & (p1 <= 1)).all()

    oof_rows, param_rows, grid_rows, aux_rows = [], [], [], []
    for k in range(5):
        seed = 42 + k
        tr = dev.loc[fold_id != k].reset_index(drop=True)
        va = dev.loc[fold_id == k].reset_index(drop=True)
        pos = tr.loc[tr.conversion == 1].reset_index(drop=True)
        total_pos = int(len(pos))
        arm_pos = {t: int((pos.t == t).sum()) for t in (0, 1, 2)}
        assert total_pos == arm_pos[0] + arm_pos[1] + arm_pos[2]
        a_global = float(pos.spend.mean())
        a_arm = {t: float(pos.loc[pos.t == t, "spend"].mean()) for t in (0, 1, 2)}
        a_shrunk = {t: (arm_pos[t] * a_arm[t] + SHRINK_M * a_global) / (arm_pos[t] + SHRINK_M)
                    for t in (0, 1, 2)}

        p_va = stage1.loc[va.row_id.to_numpy(), ["mu_control", "mu_mens", "mu_womens"]].to_numpy(dtype=float)
        assert len(p_va) == len(va)
        # M7-A
        mu_a = [p_va[:, t] * a_global for t in (0, 1, 2)]
        oof_rows.append(_oof_frame(va, k, "M7-A_TwoPart", "A", "spend", *mu_a))
        # M7-B
        mu_b = [p_va[:, t] * a_shrunk[t] for t in (0, 1, 2)]
        oof_rows.append(_oof_frame(va, k, "M7-B_TwoPart", "A", "spend", *mu_b))
        # M7-C
        alpha, sc, gamma_model, gr = _tune_gamma(pos, seed)
        mu_c = []
        for t in (0, 1, 2):
            Xt = sc.transform(_counterfactual_stage2_matrix(va, t))
            a_hat = np.clip(gamma_model.predict(Xt), 0, GAMMA_CAP)
            mu_c.append(p_va[:, t] * a_hat)
        oof_rows.append(_oof_frame(va, k, "M7-C_TwoPart", "A", "spend", *mu_c))
        param_rows.extend([
            {"fold_id": k, "model_name": "M7-A_TwoPart", "feature_version": "A",
             "target": "spend", "param_name": "global_positive_mean",
             "param_value": a_global, "inner_cv_score": np.nan, "inner_cv_metric": "none"},
            {"fold_id": k, "model_name": "M7-B_TwoPart", "feature_version": "A",
             "target": "spend", "param_name": "shrink_m",
             "param_value": SHRINK_M, "inner_cv_score": np.nan, "inner_cv_metric": "none"},
            {"fold_id": k, "model_name": "M7-C_TwoPart", "feature_version": "A",
             "target": "spend", "param_name": "gamma_alpha",
             "param_value": alpha, "inner_cv_score": float(gr.inner_cv_mse.min()),
             "inner_cv_metric": "mse"},
        ])
        for r in gr.itertuples():
            grid_rows.append({"fold_id": k, "model_name": "M7-C_TwoPart",
                              "alpha": r.alpha, "inner_cv_mse": r.inner_cv_mse})
        aux_rows.append({"fold_id": k, "n_pos_train": total_pos,
                         "n_pos_train_T0": arm_pos[0], "n_pos_train_T1": arm_pos[1],
                         "n_pos_train_T2": arm_pos[2],
                         "global_positive_mean": a_global,
                         "arm_positive_mean_T0": a_arm[0],
                         "arm_positive_mean_T1": a_arm[1],
                         "arm_positive_mean_T2": a_arm[2],
                         "gamma_alpha": alpha})
        print(f"Phase 5B fold {k} Two-Part completed (positives {total_pos})", flush=True)

    oof = pd.concat(oof_rows, ignore_index=True)
    params = pd.DataFrame(param_rows)
    grid = pd.DataFrame(grid_rows)
    aux = pd.DataFrame(aux_rows)
    assert oof.groupby(["model_name", "target"]).ngroups == 3
    assert len(oof) == 3 * len(dev)
    assert (oof[["mu_control", "mu_mens", "mu_womens"]] >= 0).all().all()
    oof.to_parquet(REPORTS / "phase5b_2_twopart_oof.parquet", index=False)
    params.to_csv(REPORTS / "phase5b_2_twopart_parameters.csv", index=False, encoding="utf-8-sig")
    grid.to_csv(REPORTS / "phase5b_2_twopart_tuning_grid.csv", index=False, encoding="utf-8-sig")
    aux.to_csv(REPORTS / "phase5b_2_twopart_positive_counts.csv", index=False, encoding="utf-8-sig")
    return oof, params, grid, aux


if __name__ == "__main__":
    dev = load_dev_frame()
    fold_id = pd.read_csv(ROOT / "data" / "processed" / "dev_fold_indices.csv").fold_id.to_numpy()
    run_two_part_models(dev, fold_id)
