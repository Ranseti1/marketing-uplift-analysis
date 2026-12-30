"""Phase 5A automated tests for data discipline, leakage prevention and OOF integrity.

Run: python -m pytest tests/test_baseline_modeling.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import baseline_models as bm  # noqa: E402
import cross_validation as cv  # noqa: E402
from features import (FEATURE_VERSIONS, FORBIDDEN_FEATURES,  # noqa: E402
                      FeatureBuilder, build_interaction_design, load_dev_frame)


@pytest.fixture(scope="module")
def dev():
    return load_dev_frame()


@pytest.fixture(scope="module")
def oof():
    return pd.read_parquet(ROOT / "reports" / "phase5a_oof_predictions.parquet")


@pytest.fixture(scope="module")
def folds(dev):
    return cv.make_folds(dev, save=False)[0]


@pytest.mark.integration
def test_all_modeling_rows_belong_to_dev(dev, oof):
    sp = pd.read_csv(ROOT / "data" / "processed" / "split_indices.csv")
    dev_ids = set(sp.loc[sp.split == "dev", "row_id"].to_numpy())
    test_ids = set(sp.loc[sp.split == "test", "row_id"].to_numpy())
    assert len(dev_ids) == 51200 and len(test_ids) == 12800
    assert set(oof.row_id.unique()) == dev_ids
    assert not (set(oof.row_id.unique()) & test_ids)
    idx = pd.read_csv(ROOT / "data" / "processed" / "dev_fold_indices.csv")
    assert set(idx.row_id) == dev_ids


@pytest.mark.integration
def test_each_row_in_single_outer_fold(dev, folds):
    idx = pd.read_csv(ROOT / "data" / "processed" / "dev_fold_indices.csv")
    assert idx.row_id.is_unique
    assert set(idx.fold_id.unique()) == set(range(5))
    assert (idx.fold_id.to_numpy() == folds).all()
    for k in range(5):
        tr = np.flatnonzero(folds != k)
        va = np.flatnonzero(folds == k)
        assert len(set(tr).intersection(set(va))) == 0
        assert len(tr) + len(va) == 51200
    summ = pd.read_csv(ROOT / "reports" / "phase5a_fold_summary.csv")
    assert summ.conv_val_total.sum() == 463 and summ.n_val.sum() == 51200


@pytest.mark.integration
def test_feature_matrix_excludes_outcomes(dev):
    tr = dev.iloc[:40000]
    for v in FEATURE_VERSIONS:
        fb = FeatureBuilder(v).fit(tr)
        X = fb.transform(dev.iloc[40000:])
        assert not FORBIDDEN_FEATURES.intersection(X.columns)
        assert np.isfinite(X.to_numpy()).all()
        M, names = build_interaction_design(X, dev.iloc[40000:].t.to_numpy())
        assert not FORBIDDEN_FEATURES.intersection(names)
        assert M.shape[1] == 3 * X.shape[1] + 2
        assert np.isfinite(M).all()


@pytest.mark.integration
def test_probability_predictions_in_unit_interval(oof):
    p = oof[oof.target != "spend"][["mu_control", "mu_mens", "mu_womens"]]
    assert (p >= 0).all().all() and (p <= 1).all().all()


@pytest.mark.integration
def test_oof_has_no_missing_or_duplicate(dev, oof):
    req_cols = ["row_id", "fold_id", "model_name", "feature_version", "target",
                "actual_treatment", "actual_outcome", "mu_control", "mu_mens",
                "mu_womens", "tau_mens", "tau_womens", "tau_mens_vs_womens"]
    assert set(req_cols).issubset(oof.columns)
    assert not oof[req_cols].isna().any().any()
    assert oof.duplicated(["row_id", "model_name", "feature_version", "target"]).sum() == 0
    assert oof.groupby(["model_name", "feature_version", "target"]).ngroups == 9
    for (name, v, target), g in oof.groupby(["model_name", "feature_version", "target"]):
        assert len(g) == 51200
        assert set(g.row_id) == set(dev.row_id)
        aligned = g.set_index("row_id").loc[dev.row_id]
        assert (aligned.actual_treatment.to_numpy() == dev.t.to_numpy()).all()
        assert np.allclose(aligned.actual_outcome.to_numpy(), dev[target].to_numpy())


@pytest.mark.integration
def test_tau_equals_mu_differences(oof):
    assert np.allclose(oof.tau_mens, oof.mu_mens - oof.mu_control)
    assert np.allclose(oof.tau_womens, oof.mu_womens - oof.mu_control)
    assert np.allclose(oof.tau_mens_vs_womens, oof.mu_mens - oof.mu_womens)
    assert np.allclose(oof.mu_control_nonneg, np.clip(oof.mu_control, 0, None))
    assert np.allclose(oof.mu_mens_nonneg, np.clip(oof.mu_mens, 0, None))
    assert np.allclose(oof.mu_womens_nonneg, np.clip(oof.mu_womens, 0, None))
    # Raw Ridge predictions are preserved, not silently clipped
    raw = oof[oof.target == "spend"]
    assert float((raw[["mu_control", "mu_mens", "mu_womens"]] < 0).to_numpy().sum()) > 0


@pytest.mark.integration
def test_preprocessing_fitted_on_training_fold_only(dev, folds):
    tr = dev.iloc[folds != 0].reset_index(drop=True)
    va = dev.iloc[folds == 0].reset_index(drop=True)
    fb = FeatureBuilder("B").fit(tr)
    X_va1 = fb.transform(va)
    X_va2 = fb.transform(va.iloc[:500].reset_index(drop=True))
    assert np.allclose(X_va1.iloc[:500].to_numpy(), X_va2.to_numpy())
    assert np.allclose(fb.stats["recency_band_cuts"],
                       sorted(set(float(np.quantile(tr.recency, p)) for p in (0.25, 0.50, 0.75))))
    assert np.allclose(fb.stats["history_quintile_cuts"],
                       sorted(set(float(np.quantile(tr.history, p)) for p in (0.20, 0.40, 0.60, 0.80))))
    fb_c = FeatureBuilder("C").fit(tr)
    fb_c_sub = FeatureBuilder("C").fit(tr.iloc[:1000])
    assert not np.allclose(fb_c.stats["spline_log_history_knots"],
                           fb_c_sub.stats["spline_log_history_knots"])
    assert np.allclose(fb_c.transform(va.iloc[:100]).to_numpy(),
                       fb_c.transform(va).iloc[:100].to_numpy())


@pytest.mark.integration
def test_reproducible_seed_and_grid(dev, folds):
    assert np.array_equal(cv.make_folds(dev, save=False)[0], folds)
    tr = dev.iloc[folds != 0].reset_index(drop=True)
    fb = FeatureBuilder("A").fit(tr)
    M, _ = build_interaction_design(fb.transform(tr), tr.t.to_numpy())
    strata = (tr.segment.astype(str) + "|" + tr.conversion.astype(str)).to_numpy()
    c1, s1, _ = bm._select_logistic(M, tr.visit.to_numpy(), strata, 42)
    c2, s2, _ = bm._select_logistic(M, tr.visit.to_numpy(), strata, 42)
    assert c1 == c2 and np.isclose(s1, s2)
    params = pd.read_csv(ROOT / "reports" / "phase5a_selected_parameters.csv")
    assert set(params.loc[params.param_name == "C", "param_value"]).issubset(set(bm.C_GRID))
    assert set(params.loc[params.param_name == "alpha", "param_value"]).issubset(set(bm.ALPHA_GRID))
    assert len(params) == 5 * (1 + 2 + 3 * 2 + 3)  # M1 + M2(2) + M3(6) + M4(3) per fold
