"""Phase 5B automated tests: nested CV, feature discipline, OOF integrity, M4-P/M7."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uplift_models as um  # noqa: E402
from cross_validation import inner_cv  # noqa: E402
from features import (FEATURE_VERSIONS, FORBIDDEN_FEATURES,  # noqa: E402
                      FeatureBuilder, feature_diagnostics, load_dev_frame)


@pytest.fixture(scope="module")
def dev():
    return load_dev_frame()


@pytest.fixture(scope="module")
def oof():
    return pd.read_parquet(ROOT / "reports" / "phase5b_oof_predictions.parquet")


@pytest.mark.integration
def test_inner_cv_fits_only_on_inner_training_rows(dev):
    folds = pd.read_csv(ROOT / "data" / "processed" / "dev_fold_indices.csv").fold_id.to_numpy()
    d_tr = dev.loc[folds != 0].reset_index(drop=True)
    strata = (d_tr.segment.astype(str) + "|" + d_tr.conversion.astype(str)).to_numpy()
    cv = inner_cv(random_state=42)
    for a, b in cv.split(np.zeros(len(d_tr)), strata):
        assert len(set(a).intersection(set(b))) == 0
        assert len(a) + len(b) == len(d_tr)
        # FeatureBuilder fitted inside M4-P inner fold must see only inner-train rows
        fit, _, _, _ = um._fit_m4p(d_tr.iloc[a], "A", 100, 1000, 42)
        assert fit.stats["n_fit"] == len(a)
        # Single-arm linear model also fits FeatureBuilder on inner train only
        arm = d_tr.iloc[a]
        arm = arm[arm.t == 0].reset_index(drop=True)
        arm_strata = (arm.segment.astype(str) + "|" + arm.conversion.astype(str)).to_numpy()
        ia, ib = next(inner_cv(random_state=42).split(np.zeros(len(arm)), arm_strata))
        val, fb, _, _, _ = um._tune_single_arm_linear(arm.iloc[ia], "conversion", 42)
        assert fb.stats["n_fit"] == len(ia)
        assert val in [0.01, 0.1, 1, 10]


@pytest.mark.integration
def test_single_arm_models_have_no_duplicate_treatment_columns(dev):
    arm = dev[dev.t == 0].reset_index(drop=True)
    X = FeatureBuilder("A").fit(arm).transform(arm)
    assert not [c for c in X.columns if "T_Mens" in c or "T_Womens" in c or "_x_T_" in c]
    assert not FORBIDDEN_FEATURES.intersection(X.columns)
    diag = feature_diagnostics(X)
    assert diag["duplicate_column_pairs"] == [] and diag["linear_dependence_count"] == 0


@pytest.mark.integration
def test_feature_versions_have_no_duplicate_or_constant_columns(dev):
    tr = dev.iloc[:40960]
    audit = pd.read_csv(ROOT / "reports" / "phase5a_1_feature_audit.csv")
    assert len(audit) == 3
    for v in FEATURE_VERSIONS:
        X = FeatureBuilder(v).fit(tr).transform(tr)
        d = feature_diagnostics(X)
        assert d["pass"] and d["linear_dependence_count"] == 0
        row = audit[audit.feature_version == v].iloc[0]
        assert row.n_features == X.shape[1]
        assert row.duplicate_column_pairs == "[]"
        assert row.constant_columns == "[]"
        assert "is_multichannel" not in X.columns
        assert "channel_Multichannel" in X.columns
    # A and C share identical control columns (channel/zip/preference)
    xa = FeatureBuilder("A").fit(tr).transform(tr)
    xc = FeatureBuilder("C").fit(tr).transform(tr)
    shared = [c for c in xa.columns if c not in ("recency_z", "log_history_z")]
    assert shared == [c for c in xc.columns if not c.startswith("spline_")]
    assert np.allclose(xa[shared].to_numpy(), xc[shared].to_numpy())


@pytest.mark.integration
def test_oof_unique_complete_and_three_arm_consistency(dev, oof):
    assert set(oof.row_id.unique()) == set(dev.row_id)
    assert len(oof) == 12 * len(dev)
    assert oof.groupby(["model_name", "target"]).ngroups == 12
    assert oof.duplicated(["row_id", "model_name", "target"]).sum() == 0
    assert not oof[["mu_control", "mu_mens", "mu_womens",
                    "tau_mens", "tau_womens", "tau_mens_vs_womens"]].isna().any().any()
    assert np.allclose(oof.tau_mens, oof.mu_mens - oof.mu_control)
    assert np.allclose(oof.tau_womens, oof.mu_womens - oof.mu_control)
    assert np.allclose(oof.tau_mens_vs_womens, oof.mu_mens - oof.mu_womens)
    assert (oof[["mu_control", "mu_mens", "mu_womens"]]
            [oof.target != "spend"] >= 0).all().all()
    assert (oof[["mu_control", "mu_mens", "mu_womens"]]
            [oof.target != "spend"] <= 1).all().all()
    assert (oof[["mu_control", "mu_mens", "mu_womens"]]
            [oof.target != "spend"] <= 1).all().all()
    # Linear Ridge models may produce small negative spend predictions; kept raw (not silently clipped)
    assert np.allclose(oof.mu_control_nonneg, np.clip(oof.mu_control, 0, None))
    assert np.allclose(oof.mu_mens_nonneg, np.clip(oof.mu_mens, 0, None))
    assert np.allclose(oof.mu_womens_nonneg, np.clip(oof.mu_womens, 0, None))
    m7 = oof[oof.model_name.str.startswith("M7-")]
    assert (m7[["mu_control", "mu_mens", "mu_womens"]] >= 0).all().all()
    for (name, target), g in oof.groupby(["model_name", "target"]):
        aligned = g.set_index("row_id").loc[dev.row_id]
        assert (aligned.actual_treatment.to_numpy() == dev.t.to_numpy()).all()
        assert np.allclose(aligned.actual_outcome.to_numpy(), dev[target].to_numpy())


@pytest.mark.integration
def test_m4p_leaves_treatment_main_effects_unpenalized(dev):
    """On synthetic data with pure treatment effects and noise X, gamma must match arm means."""
    rng = np.random.default_rng(7)
    n = 6000
    t = rng.integers(0, 3, size=n)
    y = 0.5 + 2.0 * (t == 1) + 0.8 * (t == 2) + rng.normal(0, 0.1, size=n)
    syn = dev.iloc[:n].copy()
    syn["spend"] = y
    syn["t"] = t
    syn["segment"] = np.where(t == 0, "No E-Mail", np.where(t == 1, "Mens E-Mail", "Womens E-Mail"))
    syn["conversion"] = (syn.spend > 0).astype(int)
    gamma = np.linalg.lstsq(np.column_stack([np.ones(n), (t == 1).astype(float),
                                             (t == 2).astype(float)]), y, rcond=None)[0]
    fit = um._fit_m4p(syn, "A", 10000, 1000000, 42)
    _, g_fit, ridge, _ = fit
    assert np.allclose(g_fit, gamma, atol=1e-8)
    assert np.max(np.abs(ridge.coef_)) < 0.1  # strong shrinkage on X and interactions
    mu = np.column_stack(um._predict_m4p(fit, syn))
    assert np.allclose(mu.mean(axis=0), gamma[0] + np.array([0, gamma[1], gamma[2]]), atol=0.1)


@pytest.mark.integration
def test_two_part_stage2_uses_only_positive_spend_records(dev):
    counts = pd.read_csv(ROOT / "reports" / "phase5b_2_twopart_positive_counts.csv")
    folds = pd.read_csv(ROOT / "data" / "processed" / "dev_fold_indices.csv").fold_id.to_numpy()
    for r in counts.itertuples():
        tr = dev.loc[folds != r.fold_id]
        assert r.n_pos_train == int(tr.conversion.sum())
        assert r.n_pos_train == r.n_pos_train_T0 + r.n_pos_train_T1 + r.n_pos_train_T2
        assert r.n_pos_train_T0 == int(tr.loc[tr.t == 0, "conversion"].sum())
        assert r.global_positive_mean > 0
