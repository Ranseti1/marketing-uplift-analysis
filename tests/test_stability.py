"""Phase 5B.1 automated regression tests for full-pipeline stability repair.

Run: python -m pytest tests/test_stability.py
Dev set only; test split never loaded.
"""
from __future__ import annotations

import pytest

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import load_dev_frame  # noqa: E402

REPORTS = ROOT / "reports"


@pytest.mark.integration
def test_stage1_predictions_are_retrained_per_seed():
    dev = load_dev_frame()
    s1 = pd.read_parquet(REPORTS / "phase5b_1_stability_stage1.parquet")
    assert len(s1) == 3 * len(dev) == 153600
    assert set(s1.seed.unique()) == {42, 2024, 7}
    assert not s1.duplicated(["seed", "row_id"]).any()
    assert set(s1.row_id.unique()) == set(dev.row_id)
    assert s1.groupby(["seed", "fold_id"]).size().eq(10240).all()
    p = s1[["p_control", "p_mens", "p_womens"]].to_numpy()
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    # Different seeds must produce genuinely different stage-1 predictions
    a = s1[s1.seed == 42].set_index("row_id").sort_index()
    b = s1[s1.seed == 2024].set_index("row_id").sort_index()
    diff = np.abs(a.p_mens.to_numpy() - b.p_mens.to_numpy())
    assert diff.max() > 0.01 and diff.mean() > 1e-4
    split = pd.read_csv(ROOT / "data" / "processed" / "split_indices.csv")
    assert not (set(s1.row_id) & set(split.loc[split.split == "test", "row_id"]))


@pytest.mark.portfolio
def test_corrected_stability_summary_scope_and_values():
    s = pd.read_csv(REPORTS / "phase5b_1_stability_summary.csv")
    assert len(s) == 8 and set(s.stability_scope) == {"fixed_hyperparameters_full_pipeline_refit"}
    assert s.tau_spearman_mean.notna().all()
    assert s.action_agreement_p5_mean.notna().all() and s.action_agreement_p6_mean.notna().all()
    m7a = s[s.model_name == "M7-A_TwoPart"].iloc[0]
    # Old buggy reuse gave 0.9994 / 0.9571 / 1.0000 / SD 0.0002
    assert 0.80 < m7a.tau_pearson_mean < 0.95
    assert 0.70 < m7a.tau_spearman_mean < 0.90
    assert m7a.top20_jaccard_mean < 0.70
    assert m7a.action_agreement_p5_mean < 0.98
    assert m7a.v_dr_p6_sd > 0.02
    assert m7a.top_bottom_gap_mean < 0
    # Legacy filenames synchronized with corrected run
    legacy = pd.read_csv(REPORTS / "phase5b_stability_summary.csv")
    assert np.allclose(legacy.tau_pearson_mean, s.tau_pearson_mean)


@pytest.mark.portfolio
def test_before_fix_archive_and_per_seed_rows():
    before = pd.read_csv(REPORTS / "phase5b_before_stability_fix" / "phase5b_stability_summary.csv")
    after = pd.read_csv(REPORTS / "phase5b_1_stability_summary.csv")
    b = before[before.model_name == "M7-A_TwoPart"].iloc[0]
    a = after[after.model_name == "M7-A_TwoPart"].iloc[0]
    assert abs(b.tau_pearson_mean - 0.999355) < 1e-4
    assert a.tau_pearson_mean < b.tau_pearson_mean - 0.08
    rows = pd.read_csv(REPORTS / "phase5b_1_stability.csv")
    assert len(rows) == 24
    assert rows.groupby("model_name").seed.nunique().eq(3).all()
    assert np.isfinite(rows[["v_dr_p5", "v_dr_p6", "top_bottom_gap"]].to_numpy()).all()
