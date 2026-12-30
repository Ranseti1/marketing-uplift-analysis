"""Phase 5B.1 automated regression tests for policy diagnostics and fold ranking.

Run: python -m pytest tests/test_policy_diagnostics.py
Dev set only; test split never loaded.
"""
from __future__ import annotations

import pytest

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import load_dev_frame  # noqa: E402
from policy_evaluation import DR_MAIN_MODEL, policy_value_components  # noqa: E402
from policy_diagnostics import (build_all_actions, load_assets,  # noqa: E402
                                policy_disagreement, policy_similarity)

REPORTS = ROOT / "reports"


@pytest.mark.integration
def test_policy_disagreement_benchmarks_and_zero_on_unchanged():
    dev = load_dev_frame()
    oof, policies, fold_id, mu_conv, mu_by_model = load_assets(dev)
    actions = build_all_actions(dev, mu_conv, mu_by_model)
    disagree = policy_disagreement(dev, policies, actions, mu_by_model[DR_MAIN_MODEL])
    csv = pd.read_csv(REPORTS / "phase5b_1_policy_disagreement.csv")
    assert len(csv) == len(policies) - 3 == 25
    bench = {("M4-P_A_spend", "P5"): (381, 1, 2),
             ("M4-P_C_spend", "P5"): (0, 0, 0),
             ("M6-L_A_spend", "P5"): (2513, 10, 7),
             ("M7-A_TwoPart", "P5"): (7487, 40, 29)}
    for (m, s), (n_ch, e1, e2) in bench.items():
        r = csv[(csv.model_name == m) & (csv.strategy == s)].iloc[0]
        assert (r.n_changed, r.p1_actual_purchases_changed,
                r.candidate_actual_purchases_changed) == (n_ch, e1, e2)
    # P0-2 purchase count correction
    p = policies.set_index(["model_name", "strategy"])
    assert int(p.loc[("shared", "P3"), "n_matched_conversions"]) == 205
    assert int(p.loc[("M4-P_A_spend", "P5"), "n_matched_conversions"]) == 215
    assert int(p.loc[("M6-L_A_spend", "P5"), "n_matched_conversions"]) == 211
    assert int(p.loc[("M7-B_TwoPart", "P5"), "n_matched_conversions"]) == 202
    assert int(p.loc[("M6-T_HGB_spend", "P5"), "n_matched_conversions"]) == 200
    # Pairwise DR difference is zero where actions match
    t, y = dev.t.to_numpy(int), dev.spend.to_numpy(float)
    dr1 = policy_value_components(t, y, mu_by_model[DR_MAIN_MODEL], actions["P1"])["dr_i"]
    for label in ["M4-P_A_spend:P5", "M7-A_TwoPart:P5", "P3"]:
        ch = actions[label] != actions["P1"]
        dr = policy_value_components(t, y, mu_by_model[DR_MAIN_MODEL], actions[label])["dr_i"]
        assert np.max(np.abs((dr - dr1)[~ch])) < 1e-12


@pytest.mark.integration
def test_policy_similarity_equivalence_and_unique_count():
    dev = load_dev_frame()
    _, _, _, mu_conv, mu_by_model = load_assets(dev)
    actions = build_all_actions(dev, mu_conv, mu_by_model)
    mat, pairs, checks = policy_similarity(actions)
    assert mat.shape == (28, 28)
    assert np.allclose(mat.to_numpy(), mat.to_numpy().T)
    assert np.allclose(np.diag(mat.to_numpy()), 1.0)
    assert checks["all_p4_identical"] and checks["m7a_p4_equals_p5"]
    assert checks["m4pc_p5_equals_p1"] and checks["n_unique_action_vectors"] == 15
    out = json.loads((REPORTS / "phase5b_1_results.json").read_text(encoding="utf-8"))
    assert out["similarity_checks"] == checks
    assert len(pairs) == 28 * 27 // 2


@pytest.mark.portfolio
def test_fold_ranking_sensitivity_and_tie_rules():
    fr = pd.read_csv(REPORTS / "phase5b_1_fold_ranking.csv")
    base = pd.read_csv(REPORTS / "phase5b_uplift_metrics.csv")
    assert len(fr) == 16
    for r in fr.itertuples():
        b = base[(base.model_name == r.model_name) &
                 (base.comparison == r.comparison) & (base.target == "spend")].iloc[0]
        assert abs(r.global_auuc - b.auuc) < 1e-12
        assert 0 <= r.tie_share <= 1 and 0 <= r.n_folds_positive_auuc <= 5
        assert "AUUC=mean" in r.auuc_formula and "mergesort" in r.rank_rule
    p = fr[(fr.comparison == "Mens-No E-Mail")].set_index("model_name")
    assert abs(p.loc["M4-P_A_spend", "fold_percentile_auuc"] - (-0.001143)) < 1e-4
    assert abs(p.loc["M7-C_TwoPart", "fold_percentile_auuc"] - 0.004810) < 1e-4
    assert p.loc["M5_HGB_spend", "tie_share"] > 0.99


@pytest.mark.integration
def test_generated_report_tables_match_csv():
    gen = (REPORTS / "phase5b_1_generated_tables.md").read_text(encoding="utf-8")
    rep = (REPORTS / "phase5b_modeling_report.md").read_text(encoding="utf-8")
    corr = (REPORTS / "phase5b_1_corrections.md").read_text(encoding="utf-8")
    gen_report_part = gen.split("## P0-1 稳定性修正前后对照")[0]
    for line in gen_report_part.splitlines():
        if line.startswith("| "):
            assert line in rep, f"Generated table row missing from report: {line}"
    for line in gen.splitlines():
        if line.startswith("| "):
            assert line in corr, f"Generated table row missing from corrections: {line}"
    assert "<!-- AUTO_TABLE:PURCHASE_COUNTS:END -->" in rep
    assert "<!-- AUTO_TABLE:DISAGREEMENT:END -->" in rep
    assert (ROOT / "docs" / "phase6_validation_plan.md").exists()
    split = pd.read_csv(ROOT / "data" / "processed" / "split_indices.csv")
    test_ids = set(split.loc[split.split == "test", "row_id"])
    for fname in ["phase5b_1_policy_disagreement.csv", "phase5b_1_fold_ranking.csv"]:
        df = pd.read_csv(REPORTS / fname)
        if "row_id" in df.columns:
            assert not (set(df.row_id.unique()) & test_ids)
    # Phase 6 completed: report exists; step A frozen predictions cover exactly the 12,800 test rows
    assert (ROOT / "reports" / "phase6_validation_report.md").exists()
    frozen = pd.read_parquet(REPORTS / "phase6_frozen_predictions.parquet")
    assert set(frozen.row_id.unique()) == test_ids
