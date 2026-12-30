"""Phase 6 automated assertions: frozen models, step A/B separation, pre-registered outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from phase6_validation import holm  # noqa: E402

REPORTS = ROOT / "reports"


@pytest.fixture(scope="module")
def phase6_data():
    return {
        "manifest": json.loads((REPORTS / "phase6_model_manifest.json").read_text(encoding="utf-8")),
        "step_a": json.loads((REPORTS / "phase6_frozen_step_summary.json").read_text(encoding="utf-8")),
        "results": json.loads((REPORTS / "phase6_results.json").read_text(encoding="utf-8")),
        "a": pd.read_csv(REPORTS / "phase6_full_marketing.csv"),
        "b": pd.read_csv(REPORTS / "phase6_budget_strategies.csv"),
        "c": pd.read_csv(REPORTS / "phase6_dynamic_policy.csv"),
        "comp": pd.read_csv(REPORTS / "phase6_comparisons.csv"),
        "rob": pd.read_csv(REPORTS / "phase6_robustness.csv"),
        "ov": pd.read_csv(REPORTS / "phase6_policy_overlap.csv"),
    }


@pytest.mark.portfolio
def test_manifest_frozen_params_and_feature_a(phase6_data):
    m = phase6_data["manifest"]
    assert m["data_version"]["dev_n"] == 51200 and m["data_version"]["test_n"] == 12800
    assert m["data_version"]["dev_conversions"] == 463
    assert m["feature_set_A"]["n_features"] == 9
    assert m["feature_set_A"]["columns"] == [
        "recency_z", "log_history_z", "mens", "womens", "newbie",
        "channel_Phone", "channel_Multichannel", "zip_Urban", "zip_Rural"]
    assert m["feature_set_A"]["interaction_design_columns"] == 29
    assert m["random_seed"] == 42
    assert set(m["models"]) == {"M3_LogitInteract_A_conversion", "M4-P_A_spend",
                                "M7-A_TwoPart", "M6-L_A_spend"}
    assert m["models"]["M3_LogitInteract_A_conversion"]["params"] == {"C": 0.1}
    assert m["models"]["M4-P_A_spend"]["params"]["alpha_base"] == 1000
    assert m["models"]["M4-P_A_spend"]["params"]["alpha_int"] == 1000000
    assert m["models"]["M6-L_A_spend"]["params"]["alpha_by_arm"] == {"0": 3000, "1": 100000, "2": 30000}
    assert abs(m["models"]["M7-A_TwoPart"]["params"]["global_positive_mean"] - 113.82876889848812) < 1e-9
    assert "two-step" in m["models"]["M4-P_A_spend"]["implementation"]


@pytest.fixture(scope="module")
def frozen_artifacts():
    return {
        "pred": pd.read_parquet(REPORTS / "phase6_frozen_predictions.parquet"),
        "act": pd.read_parquet(REPORTS / "phase6_frozen_policy_actions.parquet"),
    }


@pytest.mark.integration
def test_step_a_isolation_and_frozen_shapes(phase6_data, frozen_artifacts):
    p, a, s = frozen_artifacts["pred"], frozen_artifacts["act"], phase6_data["step_a"]
    assert len(p) == len(a) == 12800
    assert p.row_id.is_unique and (p.row_id.to_numpy() == a.row_id.to_numpy()).all()
    assert p.notna().all().all() and a.notna().all().all()
    for k in ("conv_p0", "conv_p1", "conv_p2"):
        assert ((p[k] >= 0) & (p[k] <= 1)).all()
    for prefix in ("m4p", "m7a", "m6l"):
        assert np.allclose(p[f"{prefix}_tau_mens"], p[f"{prefix}_mu1"] - p[f"{prefix}_mu0"])
        assert np.allclose(p[f"{prefix}_tau_womens"], p[f"{prefix}_mu2"] - p[f"{prefix}_mu0"])
    assert np.allclose(p.m7a_mu0, p.conv_p0 * 113.82876889848812)
    assert s["outcome_columns_loaded"] == []
    for col in ("segment", "visit", "conversion", "spend"):
        assert col not in s["data_columns_loaded"]
    for q, k in [(10, 1280), (20, 2560), (30, 3840), (50, 6400)]:
        for strat in ("B1", "B2", "B3", "B4-A", "B4-B", "B4-C"):
            assert int(a[f"sel__{strat}__q{q}"].sum()) == k


@pytest.mark.portfolio
def test_results_counts_and_b0_analytic(phase6_data):
    r = phase6_data["results"]
    assert r["n_test"] == 12800 and r["test_conversions"] == 115
    assert r["test_conversions_by_arm"] == {"0": 24, "1": 53, "2": 38}
    assert sum(r["test_arm_counts"].values()) == 12800
    p0, p1 = r["v_dr_p0"], r["v_dr_p1"]
    assert abs(r["b0_analytic_q20"] - (0.2 * p1 + 0.8 * p0)) < 1e-9
    assert r["b0_random_aux_q20"]["n_draws"] == 200
    assert "not a statistical CI" in r["b0_random_aux_q20"]["note"]


@pytest.mark.portfolio
def test_holm_and_primary_families(phase6_data):
    adj = holm([0.01, 0.04, 0.03, 0.5])
    assert np.all(np.diff(adj) >= -1e-12)
    assert np.all(adj >= np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.all(adj <= 1.0)
    comp = phase6_data["comp"]
    for fam in ("A_primary", "B_primary_B4_vs_B1", "C_primary_P6_vs_P1"):
        assert int((comp.family == fam).sum()) == 3
        assert comp[comp.family == fam].p_holm.notna().all()
    assert comp.p_holm.notna().all()
    assert (comp[comp.family == "A_primary"].strategy_b == "P1").all()
    assert (comp[comp.family == "B_primary_B4_vs_B1"].strategy_b == "B1__q20").all()
    assert (comp[comp.family == "C_primary_P6_vs_P1"].strategy_b == "P1").all()


@pytest.mark.portfolio
def test_robustness_and_bootstrap(phase6_data):
    rob = phase6_data["rob"]
    assert len(rob) == 9
    assert rob.boot_ci_low.notna().all() and rob.boot_ci_high.notna().all()
    assert (rob.boot_ci_low <= rob.boot_ci_high).all()
    assert (rob.ci_low <= rob.ci_high).all()
    assert rob[["diff_dr_weighted", "diff_dr_sensitivity", "diff_ipw"]].notna().all().all()
    boot = pd.read_csv(REPORTS / "phase6_bootstrap.csv")
    assert len(boot) == 9 and (boot.n_boot == 5000).all() and (boot.seed == 42).all()


@pytest.mark.integration
def test_report_and_deliverables(phase6_data):
    rep = (REPORTS / "phase6_validation_report.md").read_text(encoding="utf-8")
    for i in range(1, 11):
        assert f"{i}. **" in rep
    assert "Fig33" in rep or "停止条件" in rep
    for fn in ("phase6_model_manifest.json", "phase6_frozen_predictions.parquet",
               "phase6_frozen_policy_actions.parquet", "phase6_full_marketing.csv",
               "phase6_budget_strategies.csv", "phase6_dynamic_policy.csv",
               "phase6_policy_overlap.csv", "phase6_robustness.csv",
               "phase6_results.json", "phase6_validation_report.md",
               "phase6_comparisons.csv", "phase6_bootstrap.csv"):
        assert (REPORTS / fn).exists(), fn
    for fig in range(33, 39):
        assert (ROOT / "assets" / f"fig{fig}_").parent.exists()
    assert len(list((ROOT / "assets").glob("fig3[3-8]_*.png"))) == 6
    assert len(list((ROOT / "assets").glob("fig3[3-8]_*.svg"))) == 6
    assert (ROOT / "notebooks" / "06_holdout_validation.ipynb").exists()
