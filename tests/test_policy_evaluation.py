"""Phase 5B automated tests: IPW/DR formula, fixed-policy sanity, discipline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import policy_evaluation as pe  # noqa: E402
from features import load_dev_frame  # noqa: E402


@pytest.fixture(scope="module")
def dev():
    return load_dev_frame()


@pytest.mark.unit
def test_ipw_dr_hand_calculation():
    """Hand-crafted 6-row example with known propensity 1/3."""
    t = np.array([0, 1, 2, 0, 1, 2])
    y = np.array([1.0, 4.0, 2.0, 3.0, 6.0, 5.0])
    mu = np.array([
        [1.0, 2.0, 3.0], [2.0, 5.0, 4.0], [3.0, 4.0, 6.0],
        [1.5, 2.5, 3.5], [2.5, 5.5, 4.5], [3.5, 4.5, 6.5],
    ], dtype=float)
    pi = np.array([0, 1, 1, 0, 2, 2])
    got = pe.policy_value_components(t, y, mu, pi, e=1 / 3)
    idx = np.arange(len(t))
    matched = (t == pi).astype(float)
    exp_ipw = np.mean(matched * y / (1 / 3))
    exp_dr = np.mean(mu[idx, pi] + matched * (y - mu[idx, t]) / (1 / 3))
    assert np.isclose(got["v_ipw"], exp_ipw)
    assert np.isclose(got["v_dr"], exp_dr)
    assert got["n_matched"] == int(matched.sum())
    assert got["n_matched_conversions"] == int(np.sum((matched == 1) & (y > 0)))
    assert np.isclose(got["matched_spend_sum"], np.sum(matched * y))
    assert np.isclose(got["shares"][0], np.mean(pi == 0))


@pytest.mark.integration
def test_m1_benchmark_uses_training_fold_means_only(dev):
    m1 = pd.read_parquet(ROOT / "reports" / "phase5a_1_m1_baseline_oof.parquet")
    folds = pd.read_csv(ROOT / "data" / "processed" / "dev_fold_indices.csv").fold_id.to_numpy()
    s = m1[m1.target == "spend"]
    for k in range(5):
        tr = dev.loc[folds != k]
        va = dev.loc[folds == k]
        sub = s[s.fold_id == k].set_index("row_id").loc[va.row_id]
        exp = va.t.map({t: tr.loc[tr.t == t, "spend"].mean() for t in (0, 1, 2)}).to_numpy()
        assert np.allclose(sub.pred_m1.to_numpy(), exp)
    assert np.isclose(np.sqrt(np.mean((s.pred_m1 - s.actual_outcome) ** 2)), 14.7534726448, atol=1e-6)


@pytest.mark.integration
def test_fixed_policy_values_match_arm_means(dev):
    pol = pd.read_csv(ROOT / "reports" / "phase5b_policy_values.csv")
    y = dev.spend.to_numpy(dtype=float)
    t = dev.t.to_numpy(dtype=int)
    for s, arm in [("P0", 0), ("P1", 1), ("P2", 2)]:
        row = pol[(pol.strategy == s) & (pol.model_name == "shared")].iloc[0]
        exp_ipw = 3.0 * y[t == arm].sum() / len(y)
        assert np.isclose(row.v_ipw, exp_ipw, atol=1e-9)
        assert abs(row.v_dr - row.v_ipw) < 0.05
        assert row.action_share_T0 == (1.0 if arm == 0 else 0.0)
        assert row.action_share_T1 == (1.0 if arm == 1 else 0.0)
        assert row.action_share_T2 == (1.0 if arm == 2 else 0.0)


@pytest.mark.integration
def test_policy_actions_only_0_1_2_and_p3_fixed(dev):
    oof = pd.read_parquet(ROOT / "reports" / "phase5b_oof_predictions.parquet")
    g = oof[(oof.model_name == "M4-P_A_spend") & (oof.target == "spend")].set_index("row_id").loc[dev.row_id]
    mu_s = g[["mu_control", "mu_mens", "mu_womens"]].to_numpy(dtype=float)
    base = pd.read_parquet(ROOT / "reports" / "phase5a_oof_predictions.parquet")
    c = base[base.model_name == pe.CONV_MODEL].set_index("row_id").loc[dev.row_id]
    mu_c = c[["mu_control", "mu_mens", "mu_womens"]].to_numpy(dtype=float)
    acts = pe.build_strategy_actions(dev, mu_s, mu_c, "M4-P_A_spend")
    assert set(acts.keys()) == set(pe.STRATEGIES)
    for a in acts.values():
        assert set(np.unique(a)).issubset({0, 1, 2})
        assert len(a) == len(dev)
    p3 = acts["P3"]
    assert (p3[(dev.mens == 1) & (dev.womens == 0)] == 1).all()
    assert (p3[(dev.mens == 0) & (dev.womens == 1)] == 2).all()
    assert (p3[(dev.mens == 1) & (dev.womens == 1)] == 1).all()


@pytest.mark.integration
def test_binary_uplift_auuc_direction(dev):
    rng = np.random.default_rng(3)
    n = 6000
    t = rng.integers(0, 3, size=n)
    tau = rng.normal(0, 0.5, size=n)
    y = rng.normal(0, 1, size=n) + tau * (t == 1)
    rec, curve = pe.binary_uplift_metrics(y, t, tau, t_hi=1)
    assert rec["n"] == int(np.sum((t == 0) | (t == 1)))
    assert rec["auuc"] > 0.1
    assert rec["top20_actual_uplift"] > rec["top50_actual_uplift"] / 2
    assert (curve["random_baseline"] == 0).all()
    # Null effect: sorted on independent noise -> AUUC near 0
    rec0, _ = pe.binary_uplift_metrics(y, t, rng.normal(0, 1, size=n), t_hi=1)
    assert abs(rec0["auuc"]) < 0.3


@pytest.mark.integration
def test_test_set_never_used_in_phase5b(dev):
    sp = pd.read_csv(ROOT / "data" / "processed" / "split_indices.csv")
    test_ids = set(sp.loc[sp.split == "test", "row_id"].to_numpy())
    config = json.loads((ROOT / "data" / "processed" / "split_config.json").read_text(encoding="utf-8"))
    assert config["dev_n"] == 51200 and config["test_n"] == 12800
    for fname in ["phase5b_oof_predictions.parquet", "phase5a_1_m1_baseline_oof.parquet",
                  "phase5a_baseline_rankings.parquet"]:
        path = ROOT / "reports" / fname
        df = pd.read_parquet(path)
        assert not (set(df.row_id.unique()) & test_ids)
    curves = pd.read_csv(ROOT / "reports" / "phase5b_uplift_curves.csv")
    assert curves.fraction.between(0, 1).all()
    res = json.loads((ROOT / "reports" / "phase5b_results.json").read_text(encoding="utf-8"))
    assert res["test_locked"] is True and res["test_n"] == 12800
