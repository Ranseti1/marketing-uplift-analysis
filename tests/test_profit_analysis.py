"""Phase 7 profit analysis assertions: formulas, baselines, break-even, frozen hashes."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))
from profit_analysis import (  # noqa: E402
    C_GRID, FROZEN_HASH_FILES, G_GRID, N_TEST, Q_GRID,
    breakeven_cost, breakeven_margin, delta_cost, delta_profit,
    frozen_sha256, pair_breakeven_cost, profit_ci, profit_per_1000, roi,
)


@pytest.fixture(scope="module")
def data():
    return {
        "res": json.loads((REPORTS / "phase7_results.json").read_text(encoding="utf-8")),
        "scen": pd.read_csv(REPORTS / "phase7_profit_scenarios.csv"),
        "be": pd.read_csv(REPORTS / "phase7_break_even.csv"),
        "top20": pd.read_csv(REPORTS / "phase7_top20_vs_full.csv"),
        "inv": pd.read_csv(REPORTS / "phase7_model_investment_value.csv"),
    }


@pytest.mark.unit
def test_zero_email_cost(data):
    """Zero marginal cost: profit = g*delta_revenue, no send cost savings."""
    sub = data["scen"][(data["scen"].scenario == "B_budget") &
                       (np.isclose(data["scen"].c, 0.0))]
    assert len(sub) > 0
    assert np.allclose(sub.delta_cost, 0.0)
    assert np.allclose(sub.delta_profit, sub.g * sub.delta_revenue)
    assert np.allclose(sub.total_profit, N_TEST * sub.delta_profit)


@pytest.mark.unit
def test_zero_send_share():
    """q_A = 0 (P0): profit_per_1000 and c* are N/A (NaN), ROI N/A."""
    assert np.isnan(profit_per_1000(0.4, 0.0, 0.0, 0.05))
    assert np.isnan(breakeven_cost(0.4, 0.5, 0.0))
    assert np.isnan(roi(0.4, 0.0, 0.0, 0.0))


@pytest.mark.unit
def test_same_budget_cost_cancellation(data):
    """At equal q, email cost and uniform positive margin do not change profit ordering."""
    b20 = data["scen"][(data["scen"].scenario == "B_budget") &
                       (np.isclose(data["scen"].budget_share, 0.2)) &
                       (data["scen"].baseline == "P0")]
    b20_c05 = b20[np.isclose(b20.c, 0.05)]
    assert np.allclose(b20_c05.delta_cost.to_numpy(), 0.0100)  # 0.05 * 0.2
    for (g, c), sub in b20.groupby(["g", "c"]):
        order_profit = sub.sort_values("delta_profit").strategy.tolist()
        order_revenue = sub.sort_values("delta_revenue").strategy.tolist()
        assert order_profit == order_revenue
        assert np.allclose(sub.delta_profit, g * sub.delta_revenue - c * 0.2)
    # Cost differences between two equal-q strategies are exactly zero
    a = b20[(np.isclose(b20.g, 0.4)) & (np.isclose(b20.c, 0.05))]
    assert abs(delta_cost(0.05, 0.2, 0.2)) < 1e-12


@pytest.mark.unit
def test_100pct_budget_degenerates_to_p1(data):
    assert np.isclose(data["res"]["v_p1"], 1.318366, atol=1e-6)
    q100 = data["scen"][(data["scen"].scenario == "B_budget") &
                        (np.isclose(data["scen"].budget_share, 1.0))]
    assert q100.strategy.nunique() == 7
    for base in ("P0", "B0", "B1"):
        sub = q100[q100.baseline == base]
        assert sub.v_a.nunique() == 1 and np.isclose(sub.v_a.iloc[0], data["res"]["v_p1"])
        assert np.allclose(sub.q_a, 1.0)
        if base != "P0":
            assert np.allclose(sub.delta_revenue, 0.0)
            assert np.allclose(sub.delta_profit, 0.0)


@pytest.mark.unit
def test_revenue_to_profit_conversion(data):
    """Explicit revenue/profit transformation identities."""
    top20 = data["top20"]
    assert len(top20) == 12
    assert np.allclose(top20.delta_revenue, 0.02556253, atol=1e-7)
    assert np.allclose(top20.delta_profit, 0.02556253 * top20.g + 0.8 * top20.c, atol=1e-7)
    assert np.allclose(top20.send_count_change, -10240)
    assert np.allclose(top20.send_cost_saving, 10240 * top20.c)
    assert np.allclose(top20.delta_gross_margin, top20.g * top20.delta_revenue)
    assert np.allclose(top20.total_profit_change, N_TEST * top20.delta_profit)
    assert np.allclose(top20.ci_low_profit_asymptotic,
                       top20.g * top20.ci_low_revenue_asymptotic + 0.8 * top20.c)
    assert np.allclose(top20.ci_high_profit_bootstrap,
                       top20.g * top20.ci_high_revenue_bootstrap + 0.8 * top20.c)
    assert not top20.ci_excludes_zero.any()


@pytest.mark.unit
def test_roi_division_by_zero():
    assert np.isnan(roi(0.4, 0.4712, 1.0, 0.0))
    assert np.isnan(roi(0.6, 0.2, 0.2, 0.0))
    assert np.isclose(roi(0.4, 0.4712235066807197, 1.0, 0.05),
                      (0.4 * 0.4712235066807197 - 0.05) / 0.05)
    assert np.isclose(profit_per_1000(0.4, 0.4712235066807197, 1.0, 0.05), 138.4894, atol=1e-3)


@pytest.mark.unit
def test_breakeven_formulas(data):
    dr = 0.4712235066807197
    assert np.isclose(breakeven_cost(0.4, dr, 1.0), 0.4 * dr)
    assert np.isclose(breakeven_margin(0.05, 1.0, dr), 0.05 / dr)
    assert np.isnan(breakeven_margin(0.05, 0.2, -0.1))
    assert np.isclose(pair_breakeven_cost(0.4, 1.318366, 0.847142, 1.0, 0.0), 0.4 * dr)
    assert np.isnan(pair_breakeven_cost(0.4, 1.0, 0.9, 0.2, 0.2))
    be = data["be"]
    assert len(be) >= 375  # 125 strategy-baseline-g combos (A+C=20, B=105) x 3 g
    assert (be.scenario == "A_full_marketing").any() and (be.scenario == "C_dynamic").any()
    p1 = be[(be.scenario == "A_full_marketing") & (be.strategy == "P1") &
            (np.isclose(be.g, 0.4))].iloc[0]
    assert np.isclose(p1.breakeven_cost, 0.1884894, atol=1e-5)
    assert np.isclose(p1.breakeven_cost_ci_low, 0.4 * (-0.1972684), atol=1e-5)
    assert np.isclose(p1.breakeven_cost_ci_high, 0.4 * 1.1397154, atol=1e-5)


@pytest.mark.unit
def test_profit_ci_linear_transform():
    lo, hi = profit_ci(-0.5504667, 0.6015918, 0.4, 0.05, 0.2, 1.0)
    assert np.isclose(lo, 0.4 * (-0.5504667) + 0.04)
    assert np.isclose(hi, 0.4 * 0.6015918 + 0.04)


@pytest.mark.unit
def test_b1_vs_p1_cost_direction(data):
    """B1 sends 80% fewer emails than P1, so cost difference is negative."""
    assert delta_cost(0.05, 0.2, 1.0) < 0
    assert np.isclose(delta_cost(0.05, 0.2, 1.0), -0.04)
    assert np.isclose(data["res"]["b1_vs_p1_dr"], 0.02556253, atol=1e-7)
    assert data["res"]["b1_vs_p1_boot_ci"][0] < 0 < data["res"]["b1_vs_p1_boot_ci"][1]
    assert np.isclose(delta_profit(0.4, 0.02556253, 0.05, 0.2, 1.0),
                      0.4 * 0.02556253 + 0.04, atol=1e-6)


@pytest.mark.unit
def test_model_investment_value_upper_bound(data):
    inv = data["inv"]
    assert len(inv) == 36  # 3 models x 3 g x 4 c
    assert (inv.f_star_total < 0).all()
    assert np.allclose(inv.f_star_total, N_TEST * inv.delta_profit)
    assert np.isclose(inv[(np.isclose(inv.g, 0.4)) & (np.isclose(inv.c, 0.05)) &
                          (inv.strategy == "B4-C__q20")].f_star_total.iloc[0], -2734.0938, atol=0.05)


@pytest.mark.integration
def test_frozen_files_sha256_unchanged(data):
    """Frozen model/prediction/action files must match Phase 6.1 review snapshot."""
    expected = data["res"]["frozen_sha256"]
    assert set(expected) == set(FROZEN_HASH_FILES)
    assert frozen_sha256() == expected
    for f in FROZEN_HASH_FILES:
        actual = hashlib.sha256((REPORTS / f).read_bytes()).hexdigest()
        assert actual == expected[f], f
