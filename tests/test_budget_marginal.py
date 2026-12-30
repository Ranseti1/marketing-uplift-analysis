"""Phase 7 task 7 assertions: B1 budget expansion marginal returns & additivity."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))
from budget_marginal_analysis import Q_STEPS, compute_bands  # noqa: E402
from profit_analysis import C_GRID, G_GRID, N_TEST, delta_profit  # noqa: E402


@pytest.fixture(scope="module")
def bands():
    return compute_bands()


@pytest.mark.integration
def test_band_sizes_and_monotonic_nesting(bands):
    df_bands, _, _ = bands
    assert len(df_bands) == 5
    assert np.allclose(df_bands.q_from.to_numpy(), Q_STEPS[:-1])
    assert np.allclose(df_bands.q_to.to_numpy(), Q_STEPS[1:])
    assert np.allclose(df_bands.added_sends.to_numpy(), [1280, 1280, 1280, 2560, 6400])
    assert int(df_bands.added_sends.sum()) == N_TEST
    assert (df_bands.new_history_mean.to_numpy()[:-1] > df_bands.new_history_mean.to_numpy()[1:]).all()


@pytest.mark.integration
def test_marginal_revenue_and_ci(bands):
    df_bands, _, _ = bands
    expected_mr = [2.621228, 2.346632, 0.979425, -0.216733, -0.160317]
    assert np.allclose(df_bands.marginal_revenue_per_send, expected_mr, atol=1e-5)
    assert (df_bands.ci_low_marginal_revenue < df_bands.marginal_revenue_per_send).all()
    assert (df_bands.marginal_revenue_per_send < df_bands.ci_high_marginal_revenue).all()
    assert df_bands.iloc[2:].ci_low_marginal_revenue.lt(0).all()
    assert df_bands.iloc[2:].ci_high_marginal_revenue.gt(0).all()
    assert (df_bands.new_purchases_t0 + df_bands.new_purchases_t1 + df_bands.new_purchases_t2 > 0).all()


@pytest.mark.integration
def test_marginal_profit_additivity(bands):
    """Sum of dq*MP across all five bands equals total dProfit(P1,P0) for every (g,c)."""
    _, df_scen, _ = bands
    assert len(df_scen) == 5 * len(G_GRID) * len(C_GRID) == 60
    assert df_scen.exploratory.all()
    for g in G_GRID:
        for c in C_GRID:
            sub = df_scen[(np.isclose(df_scen.g, g)) & (np.isclose(df_scen.c, c))]
            d_rev = sub.v_to.iloc[-1] - sub.v_from.iloc[0]
            assert abs(np.sum(sub.dq * sub.marginal_revenue_per_send) - d_rev) < 1e-9
            assert abs(np.sum(sub.dq * sub.marginal_profit_per_send) -
                       delta_profit(g, d_rev, c, 1.0, 0.0)) < 1e-9


@pytest.mark.integration
def test_saved_marginal_csv_matches(bands):
    _, df_scen, _ = bands
    saved = pd.read_csv(REPORTS / "phase7_marginal_returns.csv")
    assert len(saved) == len(df_scen) == 60
    assert np.allclose(saved.marginal_revenue_per_send, df_scen.marginal_revenue_per_send)
    assert np.allclose(saved.marginal_profit_per_send, df_scen.marginal_profit_per_send)
