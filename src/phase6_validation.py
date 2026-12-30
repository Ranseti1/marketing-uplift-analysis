"""Phase 6 step B: one-time holdout validation (runs ONLY after frozen step A artifacts exist).

Loads test assignment/outcomes here for the first time, executes all pre-registered
comparisons in docs/phase6_validation_plan.md v2, writes machine-readable CSV/JSON
and the full validation report. No model refitting, no hyperparameter changes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ROOT, SEGMENT_TO_T  # noqa: E402
from phase6_predict import BUDGET_Q, STRATEGY_SCORE, top_k_by_score  # noqa: E402

REPORTS = ROOT / "reports"
E_PROB = 1.0 / 3.0
N_BOOT = 5000
BOOT_SEED = 42

MODELS = ["M4-P_A_spend", "M7-A_TwoPart", "M6-L_A_spend"]
MODEL_PREFIX = {"M4-P_A_spend": "m4p", "M7-A_TwoPart": "m7a", "M6-L_A_spend": "m6l"}
STRATEGIES_A = ["P0", "P1", "P2", "P3"] + [f"P5__{m}" for m in MODELS]
STRATEGIES_C = [f"P6__{m}" for m in MODELS]
BUDGET_STRATS = ["B0", "B1", "B2", "B3", "B4-A", "B4-B", "B4-C"]
BUDGET_B4 = {"B4-A": "M4-P_A_spend", "B4-B": "M7-A_TwoPart", "B4-C": "M6-L_A_spend"}


# ---------- statistical helpers ----------

def holm(pvals: list[float]) -> np.ndarray:
    """Holm step-down FWER adjustment returning adjusted p in original order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def paired_stat(d: np.ndarray, w: np.ndarray | None = None) -> dict:
    """Paired mean difference, normal-approx SE/CI/p; optional normalized weights."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if w is None:
        mean = float(np.mean(d))
        se = float(np.std(d, ddof=1) / np.sqrt(n))
    else:
        wn = np.asarray(w, dtype=float) * n / float(np.sum(w))
        dw = wn * d
        mean = float(np.mean(dw))
        se = float(np.std(dw, ddof=1) / np.sqrt(n))
    z = mean / se if se > 0 else 0.0
    p = float(2 * norm.sf(abs(z)))
    return {"diff": mean, "se": se, "ci_low": mean - 1.96 * se,
            "ci_high": mean + 1.96 * se, "p": p, "z": z}


def dr_components(t: np.ndarray, y: np.ndarray, mu_eval: np.ndarray,
                  pi: np.ndarray, e: float = E_PROB) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(t))
    matched = (t == pi)
    mu_pi = mu_eval[idx, pi]
    mu_t = mu_eval[idx, t]
    ipw_i = np.where(matched, y / e, 0.0)
    dr_i = mu_pi + np.where(matched, (y - mu_t) / e, 0.0)
    return ipw_i, dr_i


def action_from_selection(sel: np.ndarray) -> np.ndarray:
    return np.where(sel == 1, 1, 0).astype(int)


# ---------- data loading (step B only) ----------

def load_step_b() -> dict:
    pred = pd.read_parquet(REPORTS / "phase6_frozen_predictions.parquet")
    act = pd.read_parquet(REPORTS / "phase6_frozen_policy_actions.parquet")
    assert len(pred) == len(act) == 12800
    assert (pred.row_id.to_numpy() == act.row_id.to_numpy()).all()
    test_ids = pred.row_id.to_numpy()

    sp = pd.read_csv(ROOT / "data" / "processed" / "split_indices.csv")
    sp_test = sp.loc[sp.split == "test"].set_index("row_id").loc[test_ids].reset_index()
    assert (sp_test.row_id.to_numpy() == test_ids).all()
    t = sp_test.segment.map(SEGMENT_TO_T).to_numpy(dtype=int)
    assert set(np.unique(t)) == {0, 1, 2}
    assert abs(np.mean(t == 0) - 1 / 3) < 0.02 and abs(np.mean(t == 1) - 1 / 3) < 0.02

    raw = pd.read_csv(ROOT / "data" / "raw" / "hillstrom.csv",
                      usecols=["visit", "conversion", "spend"])
    y = raw.spend.to_numpy(dtype=float)[test_ids]
    conv = raw.conversion.to_numpy(dtype=int)[test_ids]
    visit = raw.visit.to_numpy(dtype=int)[test_ids]
    assert (sp_test.conversion.to_numpy() == conv).all()
    assert int(conv.sum()) == 115
    assert (y > 0).astype(int).sum() == 115 and ((y > 0) == (conv == 1)).all()
    assert (spend_pos := y[y > 0]).min() > 0

    pred_cols = ["row_id", "history", "recency", "conv_p0", "conv_p1", "conv_p2",
                 "m4p_mu0", "m4p_mu1", "m4p_mu2", "m7a_mu0", "m7a_mu1", "m7a_mu2",
                 "m6l_mu0", "m6l_mu1", "m6l_mu2"]
    assert set(pred_cols).issubset(pred.columns)
    mu_main = pred[["m4p_mu0", "m4p_mu1", "m4p_mu2"]].to_numpy(dtype=float)
    mu_sens = pred[["m7a_mu0", "m7a_mu1", "m7a_mu2"]].to_numpy(dtype=float)

    # Stratification weights: target population = full 64,000; w_h = N_h / n_h
    sp["stratum"] = sp.segment.astype(str) + "|" + sp.conversion.astype(str)
    pop_counts = sp.groupby("stratum").size()
    test_strata = (sp_test.segment.astype(str) + "|" + sp_test.conversion.astype(str)).to_numpy()
    test_counts = pd.Series(test_strata).value_counts()
    w = np.array([pop_counts[s] / test_counts[s] for s in test_strata], dtype=float)
    strata_codes = pd.Categorical(test_strata, categories=sorted(pop_counts.index)).codes

    # Pre-experiment preference & channel for customer profile diagnostics
    df_pre = pd.read_csv(ROOT / "data" / "raw" / "hillstrom.csv",
                         usecols=["mens", "womens", "channel"]).loc[test_ids].reset_index(drop=True)
    pref = np.where(df_pre.mens.eq(1), np.where(df_pre.womens.eq(1), "Both", "Mens Only"),
                    np.where(df_pre.womens.eq(1), "Womens Only", "Neither"))

    return {
        "pred": pred, "act": act, "test_ids": test_ids, "t": t, "y": y,
        "conv": conv, "visit": visit, "mu_main": mu_main, "mu_sens": mu_sens,
        "w": w, "strata": test_strata, "strata_codes": strata_codes,
        "pref": pref, "channel": df_pre.channel.to_numpy(),
        "history": pred.history.to_numpy(dtype=float), "recency": pred.recency.to_numpy(dtype=float),
    }


def build_actions(D: dict) -> dict[str, np.ndarray]:
    """Build every pre-registered strategy action vector (all from frozen step A)."""
    act, n = D["act"], len(D["test_ids"])
    A = {s: act[s].to_numpy(dtype=int) for s in ("P0", "P1", "P2", "P3")}
    for m in MODELS:
        A[f"P5__{m}"] = act[f"P5__{m}"].to_numpy(dtype=int)
        A[f"P6__{m}"] = act[f"P6__{m}"].to_numpy(dtype=int)
    for q in BUDGET_Q:
        A[f"B0__q{q}"] = np.zeros(n, dtype=int)  # placeholder; analytic expectation handled separately
        for s in BUDGET_STRATS[1:]:
            A[f"{s}__q{q}"] = action_from_selection(act[f"sel__{s}__q{q}"].to_numpy(dtype=int))
    ipw_p1, dr_p1_ic = dr_components(D["t"], D["y"], D["mu_main"], np.ones(n, dtype=int))
    ipw_p0, dr_p0_ic = dr_components(D["t"], D["y"], D["mu_main"], np.zeros(n, dtype=int))
    _, dr_p1_sens = dr_components(D["t"], D["y"], D["mu_sens"], np.ones(n, dtype=int))
    _, dr_p0_sens = dr_components(D["t"], D["y"], D["mu_sens"], np.zeros(n, dtype=int))
    for q in BUDGET_Q:
        share = q / 100.0
        # Per-customer DR / IPW influence of randomized reach q: q*IC(P1) + (1-q)*IC(P0)
        A[f"B0__q{q}"] = share * dr_p1_ic + (1 - share) * dr_p0_ic
        A[f"B0__q{q}_ic"] = A[f"B0__q{q}"]
        A[f"B0__q{q}_ipw_ic"] = share * ipw_p1 + (1 - share) * ipw_p0
        A[f"B0__q{q}_sens_ic"] = share * dr_p1_sens + (1 - share) * dr_p0_sens
    return A


def strategy_contributions(D: dict, A: dict, s: str) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Return (pi_or_None, dr_main_i, dr_sens_i, ipw_i) for strategy s.

    Phase 6.1 P0-1 fix: analytic randomized strategy B0_q now has exact IPW
    influence function IPW_i(B0_q) = (1-q)IPW_i(P0) + q IPW_i(P1), not zeros.
    """
    t, y = D["t"], D["y"]
    if s.startswith("B0"):
        return None, A[s], A[f"{s}_sens_ic"], A[f"{s}_ipw_ic"]
    pi = A[s]
    ipw_i, dr_i = dr_components(t, y, D["mu_main"], pi)
    _, dr_sens = dr_components(t, y, D["mu_sens"], pi)
    return pi, dr_i, dr_sens, ipw_i


def _pair_contributions(D: dict, A: dict, s: str) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Backward-compatible alias used by comparison_row()."""
    return strategy_contributions(D, A, s)


def baseline_bundle(D: dict, A: dict, s: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dr_i, ipw_i, dr_sens_i) for any baseline strategy."""
    _, dr_i, dr_sens, ipw_i = strategy_contributions(D, A, s)
    return dr_i, ipw_i, dr_sens


def add_strategy_metrics(D: dict, A: dict, name: str,
                         baselines: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
                         extra: dict | None = None) -> dict:
    """Strategy-level value and explicitly named comparisons against each baseline."""
    t, y, w = D["t"], D["y"], D["w"]
    pi, dr_i, dr_sens, ipw_i = strategy_contributions(D, A, name)
    is_b0 = name.startswith("B0")
    rec = {
        "strategy": name, "dr_eval_model": "analytic_B0" if is_b0 else "M4-P_A_spend",
        "analytic_random_policy": bool(is_b0),
        "v_dr": float(np.mean(dr_i)), "v_dr_weighted": float(np.average(dr_i, weights=w)),
        "v_ipw": float(np.mean(ipw_i)), "v_dr_sensitivity": float(np.mean(dr_sens)),
        "n_matched": np.nan if is_b0 else int(np.sum(t == pi)),
        "n_matched_conversions": np.nan if is_b0 else int(np.sum((t == pi) & (y > 0))),
        "matched_spend_sum": np.nan if is_b0 else float(np.sum(np.where(t == pi, y, 0.0))),
        "action_share_T0": np.nan if is_b0 else float(np.mean(pi == 0)),
        "action_share_T1": np.nan if is_b0 else float(np.mean(pi == 1)),
        "action_share_T2": np.nan if is_b0 else float(np.mean(pi == 2)),
    }
    for bkey, (b_dr, b_ipw, b_sens) in baselines.items():
        d = paired_stat(dr_i - b_dr)
        dw = paired_stat(dr_i - b_dr, w)
        rec[f"uplift_vs_{bkey}_dr"] = d["diff"]
        rec[f"se_vs_{bkey}"] = d["se"]
        rec[f"ci_low_vs_{bkey}"] = d["ci_low"]
        rec[f"ci_high_vs_{bkey}"] = d["ci_high"]
        rec[f"p_vs_{bkey}"] = d["p"]
        rec[f"dr_weighted_diff_vs_{bkey}"] = dw["diff"]
        rec[f"ci_low_weighted_vs_{bkey}"] = dw["ci_low"]
        rec[f"ci_high_weighted_vs_{bkey}"] = dw["ci_high"]
        rec[f"p_weighted_vs_{bkey}"] = dw["p"]
        rec[f"ipw_diff_vs_{bkey}"] = float(np.mean(ipw_i - b_ipw))
        rec[f"dr_sensitivity_diff_vs_{bkey}"] = float(np.mean(dr_sens - b_sens))
    if "p0" in baselines:
        rec["dr_se_vs_p0"] = rec["se_vs_p0"]  # legacy alias
    if extra:
        rec.update(extra)
    return rec


def comparison_row(D: dict, A: dict, family: str, a: str, b: str,
                   primary: bool, extra: dict | None = None) -> dict:
    """Paired DR/IPW/weighted/sensitivity comparison of strategy a vs b.

    Phase 6.1 P1-2: both all-changed purchases and relevant (only the two
    compared actual arms) purchase events are reported, with arm breakdown.
    """
    w, t, y = D["w"], D["t"], D["y"]
    pi_a, dr_a, dr_a_s, ipw_a = _pair_contributions(D, A, a)
    pi_b, dr_b, dr_b_s, ipw_b = _pair_contributions(D, A, b)
    main = paired_stat(dr_a - dr_b)  # unweighted conditional (main)
    weighted = paired_stat(dr_a - dr_b, w)
    ipw = paired_stat(ipw_a - ipw_b)
    sens = paired_stat(dr_a_s - dr_b_s)
    random_cmp = (pi_a is None or pi_b is None)
    changed = np.zeros(len(y), dtype=bool) if random_cmp else (pi_a != pi_b)
    if random_cmp:
        n_a = n_b = n_other = np.nan
    else:
        n_a = int(np.sum(changed & (t == pi_a) & (y > 0)))
        n_b = int(np.sum(changed & (t == pi_b) & (y > 0)))
        n_other = int(np.sum(changed & (t != pi_a) & (t != pi_b) & (y > 0)))
    n_all = int(np.sum(changed & (y > 0)))
    rec = {
        "family": family, "strategy_a": a, "strategy_b": b, "primary": primary,
        "diff_dr": main["diff"], "se_dr": main["se"],
        "ci_low": main["ci_low"], "ci_high": main["ci_high"], "p_raw": main["p"],
        "diff_dr_weighted": weighted["diff"], "ci_low_weighted": weighted["ci_low"],
        "ci_high_weighted": weighted["ci_high"], "p_weighted": weighted["p"],
        "diff_dr_sensitivity": sens["diff"],
        "ci_low_sensitivity": sens["ci_low"], "ci_high_sensitivity": sens["ci_high"],
        "p_sensitivity": sens["p"],
        "diff_ipw": ipw["diff"], "p_ipw": ipw["p"],
        "n_changed_decisions": int(changed.sum()),
        "n_changed_purchases_all": n_all,
        "n_changed_purchases_relevant": np.nan if random_cmp else n_a + n_b,
        "n_changed_purchases_policy_a": n_a,
        "n_changed_purchases_policy_b": n_b,
        "n_changed_purchases_other_arm": n_other,
        "n_changed_purchase_events": n_all,  # legacy alias for n_changed_purchases_all
        "n_matched_conv_a": np.nan if pi_a is None else int(np.sum((t == pi_a) & (y > 0))),
        "n_matched_conv_b": np.nan if pi_b is None else int(np.sum((t == pi_b) & (y > 0))),
        "identical_actions": bool(not random_cmp and np.array_equal(pi_a, pi_b)),
        "equivalent_policy_group": "",
        "contains_random_strategy": bool(random_cmp),
        "p_holm_sensitivity_pooled": np.nan,
    }
    if extra:
        rec.update(extra)
    return rec


# ---------- stratified bootstrap ----------

def stratified_bootstrap(D: dict, A: dict, pairs: list[tuple[str, str]],
                         n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> pd.DataFrame:
    """5,000 stratified resamples; frozen model predictions; re-rank budget selections each draw."""
    rng = np.random.default_rng(seed)
    t, y, codes = D["t"], D["y"], D["strata_codes"]
    mu_main, w = D["mu_main"], D["w"]
    n = len(y)
    strata_idx = [np.where(codes == h)[0] for h in range(codes.max() + 1)]
    strata_sizes = [len(s) for s in strata_idx]

    # Fixed action strategies (scenario A/C) and budget strategies (re-ranked per draw)
    used = sorted({s for p in pairs for s in p})
    budget_names = [s for s in used if "__q" in s and not s.startswith("B0")]
    fixed_actions = {s: A[s] for s in used if s not in budget_names and not s.startswith("B0")}
    score_of = {s: D["act"][f"rank_score__{s.split('__q')[0]}"].to_numpy(dtype=float) for s in budget_names}
    row_id = D["test_ids"]
    b0_share = {s: float(s.split("__q")[1].replace("q", "")) / 100.0 for s in used if s.startswith("B0")}
    dr_b0_cache = {q: A[f"B0__q{int(round(q*100))}_ic"] for q in set(b0_share.values())}

    diffs = {f"{a}|{b}": np.empty(n_boot, dtype=float) for a, b in pairs}
    for b_idx in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=sz, replace=True)
                              for ix, sz in zip(strata_idx, strata_sizes)])
        tb, yb, mub = t[idx], y[idx], mu_main[idx]
        ri = row_id[idx]
        pi_boot = {}
        for s, arr in fixed_actions.items():
            pi_boot[s] = arr[idx]
        for s in budget_names:
            score_b = score_of[s][idx]
            k_b = int(round(n * int(s.split("q")[-1]) / 100.0))
            pi_boot[s] = top_k_by_score(score_b, ri, k_b)
        for s, q in b0_share.items():
            pi_boot[s] = dr_b0_cache[q][idx]
        for a, b in pairs:
            pa, pb = pi_boot[a], pi_boot[b]
            dra = dr_components(tb, yb, mub, pa)[1] if a not in b0_share else pa
            drb = dr_components(tb, yb, mub, pb)[1] if b not in b0_share else pb
            diffs[f"{a}|{b}"][b_idx] = float(np.mean(dra - drb))
    rows = []
    for a, b in pairs:
        v = diffs[f"{a}|{b}"]
        rows.append({
            "strategy_a": a, "strategy_b": b, "n_boot": n_boot, "seed": seed,
            "boot_mean": float(np.mean(v)), "boot_sd": float(np.std(v, ddof=1)),
            "boot_ci_low": float(np.quantile(v, 0.025)), "boot_ci_high": float(np.quantile(v, 0.975)),
            "boot_positive_share": float(np.mean(v > 0)),
        })
    return pd.DataFrame(rows)


def assign_equivalence_groups(A: dict, df_comparisons: pd.DataFrame) -> dict[str, str]:
    """Assign deterministic action-vector equivalence classes (EQ01, EQ02, ...)."""
    import hashlib
    names = [k for k in A if not any(k.endswith(s) for s in ("_ic", "_ipw_ic", "_sens_ic"))
             and not k.startswith("B0")]
    sig_to_group: dict[str, str] = {}
    members: dict[str, list[str]] = {}
    for s in names:
        sig = hashlib.sha256(np.ascontiguousarray(A[s], dtype=np.int8).tobytes()).hexdigest()[:12]
        if sig not in sig_to_group:
            gid = f"EQ{len(sig_to_group) + 1:02d}"
            sig_to_group[sig] = gid
            members[gid] = []
        members[sig_to_group[sig]].append(s)
    return {s: f"{sig_to_group[hashlib.sha256(np.ascontiguousarray(A[s], dtype=np.int8).tobytes()).hexdigest()[:12]]}"
               f"({','.join(members[sig_to_group[hashlib.sha256(np.ascontiguousarray(A[s], dtype=np.int8).tobytes()).hexdigest()[:12]]])})"
            for s in names}


def build_budget_baselines(df_b: pd.DataFrame) -> pd.DataFrame:
    """Explicit three-baseline budget table with transitivity assertions (Phase 6.1 P0-2)."""
    rows = []
    for _, r in df_b.iterrows():
        q = int(round(r.budget_share * 100))
        b0 = df_b[(df_b.budget_share == r.budget_share) & (df_b.strategy == f"B0__q{q}")].iloc[0]
        b1 = df_b[(df_b.budget_share == r.budget_share) & (df_b.strategy == f"B1__q{q}")].iloc[0]
        p0 = float(r.v_dr) - float(r.uplift_vs_p0_dr)
        rec = {
            "budget_share": r.budget_share, "strategy": r.strategy,
            "v_dr": r.v_dr, "v_ipw": r.v_ipw,
            "v_dr_p0": p0, "v_dr_b0": float(b0.v_dr), "v_dr_b1": float(b1.v_dr),
            "v_ipw_p0": float(r.v_ipw) - float(r.ipw_diff_vs_p0),
            "v_ipw_b0": float(b0.v_ipw), "v_ipw_b1": float(b1.v_ipw),
        }
        for tag in ("p0", "b0", "b1"):
            for col in ("uplift_vs_{t}_dr", "se_vs_{t}", "ci_low_vs_{t}", "ci_high_vs_{t}",
                        "p_vs_{t}", "dr_weighted_diff_vs_{t}", "ipw_diff_vs_{t}",
                        "dr_sensitivity_diff_vs_{t}"):
                k = col.format(t=tag)
                rec[k] = r[k]
        rec["transitivity_p0_eq_b0_plus_b0_minus_p0"] = abs(
            float(r.uplift_vs_p0_dr) - (float(r.uplift_vs_b0_dr) + float(b0.uplift_vs_p0_dr)))
        rec["transitivity_p0_eq_b1_plus_b1_minus_p0"] = abs(
            float(r.uplift_vs_p0_dr) - (float(r.uplift_vs_b1_dr) + float(b1.uplift_vs_p0_dr)))
        assert rec["transitivity_p0_eq_b0_plus_b0_minus_p0"] < 1e-9
        assert rec["transitivity_p0_eq_b1_plus_b1_minus_p0"] < 1e-9
        rows.append(rec)
    return pd.DataFrame(rows)


def build_policy_equivalence(D: dict, A: dict, df_comparisons: pd.DataFrame,
                             eq_map: dict[str, str]) -> pd.DataFrame:
    """Nine primary comparisons, duplicate/identity diagnosis, relevant purchase events."""
    prim = df_comparisons[df_comparisons.primary].copy().reset_index(drop=True)
    boot = pd.read_csv(REPORTS / "phase6_bootstrap.csv")
    prim = prim.merge(boot[["strategy_a", "strategy_b", "boot_mean", "boot_ci_low", "boot_ci_high"]],
                      on=["strategy_a", "strategy_b"], how="left")
    sig = []
    roles, notes = [], []
    for _, r in prim.iterrows():
        identical = bool(r.identical_actions)
        if identical:
            kind, note = "恒等于零", "推荐动作完全相同，非独立证据"
        else:
            key = (round(float(r.diff_dr), 10), int(r.n_changed_decisions))
            if key in sig:
                kind, note = "完全重复", "与先前某主要比较的差值与决策变化完全一致"
            else:
                sig.append(key)
                kind, note = "非恒等唯一比较", "四种有效非恒等主要比较之一"
        roles.append(kind)
        notes.append(note)
    prim["comparison_role"] = roles
    prim["interpretation_note"] = notes
    prim["equivalent_policy_group"] = [
        f"{eq_map.get(a, 'RANDOM_ANALYTIC')} vs {eq_map.get(b, 'RANDOM_ANALYTIC')}"
        for a, b in zip(prim.strategy_a, prim.strategy_b)]
    prim["effective_distinct_comparisons"] = int((prim.comparison_role == "非恒等唯一比较").sum())
    prim["n_identical_zero"] = int((prim.comparison_role == "恒等于零").sum())
    prim["n_duplicate"] = int((prim.comparison_role == "完全重复").sum())
    cols = ["family", "strategy_a", "strategy_b", "diff_dr", "p_raw", "p_holm",
            "boot_ci_low", "boot_ci_high", "identical_actions", "equivalent_policy_group",
            "comparison_role", "interpretation_note", "n_changed_decisions",
            "n_changed_purchases_all", "n_changed_purchases_relevant",
            "n_changed_purchases_policy_a", "n_changed_purchases_policy_b",
            "n_changed_purchases_other_arm", "effective_distinct_comparisons",
            "n_identical_zero", "n_duplicate"]
    return prim[cols]


def _welch_diff(x: np.ndarray, y: np.ndarray) -> dict:
    """Two-sample mean difference (x - y) with Welch SE/CI/p."""
    if len(x) < 2 or len(y) < 2:
        return {"diff": float(np.mean(x) - np.mean(y)) if len(x) and len(y) else np.nan,
                "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    se = float(np.sqrt(vx / len(x) + vy / len(y)))
    d = float(np.mean(x) - np.mean(y))
    from scipy.stats import norm
    return {"diff": d, "se": se, "ci_low": d - 1.96 * se, "ci_high": d + 1.96 * se,
            "p": float(2 * norm.sf(abs(d / se))) if se > 0 else 1.0}


def build_b4c_diagnostics(D: dict, A: dict) -> tuple[pd.DataFrame, dict]:
    """Phase 6.1 task 6: frozen-model diagnostic for B4-C (M6-L_A_spend) failure."""
    P, t, y, conv = D["pred"], D["t"], D["y"], D["conv"]
    sel_b1 = A["B1__q20"].astype(bool)
    sel_c = A["B4-C__q20"].astype(bool)
    groups = {
        "both_selected": sel_b1 & sel_c,
        "only_b1": sel_b1 & ~sel_c,
        "only_b4c": ~sel_b1 & sel_c,
        "neither": ~sel_b1 & ~sel_c,
    }
    score_c = D["act"]["rank_score__B4-C"].to_numpy(dtype=float)
    score_b1 = D["act"]["rank_score__B1"].to_numpy(dtype=float)
    mu0, mu1, mu2 = P.m6l_mu0.to_numpy(), P.m6l_mu1.to_numpy(), P.m6l_mu2.to_numpy()
    tau_m = P.m6l_tau_mens.to_numpy()
    rows = []
    for gname, mask in groups.items():
        n_g = int(mask.sum())
        y0, y1, y2 = y[mask & (t == 0)], y[mask & (t == 1)], y[mask & (t == 2)]
        c0, c1, c2 = conv[mask & (t == 0)], conv[mask & (t == 1)], conv[mask & (t == 2)]
        d_spend = _welch_diff(y1, y0)
        d_conv = _welch_diff(c1.astype(float), c0.astype(float))
        rec = {
            "customer_group": gname, "n": n_g, "share": n_g / len(y),
            "history_mean": float(D["history"][mask].mean()),
            "history_median": float(np.median(D["history"][mask])),
            "recency_mean": float(D["recency"][mask].mean()),
            "recency_median": float(np.median(D["recency"][mask])),
            "pref_mens_only_share": float(np.mean(D["pref"][mask] == "Mens Only")),
            "pref_womens_only_share": float(np.mean(D["pref"][mask] == "Womens Only")),
            "pref_both_share": float(np.mean(D["pref"][mask] == "Both")),
            "pref_neither_share": float(np.mean(D["pref"][mask] == "Neither")),
            "channel_web_share": float(np.mean(D["channel"][mask] == "Web")),
            "channel_phone_share": float(np.mean(D["channel"][mask] == "Phone")),
            "channel_multichannel_share": float(np.mean(D["channel"][mask] == "Multichannel")),
            "b1_history_score_mean": float(score_b1[mask].mean()),
            "b4c_uplift_score_mean": float(score_c[mask].mean()),
            "m6l_mu0_mean": float(mu0[mask].mean()),
            "m6l_mu1_mean": float(mu1[mask].mean()),
            "m6l_mu2_mean": float(mu2[mask].mean()),
            "m6l_tau_mens_mean": float(tau_m[mask].mean()),
            "m6l_tau_womens_mean": float(P.m6l_tau_womens.to_numpy()[mask].mean()),
            "m4p_mu1_mean": float(P.m4p_mu1.to_numpy()[mask].mean()),
            "m6l_neg_mu0_count": int(np.sum(mu0[mask] < 0)),
            "m6l_neg_mu0_share": float(np.mean(mu0[mask] < 0)),
            "m6l_neg_mu1_count": int(np.sum(mu1[mask] < 0)),
            "m6l_neg_mu1_share": float(np.mean(mu1[mask] < 0)),
            "m6l_neg_mu2_count": int(np.sum(mu2[mask] < 0)),
            "m6l_neg_mu2_share": float(np.mean(mu2[mask] < 0)),
            "m6l_neg_tau_mens_count": int(np.sum(tau_m[mask] < 0)),
            "n_t0": int(len(y0)), "n_t1": int(len(y1)), "n_t2": int(len(y2)),
            "purchases_t0": int(c0.sum()), "purchases_t1": int(c1.sum()), "purchases_t2": int(c2.sum()),
            "purchase_rate_t0": float(np.mean(c0)) if len(c0) else np.nan,
            "purchase_rate_t1": float(np.mean(c1)) if len(c1) else np.nan,
            "purchase_rate_t2": float(np.mean(c2)) if len(c2) else np.nan,
            "spend_mean_t0": float(np.mean(y0)) if len(y0) else np.nan,
            "spend_mean_t1": float(np.mean(y1)) if len(y1) else np.nan,
            "spend_mean_t2": float(np.mean(y2)) if len(y2) else np.nan,
            "arm1_minus_arm0_spend_diff": d_spend["diff"],
            "arm1_minus_arm0_spend_se": d_spend["se"],
            "arm1_minus_arm0_spend_ci_low": d_spend["ci_low"],
            "arm1_minus_arm0_spend_ci_high": d_spend["ci_high"],
            "arm1_minus_arm0_spend_p": d_spend["p"],
            "arm1_minus_arm0_conv_diff": d_conv["diff"],
            "arm1_minus_arm0_conv_ci_low": d_conv["ci_low"],
            "arm1_minus_arm0_conv_ci_high": d_conv["ci_high"],
            "arm1_minus_arm0_conv_p": d_conv["p"],
            "corr_tau_mens_mu0": float(np.corrcoef(tau_m[mask], mu0[mask])[0, 1]) if n_g > 2 else np.nan,
            "corr_tau_mens_mu1": float(np.corrcoef(tau_m[mask], mu1[mask])[0, 1]) if n_g > 2 else np.nan,
        }
        rows.append(rec)
    df = pd.DataFrame(rows)
    ov = pd.read_csv(REPORTS / "phase6_policy_overlap.csv")
    pair = ov[((ov.strategy_a == "B1__q20") & (ov.strategy_b == "B4-C__q20")) |
              ((ov.strategy_a == "B4-C__q20") & (ov.strategy_b == "B1__q20"))].iloc[0]
    dev_uu = pd.read_csv(REPORTS / "phase5b_uplift_metrics.csv")
    dev_m6l = dev_uu[(dev_uu.model_name == "M6-L_A_spend") & (dev_uu.target == "spend") &
                     (dev_uu.comparison.str.startswith("Mens-No E-Mail"))].iloc[0]
    dev_pv = pd.read_csv(REPORTS / "phase5b_policy_values.csv")
    dev_m6l_p5 = dev_pv[(dev_pv.model_name == "M6-L_A_spend") & (dev_pv.strategy == "P5")].iloc[0]
    glob = {
        "b1_b4c_intersection": int(pair.intersection),
        "b1_b4c_jaccard": float(pair.jaccard),
        "b1_only_n": int(groups["only_b1"].sum()),
        "b4c_only_n": int(groups["only_b4c"].sum()),
        "neg_mu0_all": int(np.sum(mu0 < 0)), "neg_mu1_all": int(np.sum(mu1 < 0)),
        "neg_mu2_all": int(np.sum(mu2 < 0)), "neg_tau_mens_all": int(np.sum(tau_m < 0)),
        "corr_tau_mens_mu0_all": float(np.corrcoef(tau_m, mu0)[0, 1]),
        "corr_tau_mens_mu1_all": float(np.corrcoef(tau_m, mu1)[0, 1]),
        "corr_tau_mens_mu2_all": float(np.corrcoef(tau_m, mu2)[0, 1]),
        "sd_m6l_mu0_all": float(np.std(mu0, ddof=1)),
        "sd_m6l_mu1_all": float(np.std(mu1, ddof=1)),
        "sd_m6l_tau_mens_all": float(np.std(tau_m, ddof=1)),
        "sd_ratio_mu0_mu1": float(np.std(mu0, ddof=1) / np.std(mu1, ddof=1)),
        "dev_oof_m6l_mens_auuc": float(dev_m6l.auuc),
        "dev_oof_m6l_mens_top20_actual_uplift": float(dev_m6l.top20_actual_uplift),
        "dev_oof_m6l_p5_excess_vs_p1_dr": float(dev_m6l_p5.excess_vs_p1_dr),
        "alpha_by_arm_manifest": {"0": 3000, "1": 100000, "2": 30000},
    }
    return df, glob


# ---------- main evaluation ----------

def main() -> None:
    D = load_step_b()
    A = build_actions(D)
    n = len(D["test_ids"])
    # Frozen-file integrity check (Phase 6.1 task 8)
    frozen_before = json.loads((REPORTS / "phase6_before_6_1_fixes" / "frozen_sha256.json").read_text(encoding="utf-8"))
    for fn, expected in frozen_before.items():
        import hashlib
        actual = hashlib.sha256((REPORTS / fn).read_bytes()).hexdigest()
        assert actual == expected, f"Frozen artifact changed: {fn}"
    p0_bundle = baseline_bundle(D, A, "P0")
    p1_bundle = baseline_bundle(D, A, "P1")
    dr_p0, dr_p1 = p0_bundle[0], p1_bundle[0]

    # ---------- Scenario A ----------
    rows_a = []
    for s in STRATEGIES_A:
        pi = A[s]
        _, dr_i = dr_components(D["t"], D["y"], D["mu_main"], pi)
        rows_a.append(add_strategy_metrics(
            D, A, s, {"p0": p0_bundle},
            {"excess_vs_p1_dr": float(np.mean(dr_i - dr_p1)),
             "decision_change_vs_p1": int(np.sum(pi != A["P1"])),
             "changed_purchase_events_vs_p1": int(np.sum((pi != A["P1"]) & (D["y"] > 0)))}
        ))
    df_a = pd.DataFrame(rows_a)
    df_a.insert(0, "scenario", "A_full_marketing")
    # attach Holm for secondary comparisons vs P0 and excess vs P1
    comp_a_primary = []
    for m in MODELS:
        comp_a_primary.append(comparison_row(D, A, "A_primary", f"P5__{m}", "P1", True))
    comp_a_secondary = []
    for s in ("P3", "P2", "P1"):
        comp_a_secondary.append(comparison_row(D, A, "A_secondary_vs_P0", s, "P0", False))
    for s in ("P3", "P2"):
        comp_a_secondary.append(comparison_row(D, A, "A_secondary_vs_P1", s, "P1", False))
    df_comp_a = pd.DataFrame(comp_a_primary + comp_a_secondary)
    df_comp_a["p_holm"] = np.nan
    for fam, mask in df_comp_a.groupby("family").groups.items():
        df_comp_a.loc[mask, "p_holm"] = holm(df_comp_a.loc[mask, "p_raw"].tolist())
    # Scenario A pre-registration wording erratum: plan said "4 items" but listed 5;
    # keep the actual 3+2 families as primary, add 5-item pooled Holm as sensitivity.
    mask_a_sec = df_comp_a.family.str.startswith("A_secondary_")
    df_comp_a.loc[mask_a_sec, "p_holm_sensitivity_pooled"] = holm(
        df_comp_a.loc[mask_a_sec, "p_raw"].tolist())

    # ---------- Scenario B ----------
    rows_b, comp_b = [], []
    random_aux = []
    for q in BUDGET_Q:
        k = int(round(n * q / 100.0))
        b0_key = f"B0__q{q}_ic"
        dr_b0 = A[b0_key]
        b0_bundle = baseline_bundle(D, A, f"B0__q{q}")
        b1_bundle = baseline_bundle(D, A, f"B1__q{q}")
        assert abs(np.mean(dr_b0) - (q / 100.0 * np.mean(dr_p1) + (1 - q / 100.0) * np.mean(dr_p0))) < 1e-9
        assert abs(b0_bundle[2].mean() - (q / 100.0 * p1_bundle[2].mean() +
                                          (1 - q / 100.0) * p0_bundle[2].mean())) < 1e-9
        strat_names = [f"B0__q{q}"] + [f"{s}__q{q}" for s in BUDGET_STRATS[1:]]
        for name in strat_names:
            is_b0 = name.startswith("B0")
            pi = None if is_b0 else A[name]
            dr_ic = dr_b0 if is_b0 else None
            extra = {
                "budget_share": q / 100.0, "budget_n": k,
                "send_share": q / 100.0,
                "incremental_revenue_per_1000_sends":
                    (float(np.mean(dr_ic if is_b0 else dr_components(D["t"], D["y"], D["mu_main"], pi)[1])) - float(np.mean(dr_p0)))
                    / (q / 100.0) * 1000.0,
            }
            if not is_b0:
                sel = pi.astype(bool)
                extra.update({
                    "selected_mean_history": float(np.mean(D["history"][sel])),
                    "selected_mean_recency": float(np.mean(D["recency"][sel])),
                    "selected_share_mens_only": float(np.mean(D["pref"][sel] == "Mens Only")),
                    "selected_share_womens_only": float(np.mean(D["pref"][sel] == "Womens Only")),
                    "selected_share_both": float(np.mean(D["pref"][sel] == "Both")),
                    "selected_share_neither": float(np.mean(D["pref"][sel] == "Neither")),
                    "decision_change_vs_b1": int(np.sum(sel != A[f"B1__q{q}"].astype(bool))),
                    "added_vs_b1": int(np.sum(sel & (A[f"B1__q{q}"] == 0))),
                    "removed_vs_b1": int(np.sum((sel == 0) & (A[f"B1__q{q}"] == 1))),
                    "added_purchase_events_vs_b1": int(np.sum(sel & (A[f"B1__q{q}"] == 0) & (D["y"] > 0))),
                    "removed_purchase_events_vs_b1": int(np.sum((sel == 0) & (A[f"B1__q{q}"] == 1) & (D["y"] > 0))),
                })
            rec = add_strategy_metrics(
                D, A, name,
                {"p0": p0_bundle, "b0": b0_bundle, "b1": b1_bundle}, extra)
            rec["scenario"] = "B_budget"
            rows_b.append(rec)
        # Baseline transitivity assertions: (s - P0) == (s - B0) + (B0 - P0)
        df_q = pd.DataFrame([r for r in rows_b if r["budget_share"] == q / 100.0])
        for _, r in df_q.iterrows():
            assert abs(r["uplift_vs_p0_dr"] - (r["uplift_vs_b0_dr"] + b0_bundle[0].mean() - dr_p0.mean())) < 1e-9
            assert abs(r["uplift_vs_p0_dr"] - (r["uplift_vs_b1_dr"] + b1_bundle[0].mean() - dr_p0.mean())) < 1e-9
            assert abs(r["ipw_diff_vs_p0"] - (r["ipw_diff_vs_b0"] + b0_bundle[1].mean() - p0_bundle[1].mean())) < 1e-9
        # Primary: B4-A/B/C vs B1 at q=20 only
        if q == 20:
            for b4 in ("B4-A", "B4-B", "B4-C"):
                comp_b.append(comparison_row(D, A, "B_primary_B4_vs_B1",
                                             f"{b4}__q{q}", f"B1__q{q}", True, {"budget_share": q / 100.0}))
            # Secondary vs B0 (all 6 deterministic)
            for s in BUDGET_STRATS[1:]:
                comp_b.append(comparison_row(D, A, "B_secondary_vs_B0",
                                             f"{s}__q{q}", f"B0__q{q}", False, {"budget_share": q / 100.0}))
            # Phase 6.1 P1-1: pre-registered per-model 2-item Holm families
            for b4 in ("B4-A", "B4-B", "B4-C"):
                for s in ("B2", "B3"):
                    comp_b.append(comparison_row(D, A, f"B_secondary_{b4}_vs_prob",
                                                 f"{b4}__q{q}", f"{s}__q{q}", False, {"budget_share": q / 100.0}))
            # 200 auxiliary random draws (sampling distribution, NOT a statistical CI)
            for b in range(200):
                rng = np.random.default_rng(1000 + b)
                chosen = rng.choice(n, size=k, replace=False)
                pi_r = np.zeros(n, dtype=int)
                pi_r[chosen] = 1
                random_aux.append(float(np.mean(dr_components(D["t"], D["y"], D["mu_main"], pi_r)[1])))
        else:
            for b4 in ("B4-A", "B4-B", "B4-C"):
                comp_b.append(comparison_row(D, A, f"B_sensitivity_q{q}_B4_vs_B1",
                                             f"{b4}__q{q}", f"B1__q{q}", False, {"budget_share": q / 100.0}))
    df_b = pd.DataFrame(rows_b)
    df_comp_b = pd.DataFrame(comp_b)
    df_comp_b["p_holm"] = np.nan
    for fam, mask in df_comp_b.groupby("family").groups.items():
        df_comp_b.loc[mask, "p_holm"] = holm(df_comp_b.loc[mask, "p_raw"].tolist())
    # Retain 6-item pooled Holm as sensitivity analysis (pre-6.1 main convention)
    mask_b6 = df_comp_b.family.str.startswith("B_secondary_B4") & df_comp_b.family.str.endswith("_vs_prob")
    df_comp_b.loc[mask_b6, "p_holm_sensitivity_pooled"] = holm(
        df_comp_b.loc[mask_b6, "p_raw"].tolist())

    # ---------- Scenario C ----------
    rows_c, comp_c = [], []
    for m in MODELS:
        s = f"P6__{m}"
        _, dr_i = dr_components(D["t"], D["y"], D["mu_main"], A[s])
        p5 = A[f"P5__{m}"]
        rows_c.append(add_strategy_metrics(
            D, A, s, {"p0": p0_bundle},
            {"excess_vs_p1_dr": float(np.mean(dr_i - dr_p1)),
             "decision_change_vs_p1": int(np.sum(A[s] != A["P1"])),
             "changed_purchase_events_vs_p1": int(np.sum((A[s] != A["P1"]) & (D["y"] > 0))),
             "send_reduction_vs_p1": int(np.sum(A["P1"] != 0) - np.sum(A[s] != 0)),
             "p5_p6_action_overlap": float(np.mean(A[s] == p5))}
        ))
        comp_c.append(comparison_row(D, A, "C_primary_P6_vs_P1", s, "P1", True))
        comp_c.append(comparison_row(D, A, "C_secondary_P6_vs_P0", s, "P0", False))
    df_c = pd.DataFrame(rows_c)
    df_c.insert(0, "scenario", "C_dynamic")
    df_comp_c = pd.DataFrame(comp_c)
    df_comp_c["p_holm"] = np.nan
    for fam, mask in df_comp_c.groupby("family").groups.items():
        df_comp_c.loc[mask, "p_holm"] = holm(df_comp_c.loc[mask, "p_raw"].tolist())

    # Combine all comparisons with Holm
    df_comparisons = pd.concat([df_comp_a, df_comp_b, df_comp_c], ignore_index=True)
    # Phase 6.1 P1-4: equivalence classes of deterministic action vectors
    eq_map = assign_equivalence_groups(A, df_comparisons)
    df_comparisons["equivalent_policy_group"] = [
        f"{eq_map.get(r['strategy_a'], 'RANDOM_ANALYTIC')} vs {eq_map.get(r['strategy_b'], 'RANDOM_ANALYTIC')}"
        for r in df_comparisons.to_dict("records")]
    df_comp_a = df_comparisons[df_comparisons.family.str.startswith("A_")].reset_index(drop=True)
    df_comp_b = df_comparisons[df_comparisons.family.str.startswith("B_")].reset_index(drop=True)
    df_comp_c = df_comparisons[df_comparisons.family.str.startswith("C_")].reset_index(drop=True)

    # ---------- Policy overlap (q=20) ----------
    overlap_rows = []
    q = 20
    det = [f"{s}__q{q}" for s in BUDGET_STRATS[1:]]
    for i, a in enumerate(det):
        for b in det[i + 1:]:
            sa, sb = A[a].astype(bool), A[b].astype(bool)
            inter = int(np.sum(sa & sb))
            union = int(np.sum(sa | sb))
            overlap_rows.append({
                "strategy_a": a, "strategy_b": b, "budget_n": int(sa.sum()),
                "intersection": inter, "union": union,
                "jaccard": inter / union if union else np.nan,
                "overlap_rate": inter / int(sa.sum()),
                "b1_added": int(np.sum(sa & (A[f"B1__q{q}"] == 0))) if a != f"B1__q{q}" else
                            int(np.sum(sb & (A[f"B1__q{q}"] == 0))),
            })
    df_overlap = pd.DataFrame(overlap_rows)

    # ---------- Robustness / stratified bootstrap ----------
    pairs = (
        [(f"P5__{m}", "P1") for m in MODELS] +
        [(f"B4-{k}__q20", f"B1__q20") for k in ("A", "B", "C")] +
        [(f"P6__{m}", "P1") for m in MODELS]
    )
    boot = stratified_bootstrap(D, A, pairs)
    prim = pd.concat([
        df_comp_a[df_comp_a.family == "A_primary"],
        df_comp_b[df_comp_b.family == "B_primary_B4_vs_B1"],
        df_comp_c[df_comp_c.family == "C_primary_P6_vs_P1"],
    ], ignore_index=True)
    rob = prim.merge(boot, on=["strategy_a", "strategy_b"], how="left")
    assert rob.boot_ci_low.notna().all() and len(rob) == 9
    rob["bootstrap_vs_main_direction_match"] = (np.sign(rob.boot_mean) == np.sign(rob.diff_dr))
    rob["sparse_event_flag"] = rob.n_changed_purchases_all < 10
    rob.to_csv(REPORTS / "phase6_robustness.csv", index=False, encoding="utf-8-sig")

    # ---------- Phase 6.1 task 5: post-hoc exploratory B1 robustness ----------
    expl_pairs = [("B1__q20", "B0__q20"), ("B1__q20", "P1"), ("B1__q20", "P0")]
    expl_boot = stratified_bootstrap(D, A, expl_pairs)
    expl_rows = []
    for a_s, b_s in expl_pairs:
        r = comparison_row(D, A, "B_post_hoc_exploratory", a_s, b_s, False, {"budget_share": 0.2})
        _, dr_a, _, _ = _pair_contributions(D, A, a_s)
        _, dr_b, _, _ = _pair_contributions(D, A, b_s)
        bb = expl_boot[(expl_boot.strategy_a == a_s) & (expl_boot.strategy_b == b_s)].iloc[0]
        sends_a = int(round(n * 0.2)) if a_s.startswith("B1") else (n if a_s == "P1" else 0)
        sends_b = int(round(n * 0.2)) if b_s.startswith("B0") else (n if b_s == "P1" else 0)
        dr_diff = float(np.mean(dr_a - dr_b))
        expl_rows.append({
            "strategy_a": a_s, "strategy_b": b_s,
            "comparison_type": "post_hoc_exploratory", "budget_share": 0.2,
            "diff_dr": r["diff_dr"], "se_dr": r["se_dr"],
            "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_raw": r["p_raw"],
            "diff_ipw": r["diff_ipw"], "p_ipw": r["p_ipw"],
            "diff_dr_weighted": r["diff_dr_weighted"],
            "diff_dr_sensitivity": r["diff_dr_sensitivity"],
            "n_boot": int(bb.n_boot), "seed": int(bb.seed),
            "boot_mean": float(bb.boot_mean), "boot_sd": float(bb.boot_sd),
            "boot_ci_low": float(bb.boot_ci_low), "boot_ci_high": float(bb.boot_ci_high),
            "boot_positive_share": float(bb.boot_positive_share),
            "sends_a": sends_a, "sends_b": sends_b,
            "send_reduction": sends_b - sends_a,
            "send_share_a": sends_a / n, "send_share_b": sends_b / n,
            "send_share_change_pp": (sends_b - sends_a) / n * 100.0,
            "dr_value_a": float(np.mean(dr_a)), "dr_value_b": float(np.mean(dr_b)),
            "dr_value_diff": dr_diff,
            "sample_total_revenue_change": dr_diff * n,
            "ci_total_revenue_change_low": r["ci_low"] * n,
            "ci_total_revenue_change_high": r["ci_high"] * n,
            "n_changed_purchases_relevant": r["n_changed_purchases_relevant"],
            "equivalence_or_noninferiority_claim": "禁止：未证明收入等效或非劣",
        })
    df_expl = pd.DataFrame(expl_rows)
    df_expl.to_csv(REPORTS / "phase6_1_exploratory_bootstrap.csv", index=False, encoding="utf-8-sig")

    # ---------- Phase 6.1 task 6: B4-C failure diagnostics ----------
    df_b4c, b4c_global = build_b4c_diagnostics(D, A)
    df_b4c.to_csv(REPORTS / "phase6_1_b4c_diagnostics.csv", index=False, encoding="utf-8-sig")
    df_equiv = build_policy_equivalence(D, A, df_comparisons, eq_map)
    df_equiv.to_csv(REPORTS / "phase6_1_policy_equivalence.csv", index=False, encoding="utf-8-sig")
    df_baselines = build_budget_baselines(df_b)
    df_baselines.to_csv(REPORTS / "phase6_1_budget_baselines.csv", index=False, encoding="utf-8-sig")

    # ---------- Save CSV / JSON ----------
    df_a.to_csv(REPORTS / "phase6_full_marketing.csv", index=False, encoding="utf-8-sig")
    df_b.to_csv(REPORTS / "phase6_budget_strategies.csv", index=False, encoding="utf-8-sig")
    df_c.to_csv(REPORTS / "phase6_dynamic_policy.csv", index=False, encoding="utf-8-sig")
    df_overlap.to_csv(REPORTS / "phase6_policy_overlap.csv", index=False, encoding="utf-8-sig")
    df_comparisons.to_csv(REPORTS / "phase6_comparisons.csv", index=False, encoding="utf-8-sig")
    boot.to_csv(REPORTS / "phase6_bootstrap.csv", index=False, encoding="utf-8-sig")

    results = {
        "phase": "Phase 6 holdout validation + Phase 6.1 corrections (TEST UNLOCKED AFTER STEP A FREEZE)",
        "n_test": n, "test_conversions": int(D["conv"].sum()),
        "test_arm_counts": {str(k): int(v) for k, v in zip(*np.unique(D["t"], return_counts=True))},
        "test_conversions_by_arm": {
            str(k): int(np.sum(D["conv"][D["t"] == k]))
            for k in (0, 1, 2)},
        "v_dr_p0": float(np.mean(dr_p0)), "v_dr_p1": float(np.mean(dr_p1)),
        "v_ipw_p0": float(np.mean(p0_bundle[1])), "v_ipw_p1": float(np.mean(p1_bundle[1])),
        "p1_vs_p0_dr": paired_stat(dr_p1 - dr_p0),
        "b0_analytic_q20": float(np.mean(A["B0__q20_ic"])),
        "b0_analytic_ipw_q20": float(np.mean(A["B0__q20_ipw_ic"])),
        "b0_random_aux_q20": {
            "mean": float(np.mean(random_aux)), "sd": float(np.std(random_aux, ddof=1)),
            "q025": float(np.quantile(random_aux, 0.025)), "q975": float(np.quantile(random_aux, 0.975)),
            "n_draws": len(random_aux),
            "note": "sampling distribution of random targeting ONLY; not a statistical CI for strategy uplift",
        },
        "scenario_a": {"strategies": df_a.to_dict("records"),
                       "comparisons": df_comp_a.to_dict("records")},
        "scenario_b": {"strategies": df_b.to_dict("records"),
                       "comparisons": df_comp_b.to_dict("records"),
                       "overlap_q20": df_overlap.to_dict("records")},
        "scenario_c": {"strategies": df_c.to_dict("records"),
                       "comparisons": df_comp_c.to_dict("records")},
        "robustness": rob.to_dict("records"),
        "phase6_1": {
            "frozen_sha256": frozen_before,
            "exploratory_bootstrap": df_expl.to_dict("records"),
            "b4c_global": b4c_global,
            "policy_equivalence": df_equiv.to_dict("records"),
            "budget_baselines": df_baselines.to_dict("records"),
        },
        "stratified_bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED,
                                 "strata": sorted(set(D["strata"])),
                                 "rank_recomputed_each_draw": True,
                                 "model_params_frozen": True},
    }
    (REPORTS / "phase6_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("Phase 6 + 6.1 step B: one-time evaluation complete.", flush=True)
    print("--- P1 vs P0 (DR) ---", results["p1_vs_p0_dr"], flush=True)
    print("--- B0 q20 analytic IPW ---", results["b0_analytic_ipw_q20"], flush=True)
    print("--- Primary comparisons ---", flush=True)
    print(rob[["family", "strategy_a", "strategy_b", "diff_dr", "p_raw", "p_holm",
               "boot_ci_low", "boot_ci_high"]].to_string(index=False), flush=True)
    print("--- Exploratory B1 bootstrap ---", flush=True)
    print(df_expl[["strategy_a", "strategy_b", "diff_dr", "boot_mean", "boot_ci_low", "boot_ci_high"]].to_string(index=False), flush=True)
    generate_report(D, results, df_a, df_b, df_c, df_comp_a, df_comp_b, df_comp_c,
                    df_overlap, rob, df_expl, df_b4c, df_equiv, df_baselines)


def generate_report(D, R, df_a, df_b, df_c, dca, dcb, dcc, overlap, rob,
                    df_expl=None, df_b4c=None, df_equiv=None, df_baselines=None) -> None:
    """Generate the full Markdown report with auto-injected numbers (no hand-typed results)."""
    def f(x, d=4):
        return f"{x:.{d}f}" if pd.notna(x) else "—"

    def fmt_comp(df, cols=("strategy_a", "strategy_b", "diff_dr", "ci_low", "ci_high", "p_raw", "p_holm"),
                 extra_col=None):
        head = "| 对比 | DR 差值 | 95% CI | 原始 P | Holm P |" + (f" {extra_col} |" if extra_col else "")
        sep = "|---|---:|---:|---:|---:|" + ("---:|" if extra_col else "")
        lines = [head, sep]
        for r in df.to_dict("records"):
            line = (f"| {r['strategy_a']} vs {r['strategy_b']} | {f(r['diff_dr'])} "
                    f"| [{f(r['ci_low'])}, {f(r['ci_high'])}] | {f(r['p_raw'])} | {f(r['p_holm'])} |")
            if extra_col:
                line += f" {f(r[extra_col])} |"
            lines.append(line)
        return "\n".join(lines)

    L = []
    L.append("# Phase 6 / 6.1 保留测试集独立验证报告（一次性评价与口径修正）\n")
    L.append("**依据**：`docs/phase6_validation_plan.md` v2（Codex Phase 5B.1 评审修订版）与 "
             "Codex Phase 6 独立评审 Phase 6.1 任务书  ")
    L.append("**流程纪律**：步骤 0 全开发集冻结模型 → 步骤 A 仅用实验前特征冻结预测与策略动作 → "
             "步骤 B 一次性加载真实处理与结果评价；测试集未参与任何训练、选参或策略筛选，"
             "Phase 6.1 仅修正评价口径与解释，不重训模型、不返回调参、不新增策略。\n")
    L.append("## 一、保留样本概况与推断口径\n")
    L.append(f"- 测试集 **{R['n_test']:,}** 人，购买 **{R['test_conversions']}** 次；"
             f"实验臂人数 Control/Mens/Womens = "
             f"{R['test_arm_counts']['0']}/{R['test_arm_counts']['1']}/{R['test_arm_counts']['2']}，"
             f"购买事件 = {R['test_conversions_by_arm']['0']}/{R['test_conversions_by_arm']['1']}/{R['test_conversions_by_arm']['2']}。")
    L.append(f"- 主 DR 评价模型 `M4-P_A_spend`，敏感性 DR 模型 `M7-A_TwoPart`，IPW `e=1/3`。")
    L.append(f"- 主口径为 `segment × conversion` 分层构成下的**条件策略价值**；"
             f"分层加权目标总体为全量 64,000（`w_h=N_h/n_h`），不以加权结果宣称完全独立总体推断。")
    L.append(f"- **P1 vs P0 测试集 DR 差值 = {f(R['p1_vs_p0_dr']['diff'])}**，"
             f"95% CI [{f(R['p1_vs_p0_dr']['ci_low'])}, {f(R['p1_vs_p0_dr']['ci_high'])}]，"
             f"p={f(R['p1_vs_p0_dr']['p'])}。该比较不是 Phase 3 全量实验结论的完全独立复现；"
             f"测试集的保留价值在于评估未参与模型开发和策略筛选的策略。\n")

    L.append("## 二、场景 A：全量营销内容选择\n")
    L.append("| 策略 | DR 人均收入 | IPW | 相对 P0 | 相对 P1 | 推荐动作 T0/T1/T2 | 相对 P1 变化人数 | 相关购买事件 |")
    L.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for r in df_a.to_dict("records"):
        L.append(f"| {r['strategy']} | {f(r['v_dr'])} | {f(r['v_ipw'])} | {f(r['uplift_vs_p0_dr'])} "
                 f"| {f(r['excess_vs_p1_dr'])} | {r['action_share_T0']:.1%}/{r['action_share_T1']:.1%}/{r['action_share_T2']:.1%} "
                 f"| {r['decision_change_vs_p1']} | {r['changed_purchase_events_vs_p1']} |")
    L.append(f"\n**主要比较（3 项 Holm）**：{int((dca.family == 'A_primary').sum())} 个模型 P5 vs P1\n")
    L.append(fmt_comp(dca[dca.family == "A_primary"]))
    L.append("\n**场景 A 次要比较（3+2 两项独立族 Holm，探索性；五项合并 Holm 见敏感性列）**\n")
    L.append(fmt_comp(dca[dca.family.str.startswith("A_secondary_")],
                      extra_col="p_holm_sensitivity_pooled"))
    same_p5 = [r["strategy_a"] for r in dca[dca.family == "A_primary"].to_dict("records") if r["identical_actions"]]
    L.append(f"\n与 P1 推荐动作完全相同的模型：{', '.join(same_p5) if same_p5 else '无'}（不重复解释为独立证据）。\n")

    L.append("## 三、场景 B：有限营销预算（20% 主场景）\n")
    b0_aux = R["b0_random_aux_q20"]
    L.append(f"20% 预算 = **{int(round(R['n_test']*0.2)):,}** 人；统一发送男士邮件。")
    L.append(f"B0 解析期望 DR **{f(R['b0_analytic_q20'])}** = 0.2×{f(R['v_dr_p1'])} + 0.8×{f(R['v_dr_p0'])}；"
             f"解析 IPW **{f(R['b0_analytic_ipw_q20'])}** = 0.2×{f(R['v_ipw_p1'])} + 0.8×{f(R['v_ipw_p0'])}。")
    L.append(f"200 次随机抽样辅助均值 {f(b0_aux['mean'])}，"
             f"抽样分位 [{f(b0_aux['q025'])}, {f(b0_aux['q975'])}]"
             f"（仅反映随机选人波动，不是策略增量的统计置信区间）。\n")
    b20 = df_b[(df_b.scenario == "B_budget") & (df_b.budget_share == 0.2)]
    L.append("| 策略 | DR 人均收入 | IPW | 相对 P0 (DR) | 相对 B0 (DR) | 相对 B1 (DR) | 每千次触达增量收入 | 新增/移出 vs B1 | 选中平均 history | 选中平均 recency |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for r in b20.to_dict("records"):
        addrem = f"{int(r['added_vs_b1'])}/{int(r['removed_vs_b1'])}" if r["strategy"] != "B0__q20" else "—"
        L.append(f"| {r['strategy']} | {f(r['v_dr'])} | {f(r['v_ipw'])} "
                 f"| {f(r['uplift_vs_p0_dr'])} | {f(r['uplift_vs_b0_dr'])} | {f(r['uplift_vs_b1_dr'])} "
                 f"| {f(r['incremental_revenue_per_1000_sends'], 2)} | {addrem} "
                 f"| {f(r.get('selected_mean_history', np.nan), 2)} | {f(r.get('selected_mean_recency', 2), 2)} |")
    L.append("\n三套基准各自的 IPW 差值、标准误、95% CI、原始 P、分层加权差值与敏感性 DR 差值"
             "见 `reports/phase6_1_budget_baselines.csv`；" )
    L.append("基准传递关系 `(B1−P0)=(B1−B0)+(B0−P0)` 已逐档断言通过。\n")
    L.append("\n**主要比较（B4-A/B/C vs B1，3 项 Holm）**\n")
    L.append(fmt_comp(dcb[dcb.family == "B_primary_B4_vs_B1"]))
    L.append("\n**次要比较：相对 B0（6 项 Holm，探索性）**\n")
    L.append(fmt_comp(dcb[dcb.family == "B_secondary_vs_B0"]))
    L.append("\n**次要比较：每个 B4 模型 vs B2/B3（按预注册 3 个两项一族 Holm；末列为原六项合并 Holm 敏感性）**\n")
    L.append(fmt_comp(dcb[dcb.family.str.startswith("B_secondary_B4") & dcb.family.str.endswith("_vs_prob")],
                      extra_col="p_holm_sensitivity_pooled"))
    L.append("\n**预算扩张敏感性（10% / 30% / 50%）**：见 `reports/phase6_budget_strategies.csv`。\n")

    L.append("## 四、场景 C：三动作动态营销\n")
    L.append("| 策略 | DR 人均收入 | 相对 P1 | 不发送占比 | 相对 P1 减少触达 | 相对 P1 变化人数 | 相关购买事件 | P5/P6 重合率 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in df_c.to_dict("records"):
        L.append(f"| {r['strategy']} | {f(r['v_dr'])} | {f(r['excess_vs_p1_dr'])} "
                 f"| {r['action_share_T0']:.2%} | {r['send_reduction_vs_p1']} | {r['decision_change_vs_p1']} "
                 f"| {r['changed_purchase_events_vs_p1']} | {r['p5_p6_action_overlap']:.2%} |")
    L.append("\n**主要比较（3 项 Holm）**\n")
    L.append(fmt_comp(dcc[dcc.family == "C_primary_P6_vs_P1"]))
    L.append("\n暂不根据结果宣布最终上线策略。\n")

    L.append("## 五、稳健性与分层 Bootstrap（5,000 次，seed=42）\n")
    L.append("每次重抽样按 `segment × conversion` 层内有放回抽取，模型参数与预测分数冻结，"
             "预算策略在每次重抽样后重新计算排名与触达名额。\n")
    L.append("| 比较族 | 对比 | 主 DR | 分层加权 DR | 敏感性 DR (M7-A) | IPW | Bootstrap 95% 区间 | 方向一致 | 变化购买（全部/两侧相关） | 稀疏标记 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---|---:|---|")
    for r in rob.to_dict("records"):
        L.append(f"| {r['family']} | {r['strategy_a']} vs {r['strategy_b']} | {f(r['diff_dr'])} "
                 f"| {f(r['diff_dr_weighted'])} | {f(r['diff_dr_sensitivity'])} | {f(r['diff_ipw'])} "
                 f"| [{f(r['boot_ci_low'])}, {f(r['boot_ci_high'])}] "
                 f"| {'是' if r['bootstrap_vs_main_direction_match'] else '否'} "
                 f"| {r['n_changed_purchases_all']} / {r['n_changed_purchases_relevant']} "
                 f"| {'稀疏(<10)' if r['sparse_event_flag'] else '—'} |")
    L.append("\n注：主 DR 为未加权条件口径；分层加权、敏感性 DR（M7-A）、IPW 及 5,000 次分层 Bootstrap "
             "的完整区间与 P 值见 `reports/phase6_robustness.csv`；"
             "置信区间包含零不得解释为策略完全等效；稀疏变化购买事件（<10）已标记。"
             "「两侧相关」仅统计实际实验动作属于所比较两种推荐动作的购买事件。\n")

    if df_equiv is not None:
        n_eff = int(df_equiv.effective_distinct_comparisons.iloc[0])
        n_id = int(df_equiv.n_identical_zero.iloc[0])
        n_dup = int(df_equiv.n_duplicate.iloc[0])
        L.append(f"**九项预注册主要比较的重复决策诊断**：其中 {n_id} 项恒等于零（推荐动作完全相同）、"
                 f"{n_dup} 项与既有比较完全重复，仅 {n_eff} 种不同的非恒等比较"
                 f"（M7-A P5 vs P1、B4-A vs B1、B4-B vs B1、B4-C vs B1）。"
                 f"因此「九项方向一致」不能被解读为九项独立稳健性证据；"
                 f"完整动作等价组与购买事件拆分见 `reports/phase6_1_policy_equivalence.csv`。\n")

    L.append("## 六、Top20% 名单重合率\n")
    L.append("| 策略 A | 策略 B | 交集 | Jaccard | 重合率 |")
    L.append("|---|---|---:|---:|---:|")
    for r in overlap.to_dict("records"):
        L.append(f"| {r['strategy_a']} | {r['strategy_b']} | {r['intersection']} "
                 f"| {f(r['jaccard'])} | {f(r['overlap_rate'])} |")

    L.append("\n## 七、必须回答的十个商业问题\n")
    def pv(table, strat, col="v_dr"):
        row = table[table.strategy == strat]
        return float(row[col].iloc[0]) if len(row) else np.nan

    p1v, p0v = R["v_dr_p1"], R["v_dr_p0"]
    a1 = dca[dca.family == "A_primary"]
    b1 = dcb[dcb.family == "B_primary_B4_vs_B1"]
    c1 = dcc[dcc.family == "C_primary_P6_vs_P1"]
    b_best = b20.iloc[1:].assign(_v=lambda x: x.v_dr).sort_values("_v", ascending=False).iloc[0].strategy
    L.append(f"1. **统一发送男士邮件在保留样本中表现如何？** P1 DR 人均收入 {f(p1v)}，"
             f"相对 P0（{f(p0v)}）差值 {f(R['p1_vs_p0_dr']['diff'])}，95% CI "
             f"[{f(R['p1_vs_p0_dr']['ci_low'])}, {f(R['p1_vs_p0_dr']['ci_high'])}]，p={f(R['p1_vs_p0_dr']['p'])}。"
             f"方向为正但测试集购买事件稀疏，需与 Phase 3 全量结论区分解读。")
    p3_vs_p1 = dca[(dca.family == "A_secondary_vs_P1") & (dca.strategy_a == "P3")].iloc[0]
    L.append(f"2. **历史偏好匹配能否带来额外收入？** P3 相对 P1 差值 {f(p3_vs_p1['diff_dr'])}，"
             f"95% CI [{f(p3_vs_p1['ci_low'])}, {f(p3_vs_p1['ci_high'])}]，Holm p={f(p3_vs_p1['p_holm'])}。")
    a_sig = int((a1.p_holm < 0.05).sum())
    L.append(f"3. **三种个性化收入模型能否超过 P1？** 主要比较 3 项中 Holm 显著 {a_sig} 项；"
             f"点估计分别为 " + "、".join(f"{r['strategy_a']} {f(r['diff_dr'])}" for r in a1.to_dict("records")) + "。")
    b1_vs_b0 = dcb[(dcb.family == "B_secondary_vs_B0") & (dcb.strategy_a == "B1__q20")].iloc[0]
    L.append(f"4. **预算仅覆盖 20% 时，历史消费排序能否超过随机触达？** B1 相对 B0 解析期望差值 "
             f"{f(b1_vs_b0['diff_dr'])}，95% CI [{f(b1_vs_b0['ci_low'])}, {f(b1_vs_b0['ci_high'])}]，"
             f"Holm p={f(b1_vs_b0['p_holm'])}；IPW 差值 {f(b1_vs_b0['diff_ipw'])}；"
             + (f"事后探索性分层 Bootstrap 95% CI [{f(df_expl[(df_expl.strategy_a == 'B1__q20') & (df_expl.strategy_b == 'B0__q20')].boot_ci_low.iloc[0])}, "
                f"{f(df_expl[(df_expl.strategy_a == 'B1__q20') & (df_expl.strategy_b == 'B0__q20')].boot_ci_high.iloc[0])}]。"
                if df_expl is not None else ""))
    b2 = dcb[(dcb.family == "B_secondary_vs_B0") & (dcb.strategy_a == "B2__q20")].iloc[0]
    b3 = dcb[(dcb.family == "B_secondary_vs_B0") & (dcb.strategy_a == "B3__q20")].iloc[0]
    L.append(f"5. **自然购买概率与营销后购买概率排序表现如何？** "
             f"B2（自然 p0）相对 B0 {f(b2['diff_dr'])}，B3（男士邮件后 p1）相对 B0 {f(b3['diff_dr'])}；"
             f"两者均来自冻结 M3 Logistic。")
    b_sig_pos = int(((b1.p_holm < 0.05) & (b1.diff_dr > 0)).sum())
    b_sig_neg = b1[(b1.p_holm < 0.05) & (b1.diff_dr < 0)]
    L.append(f"6. **增量排序能否超过传统历史价值排序？** 主要比较 3 项中显著正向 {b_sig_pos} 项；"
             + (f"显著负向 {len(b_sig_neg)} 项（"
                + "、".join(f"{r['strategy_a']} {f(r['diff_dr'])}（Holm p={f(r['p_holm'])}）"
                           for r in b_sig_neg.to_dict("records")) + "）；"
                if len(b_sig_neg) else "")
             + "其余点估计分别为 "
             + "、".join(f"{r['strategy_a']} {f(r['diff_dr'])}" for r in b1.to_dict("records"))
             + f"。20% 预算下 DR 最高的确定性策略为 {b_best}（{f(pv(b20, b_best))}）。")
    L.append(f"7. **不同策略选择的是不是同一批客户？** "
             f"Top20% 名单 Jaccard 范围 "
             f"[{f(overlap.jaccard.min())}, {f(overlap.jaccard.max())}]；"
             f"B1 与 B4-C 仅共同选中 {int(overlap[(overlap.strategy_a == 'B1__q20') & (overlap.strategy_b == 'B4-C__q20')].intersection.iloc[0])} "
             f"人（重合率 {f(overlap[(overlap.strategy_a == 'B1__q20') & (overlap.strategy_b == 'B4-C__q20')].overlap_rate.iloc[0])}）；"
             f"具体选入人群构成见第三节与 `phase6_policy_overlap.csv`。")
    c_nosend = df_c.action_share_T0.max()
    c_red = df_c.send_reduction_vs_p1.max()
    L.append(f"8. **三动作模型能否有效降低无必要触达？** P6 最高不发送占比 {c_nosend:.2%}，"
             f"相对 P1 最多减少触达 {c_red} 人；主要比较 3 项 Holm 显著 "
             f"{int((c1.p_holm < 0.05).sum())} 项，且 P5/P6 动作重合率见第四节。")
    L.append(f"9. **哪些开发集发现能够在保留样本中得到支持？** "
             f"开发集结论为「平均增量可部分复现、稳定高增量排序无可靠证据、个性化未超过 P1」；"
             f"测试集 P1 vs P0 差值 {f(R['p1_vs_p0_dr']['diff'])}，"
             f"场景 A/B/C 主要比较 Holm 显著合计 "
             f"{a_sig + int((b1.p_holm < 0.05).sum()) + int((c1.p_holm < 0.05).sum())} 项"
             f"（其中预算场景仅 B4-C 显著且为负向；开发集 M6-L_A_spend 男士邮件 AUUC 亦为负，"
             f"排序失效特征一致），请结合置信区间与稀疏事件数如实判断。")
    L.append(f"10. **如果证据不足，公司目前应优先采用什么策略，还需要收集哪些信息？** "
             f"在未能可靠证明增量模型优于业务基准前，优先采用已被随机实验支持的简单方案（P1 全部男士邮件；"
             f"若受预算约束则以 B1 历史消费排序为易实施基准），不宣布上线复杂个性化；"
             f"后续需更大样本、更多购买事件、长期复购与真实邮件成本/毛利率数据以支持 Phase 7 利润决策。")

    if df_expl is not None and df_b4c is not None:
        L.append("\n## 八、Phase 6.1 专项修正与商业结果解释\n")
        b1b0 = df_expl[(df_expl.strategy_a == "B1__q20") & (df_expl.strategy_b == "B0__q20")].iloc[0]
        b1p1 = df_expl[(df_expl.strategy_a == "B1__q20") & (df_expl.strategy_b == "P1")].iloc[0]
        b1p0 = df_expl[(df_expl.strategy_a == "B1__q20") & (df_expl.strategy_b == "P0")].iloc[0]
        L.append("### 8.1 历史消费 Top20% 的事后探索性稳健性（5,000 次分层 Bootstrap，seed=42）\n")
        L.append("| 事后探索对比 | DR 差值 | 95% CI | 原始 P | IPW 差值 | Bootstrap 均值 | Bootstrap 95% CI |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in df_expl.to_dict("records"):
            L.append(f"| {r['strategy_a']} vs {r['strategy_b']} | {f(r['diff_dr'])} "
                     f"| [{f(r['ci_low'])}, {f(r['ci_high'])}] | {f(r['p_raw'])} | {f(r['diff_ipw'])} "
                     f"| {f(r['boot_mean'])} | [{f(r['boot_ci_low'])}, {f(r['boot_ci_high'])}] |")
        L.append(f"\nB1 相对 P1 减少发送 **{int(b1p1['send_reduction']):,}** 封（触达比例由 100% 降至 20%），"
                 f"人均收入点估计变化 {f(b1p1['diff_dr'])}（95% CI [{f(b1p1['ci_low'])}, {f(b1p1['ci_high'])}]）；"
                 f"当前样本规模下预计收入变化 {f(b1p1['sample_total_revenue_change'], 2)} 美元。"
                 f"未证明 B1 相对 P1 非劣或等效，仅说明具备进一步评估成本节约空间的价值。")
        L.append(f"B1 相对 B0 的预计额外收入约 {f(b1b0['sample_total_revenue_change'], 2)} 美元（离线估计，"
                 f"Holm p={f(b1_vs_b0['p_holm'])}，属次要比较）；B1 相对 P0 为 {f(b1p0['diff_dr'])}。\n")
        L.append("### 8.2 B4-C（独立 T-Learner M6-L_A）排序失败诊断摘要\n")
        L.append("| 客户组 | 人数 | history 均值 | recency 均值 | 预测自然收入 m6l_mu0 | 预测男士收入 m6l_mu1 | 预测增量 tau | 负 mu0 占比 | 实际购买(0/1/2) |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in df_b4c.to_dict("records"):
            L.append(f"| {r['customer_group']} | {int(r['n'])} | {f(r['history_mean'], 2)} "
                     f"| {f(r['recency_mean'], 2)} | {f(r['m6l_mu0_mean'], 2)} | {f(r['m6l_mu1_mean'], 2)} "
                     f"| {f(r['m6l_tau_mens_mean'], 2)} | {r['m6l_neg_mu0_share']:.1%} "
                     f"| {int(r['purchases_t0'])}/{int(r['purchases_t1'])}/{int(r['purchases_t2'])} |")
        L.append("\n完整诊断（四类客户画像、负预测计数、相关性、实验臂均值差与不确定性、开发集对照）"
                 "见 `reports/phase6_1_b4c_diagnostics.csv` 与 `reports/phase6_1_review_corrections.md`。"
                 "所有金额均为冻结模型的离线估计，不代表企业已实现收入。\n")

    L.append("\n## 九、停止条件\n")
    L.append("Phase 6.1 完成后停在结果解读，等待独立评审；不进入 Phase 7，不重新训练模型，"
             "不根据测试集进行任何形式的策略优化。\n")
    (REPORTS / "phase6_validation_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
