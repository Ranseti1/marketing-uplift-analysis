"""Phase 5B.1 policy diagnostics (DEV only; test set untouched).

Implements review tasks P0-2/P0-3, P1-4/P1-5:
  * policy disagreement vs P1 (all Mens E-Mail), including purchase-event counters,
    paired DR differences and mean DR difference inside the changed-decision group;
  * pairwise action-agreement / equivalence matrix across all unique strategies;
  * fold-local ranking sensitivity (percentile-ranked AUUC, per-fold weighted AUUC,
    Top20/Top50 actual uplift, fold direction consistency, tie/rank rules);
  * programmatic markdown table emitter + consistency assertions so report tables
    are generated from machine-readable CSV rather than hand-maintained.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ROOT, load_dev_frame  # noqa: E402
from policy_evaluation import (CONV_MODEL, DR_MAIN_MODEL, binary_uplift_metrics,
                               build_strategy_actions, paired_diff,
                               policy_value_components)  # noqa: E402

REPORTS = ROOT / "reports"
AUUC_FORMULA = ("Uplift(k)=(mean_hi(k)-mean_lo(k))*k; "
                "Qini(k)=Uplift(k)-ATE*k; "
                "AUUC=mean_{valid k}(Qini(k))/N (random baseline = 0)")
RANK_RULE = ("全局排序：按预测 tau 降序 + 稳定 mergesort，并列值保留开发集原行顺序；"
             "折内百分位：每折内 rankdata(method='average')/n_fold 后合并，再按同一稳定规则降序")


def load_assets(dev: pd.DataFrame):
    oof = pd.read_parquet(REPORTS / "phase5b_oof_predictions.parquet")
    policies = pd.read_csv(REPORTS / "phase5b_policy_values.csv")
    fold_id = pd.read_csv(ROOT / "data" / "processed" / "dev_fold_indices.csv").fold_id.to_numpy()
    assert len(fold_id) == len(dev)
    base = pd.read_parquet(REPORTS / "phase5a_oof_predictions.parquet")
    c1 = base[base.model_name == CONV_MODEL].set_index("row_id").loc[dev.row_id.to_numpy()]
    mu_conv = c1[["mu_control", "mu_mens", "mu_womens"]].to_numpy(dtype=float)
    spend_models = sorted(oof.loc[oof.target == "spend", "model_name"].unique())
    mu_by_model = {}
    for name in spend_models:
        g = oof[(oof.model_name == name) & (oof.target == "spend")].set_index("row_id").loc[dev.row_id.to_numpy()]
        mu_by_model[name] = g[["mu_control", "mu_mens", "mu_womens"]].to_numpy(dtype=float)
    assert DR_MAIN_MODEL in mu_by_model
    return oof, policies, fold_id, mu_conv, mu_by_model


def build_all_actions(dev: pd.DataFrame, mu_conv: np.ndarray,
                      mu_by_model: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    shared = build_strategy_actions(dev, mu_by_model[DR_MAIN_MODEL], mu_conv, "shared")
    actions = {s: shared[s] for s in ("P0", "P1", "P2", "P3")}
    for name, mu in mu_by_model.items():
        a = build_strategy_actions(dev, mu, mu_conv, name)
        for s in ("P4", "P5", "P6"):
            actions[f"{name}:{s}"] = a[s]
    return actions


def policy_disagreement(dev: pd.DataFrame, policies: pd.DataFrame,
                        actions: dict[str, np.ndarray],
                        mu_dr: np.ndarray) -> pd.DataFrame:
    """Compare every P3/P4/P5/P6 strategy action vector against P1 = all Mens E-Mail."""
    t = dev.t.to_numpy(dtype=int)
    y = dev.spend.to_numpy(dtype=float)
    pi1 = actions["P1"]
    dr1 = policy_value_components(t, y, mu_dr, pi1)["dr_i"]
    rows = []
    for r in policies.itertuples():
        if r.strategy not in ("P3", "P4", "P5", "P6"):
            continue
        label = r.strategy if r.model_name == "shared" else f"{r.model_name}:{r.strategy}"
        pi = actions[label]
        assert set(np.unique(pi)).issubset({0, 1, 2})
        ch = pi != pi1
        comp = policy_value_components(t, y, mu_dr, pi)
        d_i = comp["dr_i"] - dr1
        # Paired DR difference is mathematically zero whenever actions coincide
        assert np.max(np.abs(d_i[~ch])) < 1e-12, f"{label}: nonzero DR diff on unchanged rows"
        assert comp["n_matched_conversions"] == r.n_matched_conversions
        pd_diff = paired_diff(comp["dr_i"], dr1)
        assert abs(pd_diff["diff"] - r.excess_vs_p1_dr) < 1e-12
        assert comp["v_dr"] == r.v_dr or abs(comp["v_dr"] - r.v_dr) < 1e-12
        rows.append({
            "model_name": r.model_name, "strategy": r.strategy, "label": label,
            "action_share_T0": r.action_share_T0, "action_share_T1": r.action_share_T1,
            "action_share_T2": r.action_share_T2,
            "n_changed": int(ch.sum()), "share_changed": float(ch.mean()),
            "n_mens_to_womens": int(((pi1 == 1) & (pi == 2)).sum()),
            "n_mens_to_none": int(((pi1 == 1) & (pi == 0)).sum()),
            "n_actual_T0_changed": int((ch & (t == 0)).sum()),
            "n_actual_T1_changed": int((ch & (t == 1)).sum()),
            "n_actual_T2_changed": int((ch & (t == 2)).sum()),
            "p1_actual_purchases_changed": int((ch & (t == 1) & (y > 0)).sum()),
            "candidate_actual_purchases_changed": int((ch & (t == pi) & (y > 0)).sum()),
            "p1_actual_spend_changed": float(np.sum((ch & (t == 1)) * y)),
            "candidate_actual_spend_changed": float(np.sum((ch & (t == pi)) * y)),
            "v_dr": float(r.v_dr), "excess_vs_p1_dr": float(r.excess_vs_p1_dr),
            "se_vs_p1": float(r.dr_se_vs_p1),
            "ci_low_vs_p1": float(r.ci_low_vs_p1), "ci_high_vs_p1": float(r.ci_high_vs_p1),
            "mean_dr_diff_changed": float(d_i[ch].mean()) if ch.any() else 0.0,
            "n_matched_conversions": int(r.n_matched_conversions),
        })
    out = pd.DataFrame(rows)
    assert len(out) == len(policies) - 3  # excludes P0, P1, P2
    # Review P0-3 independent recomputation benchmarks
    bench = {("M4-P_A_spend", "P5"): (381, 1, 2),
             ("M4-P_C_spend", "P5"): (0, 0, 0),
             ("M6-L_A_spend", "P5"): (2513, 10, 7),
             ("M7-A_TwoPart", "P5"): (7487, 40, 29)}
    for (m, s), (n_ch, e1, e2) in bench.items():
        row = out[(out.model_name == m) & (out.strategy == s)].iloc[0]
        assert (row.n_changed, row.p1_actual_purchases_changed,
                row.candidate_actual_purchases_changed) == (n_ch, e1, e2), (m, s)
    return out


def policy_similarity(actions: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    labels = sorted(actions.keys())
    mat = pd.DataFrame(np.eye(len(labels)), index=labels, columns=labels)
    pair_rows = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            agree = float(np.mean(actions[a] == actions[b]))
            n_diff = int(np.sum(actions[a] != actions[b]))
            mat.loc[a, b] = agree
            mat.loc[b, a] = agree
            if agree == 1.0:
                rel = "identical_on_dev"
            elif agree >= 0.99:
                rel = "near_identical_ge_99pct"
            elif agree >= 0.95:
                rel = "close_95_to_99pct"
            else:
                rel = "materially_different"
            pair_rows.append({"strategy_a": a, "strategy_b": b,
                              "agreement": agree, "n_diff": n_diff, "relation": rel})
    pairs = pd.DataFrame(pair_rows)
    unique_actions = {tuple(v) for v in actions.values()}
    p4_vals = {tuple(v) for k, v in actions.items() if k.endswith(":P4")}
    checks = {
        "n_strategies": len(labels),
        "n_unique_action_vectors": len(unique_actions),
        "all_p4_identical": len(p4_vals) == 1,
        "m7a_p4_equals_p5": np.array_equal(actions["M7-A_TwoPart:P4"], actions["M7-A_TwoPart:P5"]),
        "m4pc_p5_equals_p1": np.array_equal(actions["M4-P_C_spend:P5"], actions["P1"]),
        "p5_p6_diffs": {
            k.split(":")[0]: int(np.sum(actions[k] != actions[k.replace(":P5", ":P6")]))
            for k in sorted(actions) if k.endswith(":P5")
        },
        "mathematical_equivalence_note": ("M7-A 三动作共用统一正消费均值 ARPPU，"
                                          "argmax_t p_t(x) = argmax_t p_t(x)*ARPPU，"
                                          "因此 P4 与 P5 必然等价（非开发集偶然）"),
    }
    return mat, pairs, checks


def fold_ranking_sensitivity(dev: pd.DataFrame, oof: pd.DataFrame,
                             fold_id: np.ndarray) -> pd.DataFrame:
    t = dev.t.to_numpy(dtype=int)
    y = dev.spend.to_numpy(dtype=float)
    rows = []
    for name in sorted(oof.loc[oof.target == "spend", "model_name"].unique()):
        g = oof[(oof.model_name == name) & (oof.target == "spend")].set_index("row_id").loc[dev.row_id.to_numpy()]
        for tau_col, t_hi, cname in [("tau_mens", 1, "Mens-No E-Mail"),
                                     ("tau_womens", 2, "Womens-No E-Mail")]:
            tau = g[tau_col].to_numpy(dtype=float)
            glob, _ = binary_uplift_metrics(y, t, tau, t_hi)
            pct = np.zeros(len(tau), dtype=float)
            for k in range(5):
                m = fold_id == k
                pct[m] = rankdata(tau[m], method="average") / m.sum()
            fpct, _ = binary_uplift_metrics(y, t, pct, t_hi)
            fold_auucs, weights, fold_top20 = [], [], []
            for k in range(5):
                m = fold_id == k
                mask = m & ((t == 0) | (t == t_hi))
                if len(np.unique(t[mask])) < 2:
                    continue
                r, _ = binary_uplift_metrics(y[mask], t[mask], tau[mask], t_hi)
                fold_auucs.append(r["auuc"])
                fold_top20.append(r["top20_actual_uplift"])
                weights.append(int(mask.sum()))
            _, counts = np.unique(tau, return_counts=True)
            rows.append({
                "model_name": name, "target": "spend", "comparison": cname,
                "n": int(glob["n"]), "global_auuc": glob["auuc"],
                "fold_percentile_auuc": fpct["auuc"],
                "fold_weighted_auuc": float(np.average(fold_auucs, weights=weights)),
                "global_top20_actual_uplift": glob["top20_actual_uplift"],
                "fold_percentile_top20_actual_uplift": fpct["top20_actual_uplift"],
                "global_top50_actual_uplift": glob["top50_actual_uplift"],
                "fold_percentile_top50_actual_uplift": fpct["top50_actual_uplift"],
                "n_folds": len(fold_auucs),
                "n_folds_positive_auuc": int(sum(a > 0 for a in fold_auucs)),
                "n_folds_positive_top20": int(sum(a > 0 for a in fold_top20)),
                "min_fold_auuc": float(np.min(fold_auucs)),
                "max_fold_auuc": float(np.max(fold_auucs)),
                "tie_count": int(np.sum(counts > 1)),
                "tie_share": float(np.sum(counts[counts > 1]) / len(tau)),
                "auuc_formula": AUUC_FORMULA, "rank_rule": RANK_RULE,
            })
    return pd.DataFrame(rows)


def build_markdown_tables(disagree: pd.DataFrame, policies: pd.DataFrame,
                          stab_before: pd.DataFrame, stab_after: pd.DataFrame) -> dict[str, str]:
    """Generate markdown tables directly from CSV (single source of truth)."""
    focus = ["P3", "M4-P_A_spend:P5", "M6-L_A_spend:P5", "M7-B_TwoPart:P5",
             "M6-T_HGB_spend:P5", "M4-P_A_spend:P6"]
    d = disagree[disagree.label.isin(focus)].set_index("label").loc[focus].reset_index()
    pmap = {(r.model_name, r.strategy): r for r in policies.itertuples()}
    lines = ["| 策略（模型 / 规则） | 相对 P1 改变决策人数 | 占比 | 改变人群中 P1 侧购买 | 改变人群中候选侧购买 | 匹配购买总数（CSV） | DR 额外收入 | 95% CI | 改变人群平均 DR 差 |",
             "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for r in d.itertuples():
        pr = pmap[(r.model_name, r.strategy)]
        lines.append(f"| {r.label.replace('_spend', '').replace('_TwoPart', '')} | {r.n_changed:,} | "
                     f"{r.share_changed * 100:.2f}% | {r.p1_actual_purchases_changed} | "
                     f"{r.candidate_actual_purchases_changed} | {pr.n_matched_conversions} | "
                     f"${r.excess_vs_p1_dr:+.4f} | [${r.ci_low_vs_p1:+.4f}, ${r.ci_high_vs_p1:+.4f}] | "
                     f"${r.mean_dr_diff_changed:+.4f} |")
    # Purchase-count correction table (P0-2)
    pc = ["| 策略 | 报告原值（错） | CSV 与独立复算（正确） |", "|---|---:|---:|"]
    orig = {"P3": 205, "M4-P_A_spend:P5": 249, "M6-L_A_spend:P5": 247,
            "M7-B_TwoPart:P5": 240, "M6-T_HGB_spend:P5": 222, "M4-P_A_spend:P6": 249}
    for label, old in orig.items():
        r = disagree[disagree.label == label].iloc[0]
        pr = pmap[(r.model_name, r.strategy)]
        assert int(pr.n_matched_conversions) == int(r.n_matched_conversions)
        pc.append(f"| {label.replace('_spend', '').replace('_TwoPart', '')} | {old} | "
                  f"**{int(pr.n_matched_conversions)}** |")
    # Stability before/after table
    b = stab_before.set_index("model_name")
    a = stab_after.set_index("model_name")
    st = ["| 模型 | 修正前 τ Pearson | 修正后 τ Pearson | 修正前 τ Spearman | 修正后 τ Spearman | 修正后 P5 动作一致率 | 修正后 DR P6 均值 ± SD |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for name in a.index:
        st.append(f"| {name} | {b.loc[name, 'tau_pearson_mean']:.4f} | "
                  f"{a.loc[name, 'tau_pearson_mean']:.4f} | — | "
                  f"{a.loc[name, 'tau_spearman_mean']:.4f} | "
                  f"{a.loc[name, 'action_agreement_p5_mean']:.4f} | "
                  f"${a.loc[name, 'v_dr_p6_mean']:.4f} ± ${a.loc[name, 'v_dr_p6_sd']:.4f} |")
    return {"disagreement": "\n".join(lines), "purchase_counts": "\n".join(pc),
            "stability": "\n".join(st)}


def main() -> None:
    dev = load_dev_frame()
    oof, policies, fold_id, mu_conv, mu_by_model = load_assets(dev)
    actions = build_all_actions(dev, mu_conv, mu_by_model)
    disagree = policy_disagreement(dev, policies, actions, mu_by_model[DR_MAIN_MODEL])
    mat, pairs, checks = policy_similarity(actions)
    fold_rank = fold_ranking_sensitivity(dev, oof, fold_id)

    disagree.to_csv(REPORTS / "phase5b_1_policy_disagreement.csv", index=False, encoding="utf-8-sig")
    mat.to_csv(REPORTS / "phase5b_1_policy_similarity.csv", encoding="utf-8-sig")
    pairs.to_csv(REPORTS / "phase5b_1_policy_similarity_pairs.csv", index=False, encoding="utf-8-sig")
    fold_rank.to_csv(REPORTS / "phase5b_1_fold_ranking.csv", index=False, encoding="utf-8-sig")

    before = pd.read_csv(REPORTS / "phase5b_before_stability_fix" / "phase5b_stability_summary.csv")
    after = pd.read_csv(REPORTS / "phase5b_1_stability_summary.csv")
    tables = build_markdown_tables(disagree, policies, before, after)
    (REPORTS / "phase5b_1_generated_tables.md").write_text(
        "# Phase 5B.1 程序自动生成的报告表格（单一数据源）\n\n"
        "## P0-2 匹配购买人数勘误\n\n" + tables["purchase_counts"] +
        "\n\n## P0-3 策略相对 P1 的决策变化\n\n" + tables["disagreement"] +
        "\n\n## P0-1 稳定性修正前后对照\n\n" + tables["stability"] + "\n", encoding="utf-8")

    # Inject auto-generated tables into the 5B report (single source of truth)
    report_path = REPORTS / "phase5b_modeling_report.md"
    text = report_path.read_text(encoding="utf-8")
    for key, marker in [("purchase_counts", "PURCHASE_COUNTS"),
                        ("disagreement", "DISAGREEMENT")]:
        s = f"<!-- AUTO_TABLE:{marker}:START -->"
        e = f"<!-- AUTO_TABLE:{marker}:END -->"
        assert s in text and e in text and text.index(s) < text.index(e)
        a, b = text.index(s) + len(s), text.index(e)
        text = text[:a] + "\n" + tables[key] + "\n" + text[b:]
    report_path.write_text(text, encoding="utf-8")
    for label, old, new in [("P3", 205, 205), ("M4-P_A:P5", 249, 215),
                            ("M6-L_A:P5", 247, 211), ("M7-B:P5", 240, 202),
                            ("M6-T_HGB:P5", 222, 200), ("M4-P_A:P6", 249, 215)]:
        assert f"| {label} | {old} | **{new}** |" in text

    result = {
        "phase": "Phase 5B.1 Policy Diagnostics & Fold Ranking Sensitivity (DEV only)",
        "test_locked": True,
        "n_disagreement_rows": len(disagree),
        "n_unique_strategies": checks["n_unique_action_vectors"],
        "similarity_checks": checks,
        "benchmarks_verified": True,
        "auuc_formula": AUUC_FORMULA,
        "rank_rule": RANK_RULE,
    }
    (REPORTS / "phase5b_1_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("Policy diagnostics complete:", len(disagree), "rows | unique action vectors:",
          checks["n_unique_action_vectors"], "| fold ranking:", len(fold_rank), "rows")


if __name__ == "__main__":
    main()
