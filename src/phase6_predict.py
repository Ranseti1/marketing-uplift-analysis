"""Phase 6 step A: frozen test-set predictions and policy actions (OUTCOMES NOT LOADED).

Reads ONLY:
  - reports/phase6_frozen_models.joblib + phase6_model_manifest.json
  - data/raw/hillstrom.csv with usecols restricted to pre-experiment features
  - data/processed/split_indices.csv with usecols=['row_id','split']

Writes:
  - reports/phase6_frozen_predictions.parquet
  - reports/phase6_frozen_policy_actions.parquet

Never loads `segment`, `visit`, `conversion`, or `spend` from the test set.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ROOT, ZIP_CATS  # noqa: E402
from phase6_refit import predict_three_arms  # noqa: E402

REPORTS = ROOT / "reports"
BUDGET_Q = (10, 20, 30, 50)
STRATEGY_SCORE = {
    "B1": "history",
    "B2": "conv_p0",
    "B3": "conv_p1",
    "B4-A": "m4p_tau_mens",
    "B4-B": "m7a_tau_mens",
    "B4-C": "m6l_tau_mens",
}


def top_k_by_score(score: np.ndarray, row_id: np.ndarray, k: int) -> np.ndarray:
    """Deterministic top-k boolean mask: score descending, ties broken by row_id ascending."""
    assert len(score) == len(row_id) and k <= len(score)
    order = np.lexsort((row_id, -score))
    sel = np.zeros(len(score), dtype=int)
    sel[order[:k]] = 1
    return sel


def main() -> None:
    manifest = json.loads((REPORTS / "phase6_model_manifest.json").read_text(encoding="utf-8"))
    frozen = joblib.load(REPORTS / "phase6_frozen_models.joblib")
    assert manifest["data_version"]["test_n"] == 12800

    # Strict column whitelist: no experiment assignment or outcome columns enter this step
    raw = pd.read_csv(
        ROOT / "data" / "raw" / "hillstrom.csv",
        usecols=["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"],
    )
    assert not {"segment", "visit", "conversion", "spend"}.intersection(raw.columns)
    sp = pd.read_csv(ROOT / "data" / "processed" / "split_indices.csv",
                     usecols=["row_id", "split"])
    test_ids = sp.loc[sp.split == "test", "row_id"].to_numpy()
    assert len(test_ids) == 12800 and len(np.unique(test_ids)) == 12800
    assert (np.arange(len(raw)) == np.arange(len(raw))).all()
    df = raw.loc[test_ids].copy().reset_index(drop=True)
    df.insert(0, "row_id", test_ids)
    df["zip_code"] = df.zip_code.replace({"Surburban": "Suburban"})
    assert df.zip_code.isin(ZIP_CATS).all()

    pred = predict_three_arms(frozen, df)
    pred_df = pd.DataFrame({"row_id": test_ids})
    for k, v in pred.items():
        pred_df[k] = np.asarray(v, dtype=float)
    for prefix in ("m4p", "m7a", "m6l"):
        pred_df[f"{prefix}_tau_mens"] = pred_df[f"{prefix}_mu1"] - pred_df[f"{prefix}_mu0"]
        pred_df[f"{prefix}_tau_womens"] = pred_df[f"{prefix}_mu2"] - pred_df[f"{prefix}_mu0"]
    pred_df["history"] = df.history.to_numpy(dtype=float)
    pred_df["recency"] = df.recency.to_numpy(dtype=float)
    assert pred_df.notna().all().all()
    assert pred_df.row_id.is_unique and len(pred_df) == 12800
    pred_df.to_parquet(REPORTS / "phase6_frozen_predictions.parquet", index=False)

    # Frozen policy actions & budget selections (all derived from frozen predictions only)
    n = len(pred_df)
    act = pd.DataFrame({"row_id": test_ids})
    act["P0"] = 0
    act["P1"] = 1
    act["P2"] = 2
    mens_only = (df.mens.to_numpy() == 1) & (df.womens.to_numpy() == 0)
    womens_only = (df.mens.to_numpy() == 0) & (df.womens.to_numpy() == 1)
    act["P3"] = np.where(mens_only, 1, np.where(womens_only, 2, 1)).astype(int)

    for prefix, name in [("m4p", "M4-P_A_spend"), ("m7a", "M7-A_TwoPart"), ("m6l", "M6-L_A_spend")]:
        tm = pred_df[f"{prefix}_tau_mens"].to_numpy()
        tw = pred_df[f"{prefix}_tau_womens"].to_numpy()
        best = np.where(tm >= tw, 1, 2)
        act[f"P5__{name}"] = best.astype(int)
        act[f"P6__{name}"] = np.where(np.maximum(tm, tw) > 0, best, 0).astype(int)

    tie_summary = {}
    for strategy, col in STRATEGY_SCORE.items():
        score = pred_df[col].to_numpy(dtype=float)
        act[f"rank_score__{strategy}"] = score
        # exact ties at the k-th score, deterministic row_id tie-break already fixed
        unique, counts = np.unique(score, return_counts=True)
        tie_summary[strategy] = {
            "n_duplicate_score_values": int((counts > 1).sum()),
            "n_rows_in_tied_values": int(counts[counts > 1].sum()),
            "tie_rule": "score descending, row_id ascending",
        }
        for q in BUDGET_Q:
            k = int(round(n * q / 100.0))
            act[f"sel__{strategy}__q{q}"] = top_k_by_score(score, test_ids, k)
            assert int(act[f"sel__{strategy}__q{q}"].sum()) == k

    assert act.notna().all().all()
    assert act.row_id.is_unique and len(act) == 12800
    act.to_parquet(REPORTS / "phase6_frozen_policy_actions.parquet", index=False)

    summary = {
        "step": "A: frozen predictions and policy actions",
        "n_test": n, "n_columns_predictions": len(pred_df.columns),
        "n_columns_actions": len(act.columns),
        "data_columns_loaded": ["recency", "history", "mens", "womens", "zip_code", "newbie", "channel",
                                "split_indices.row_id", "split_indices.split"],
        "outcome_columns_loaded": [],
        "tie_summary": tie_summary,
        "budget_counts": {f"q{q}": int(round(n * q / 100.0)) for q in BUDGET_Q},
    }
    (REPORTS / "phase6_frozen_step_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("Phase 6 step A: frozen predictions & policy actions written; outcomes untouched.", flush=True)
    print("  predictions:", pred_df.shape, "| actions:", act.shape, flush=True)


if __name__ == "__main__":
    main()
