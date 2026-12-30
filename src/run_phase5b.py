"""Phase 5B orchestrator: merge OOF, evaluate uplift/policy, run 3-seed stability."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ROOT, load_dev_frame  # noqa: E402
from policy_evaluation import evaluate_all  # noqa: E402
from stability import run_stability  # noqa: E402

REPORTS = ROOT / "reports"


def main() -> None:
    dev = load_dev_frame()
    oof1 = pd.read_parquet(REPORTS / "phase5b_1_uplift_oof.parquet")
    oof2 = pd.read_parquet(REPORTS / "phase5b_2_twopart_oof.parquet")
    oof = pd.concat([oof1, oof2], ignore_index=True)
    assert oof.groupby(["model_name", "target"]).ngroups == 12
    assert len(oof) == 12 * len(dev)
    assert not oof.duplicated(["row_id", "model_name", "target"]).any()
    assert set(oof.row_id.unique()) == set(dev.row_id)
    oof.to_parquet(REPORTS / "phase5b_oof_predictions.parquet", index=False)

    fact, uplift, policies = evaluate_all(oof, dev)
    stability = run_stability(dev)
    summary = pd.read_csv(REPORTS / "phase5b_stability_summary.csv")

    results = {
        "phase": "Phase 5B Uplift Models & Dev-OOF Policy Value (TEST LOCKED)",
        "dev_n": int(len(dev)), "dev_conversions": int(dev.conversion.sum()),
        "test_n": 12800, "test_locked": True,
        "n_oof_rows": int(len(oof)), "n_model_combinations": 12,
        "models": sorted(oof.model_name.unique().tolist()),
        "fact_metrics": fact.to_dict("records"),
        "uplift_metrics": uplift.to_dict("records"),
        "policy_values": policies.to_dict("records"),
        "stability_summary": summary.to_dict("records"),
        "discipline": "Dev-only OOF policy diagnosis; test set 12,800 untouched; no ROI / no final winner",
    }
    (REPORTS / "phase5b_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("Phase 5B evaluation complete.", flush=True)
    print("--- Fact metrics (spend) ---")
    print(fact[fact.target == "spend"][["model_name", "mae", "rmse", "mean_pred_bias",
                                       "negative_pred_fraction"]].to_string(index=False))
    print("--- Uplift AUUC (spend, Mens-No E-Mail) ---")
    print(uplift[(uplift.target == "spend") & (uplift.comparison == "Mens-No E-Mail")]
          [["model_name", "auuc", "top20_actual_uplift", "top50_actual_uplift"]].to_string(index=False))
    print("--- Policy values (DR, main unified model) ---")
    print(policies[["model_name", "strategy", "v_ipw", "v_dr", "uplift_vs_p0_dr",
                    "excess_vs_p1_dr"]].to_string(index=False))


if __name__ == "__main__":
    main()
