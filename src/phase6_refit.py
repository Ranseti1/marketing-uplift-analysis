"""Phase 6 step 0: freeze final candidate models on the full dev set (51,200).

Pre-registered in docs/phase6_validation_plan.md v2. Uses DEV ONLY.
Produces:
  reports/phase6_model_manifest.json
  reports/phase6_frozen_models.joblib

No test outcome variables are read anywhere in this module.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_models import _select_logistic_nested  # noqa: E402
from features import (FeatureBuilder, ROOT, build_interaction_design,  # noqa: E402
                      feature_diagnostics, load_dev_frame)
from uplift_models import _tune_m4p, _tune_single_arm_linear  # noqa: E402

REPORTS = ROOT / "reports"
SEED = 42

# Frozen values from docs/phase6_validation_plan.md v2 (derived by full-dev inner 3-fold CV, seed=42)
FROZEN_M3_C = 0.1
FROZEN_M4P = (1000, 1000000)
FROZEN_M6L_ALPHA = {0: 3000, 1: 100000, 2: 30000}
FROZEN_M7_GLOBAL_POS_MEAN = 113.82876889848812


def fit_all_models(dev: pd.DataFrame) -> dict:
    """Fit the four pre-registered final models on full dev, asserting frozen params."""
    fb_diag = feature_diagnostics(FeatureBuilder("A").fit(dev).transform(dev))
    assert fb_diag["n_features"] == 9 and fb_diag["pass"], fb_diag
    assert list(dev.columns).count("spend") == 1

    # 1) M3_LogitInteract_A_conversion (B2/B3 probability baseline + M7 stage 1)
    C, m3_score, m3_model, m3_fb, m3_grid = _select_logistic_nested(
        dev, "A", "conversion", SEED)
    assert C == FROZEN_M3_C, f"M3 C drift: {C} != {FROZEN_M3_C}"

    # 2) M4-P_A_spend: two-step (unpenalized OLS arm means -> Ridge on residuals)
    ab, ai, m4p_score, m4p_fit, m4p_grid = _tune_m4p(dev, "A", SEED)
    assert (ab, ai) == FROZEN_M4P, f"M4-P params drift: {(ab, ai)}"

    # 3) M6-L_A_spend: per-arm independent alpha selection on full dev arm subsets
    m6l_arms = {}
    m6l_scores = {}
    for arm in (0, 1, 2):
        arm_df = dev.loc[dev.t == arm].reset_index(drop=True)
        val, fb, model, rows, metric = _tune_single_arm_linear(arm_df, "spend", SEED)
        assert val == FROZEN_M6L_ALPHA[arm], f"M6-L arm {arm} alpha drift: {val}"
        m6l_arms[arm] = (fb, model)
        m6l_scores[arm] = min(r["inner_cv_score"] for r in rows)

    # 4) M7-A_TwoPart: M3 stage-1 probabilities * global positive mean
    a_global = float(dev.loc[dev.conversion == 1, "spend"].mean())
    assert abs(a_global - FROZEN_M7_GLOBAL_POS_MEAN) < 1e-9, a_global

    return {
        "M3_LogitInteract_A_conversion": {
            "role": "B2/B3 purchase probability baseline; M7 stage 1",
            "params": {"C": C},
            "inner_cv_metric": "log_loss", "inner_cv_score": m3_score,
            "grid": [{"C": r["param_value"], "score": r["inner_cv_score"]} for r in m3_grid],
            "fb": m3_fb, "model": m3_model,
        },
        "M4-P_A_spend": {
            "role": "partially regularized income model; main DR evaluation model; B4-A",
            "params": {"alpha_base": ab, "alpha_int": ai, "scale": float(np.sqrt(ab / ai))},
            "implementation": "two-step: unpenalized OLS intercept+treatment main effects, then Ridge(alpha=alpha_base, fit_intercept=True) on residuals of [X, scale*X*T_M, scale*X*T_W]; NOT a strict joint partial-penalty least squares",
            "inner_cv_metric": "mse", "inner_cv_score": m4p_score,
            "fit": m4p_fit,
        },
        "M6-L_A_spend": {
            "role": "independent linear T-Learner; B4-C",
            "params": {"alpha_by_arm": {str(k): v for k, v in FROZEN_M6L_ALPHA.items()}},
            "implementation": "per-arm FeatureBuilder('A') + Ridge(alpha selected by arm-specific inner 3-fold CV on full dev arm subset)",
            "inner_cv_metric": "mse",
            "inner_cv_score_by_arm": {str(k): v for k, v in m6l_scores.items()},
            "arms": m6l_arms,
        },
        "M7-A_TwoPart": {
            "role": "Two-Part income model; DR sensitivity evaluation model; B4-B",
            "params": {"global_positive_mean": a_global, "n_positive_dev": int(dev.conversion.sum())},
            "implementation": "E[Spend|X,T] = P(Conversion=1|X,T) from frozen M3_LogitInteract_A_conversion * global positive-spend mean on full dev",
            "inner_cv_metric": "none", "inner_cv_score": None,
            "stage1_model": "M3_LogitInteract_A_conversion",
        },
    }


def predict_three_arms(frozen: dict, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Generate three-arm predictions on pre-experiment features only.

    Returns dict with keys:
      conv_p0, conv_p1, conv_p2
      m4p_mu0/1/2, m7a_mu0/1/2, m6l_mu0/1/2
    """
    n = len(df)
    assert {"history", "recency", "mens", "womens", "newbie", "channel", "zip_code"}.issubset(df.columns)
    assert not {"visit", "conversion", "spend", "segment"}.intersection(df.columns), \
        "Prediction input must NOT contain outcome or treatment columns"

    # M3 conversion probabilities
    X3 = frozen["M3_LogitInteract_A_conversion"]["fb"].transform(df)
    cmu = []
    for t in (0, 1, 2):
        M, _ = build_interaction_design(X3, np.full(n, t, dtype=int))
        cmu.append(frozen["M3_LogitInteract_A_conversion"]["model"].predict_proba(M)[:, 1])
    cmu = np.column_stack(cmu)
    assert ((cmu >= 0) & (cmu <= 1)).all()

    # M4-P_A spend
    from uplift_models import _predict_m4p
    m4mu = np.column_stack(_predict_m4p(
        frozen["M4-P_A_spend"]["fit"], df))

    # M7-A Two-Part
    a_global = frozen["M7-A_TwoPart"]["params"]["global_positive_mean"]
    m7mu = cmu * a_global

    # M6-L_A per-arm
    m6mu = np.column_stack([
        frozen["M6-L_A_spend"]["arms"][t][1].predict(
            frozen["M6-L_A_spend"]["arms"][t][0].transform(df).to_numpy(dtype=float))
        for t in (0, 1, 2)
    ])

    out = {"conv_p0": cmu[:, 0], "conv_p1": cmu[:, 1], "conv_p2": cmu[:, 2]}
    for prefix, arr in [("m4p_mu", m4mu), ("m7a_mu", m7mu), ("m6l_mu", m6mu)]:
        for t in (0, 1, 2):
            out[f"{prefix}{t}"] = arr[:, t]
    return out


def main() -> None:
    dev = load_dev_frame()
    frozen = fit_all_models(dev)
    raw_csv = ROOT / "data" / "raw" / "hillstrom.csv"
    md5 = hashlib.md5(raw_csv.read_bytes()).hexdigest()
    cfg = json.loads((ROOT / "data" / "processed" / "split_config.json").read_text(encoding="utf-8"))
    assert md5 == cfg["raw_csv_md5"]

    manifest = {
        "phase": "Phase 6 frozen final models (DEV 51,200 refit; TEST outcomes untouched)",
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "random_seed": SEED,
        "data_version": {
            "raw_csv": "data/raw/hillstrom.csv", "raw_csv_md5": md5,
            "n_rows": 64000, "dev_n": 51200, "dev_conversions": 463,
            "test_n": 12800, "split_seed": 42,
        },
        "feature_set_A": {
            "n_features": 9, "columns": feature_diagnostics(
                FeatureBuilder("A").fit(dev).transform(dev))["columns"],
            "interaction_design_columns": 29,
        },
        "hyperparameter_selection_rule": (
            "Full-dev (51,200) inner 3-fold stratified CV with seed=42, identical grids/scoring/tie-break "
            "as Phase 5A/5B; M6-L_A selected separately per arm on its full-dev arm subset; "
            "Ridge tie-break = smaller alpha, Logistic tie-break = larger C; no mode tie."
        ),
        "models": {
            name: {k: v for k, v in info.items() if k not in ("fb", "model", "fit", "arms")}
            for name, info in frozen.items()
        },
        "dr_evaluation": {
            "main_model": "M4-P_A_spend", "sensitivity_model": "M7-A_TwoPart",
            "ipw": "e = 1/3 (known randomized assignment)",
        },
        "frozen_artifact": "reports/phase6_frozen_models.joblib",
        "pre_registration": "docs/phase6_validation_plan.md v2",
    }
    (REPORTS / "phase6_model_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    joblib.dump(frozen, REPORTS / "phase6_frozen_models.joblib", compress=3)
    print("Phase 6 step 0: frozen 4 models on full dev.", flush=True)
    for name, info in manifest["models"].items():
        print(f"  {name}: {info['params']}", flush=True)


if __name__ == "__main__":
    main()
