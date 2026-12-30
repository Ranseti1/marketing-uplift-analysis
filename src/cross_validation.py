"""Phase 5A stratified 5-fold CV framework on the locked dev set (51,200 rows).

All models share the same outer folds; stratification is segment x conversion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from features import PROC, ROOT, T_TO_SEGMENT, load_dev_frame

REPORTS = ROOT / "reports"
N_SPLITS = 5
RANDOM_STATE = 42


def make_folds(dev: pd.DataFrame, save: bool = True) -> tuple[np.ndarray, pd.DataFrame]:
    """Return fold_id per dev row (aligned to dev.index) and per-fold summary."""
    assert len(dev) == 51200 and int(dev.conversion.sum()) == 463
    strata = (dev.segment.astype(str) + "|" + dev.conversion.astype(str)).to_numpy()
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_id = np.full(len(dev), -1, dtype=int)
    for k, (_, val_idx) in enumerate(skf.split(np.zeros(len(dev)), strata)):
        fold_id[val_idx] = k
    assert (fold_id >= 0).all()
    assert len(np.unique(fold_id)) == N_SPLITS

    rows = []
    for k in range(N_SPLITS):
        val = dev.loc[fold_id == k]
        trn = dev.loc[fold_id != k]
        assert len(set(val.row_id).intersection(set(trn.row_id))) == 0
        rec = {"fold_id": k, "n_train": int(len(trn)), "n_val": int(len(val))}
        for t in (0, 1, 2):
            name = T_TO_SEGMENT[t]
            rec[f"n_train_T{t}"] = int((trn.t == t).sum())
            rec[f"n_val_T{t}"] = int((val.t == t).sum())
            rec[f"conv_train_T{t}"] = int(trn.loc[trn.t == t, "conversion"].sum())
            rec[f"conv_val_T{t}"] = int(val.loc[val.t == t, "conversion"].sum())
        rec["conv_train_total"] = int(trn.conversion.sum())
        rec["conv_val_total"] = int(val.conversion.sum())
        rec["visit_train_total"] = int(trn.visit.sum())
        rec["visit_val_total"] = int(val.visit.sum())
        rows.append(rec)
    summary = pd.DataFrame(rows)
    assert summary.conv_val_total.sum() == 463
    assert summary.visit_val_total.sum() == 7521
    assert summary.n_val.sum() == 51200

    if save:
        PROC.mkdir(parents=True, exist_ok=True)
        REPORTS.mkdir(parents=True, exist_ok=True)
        idx = pd.DataFrame({"row_id": dev.row_id.to_numpy(), "fold_id": fold_id,
                            "segment": dev.segment.to_numpy(), "conversion": dev.conversion.to_numpy()})
        idx.to_csv(PROC / "dev_fold_indices.csv", index=False, encoding="utf-8-sig")
        summary.to_csv(REPORTS / "phase5a_fold_summary.csv", index=False, encoding="utf-8-sig")
    return fold_id, summary


def inner_cv(n_splits: int = 3, random_state: int = RANDOM_STATE) -> StratifiedKFold:
    """Inner CV used for hyperparameter selection inside each training fold."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


if __name__ == "__main__":
    dev = load_dev_frame()
    folds, summ = make_folds(dev)
    print("Fold summary:")
    print(summ[["fold_id", "n_val", "n_val_T0", "n_val_T1", "n_val_T2",
                "conv_val_T0", "conv_val_T1", "conv_val_T2", "conv_val_total", "visit_val_total"]].to_string(index=False))
