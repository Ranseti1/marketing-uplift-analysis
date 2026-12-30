"""Phase 5A/5A.1 feature engineering with strict fold-local fitting (DEV set only).

Feature Set A: raw base features (standardized recency, log1p(history), binary flags, OHE).
Feature Set B: business-derived features (non-equivalent replacements, fold-local
               quantile bands, history x recency interaction).
Feature Set C: low-degree B-spline nonlinear representation of history and recency.

Phase 5A.1 (Codex review) fixes:
  - Channel coding unified across A/B/C: full channel one-hot (Web reference) with
    `channel_Phone` and `channel_Multichannel`; the redundant `is_multichannel`
    column is removed so no exact duplicate encoding exists.
  - Feature C drops raw `recency_z` and `log_history_z` because they are linearly
    redundant with the spline basis; all other A/C controls are identical so the
    A-vs-C comparison isolates the nonlinear representation.
  - `feature_diagnostics()` checks duplicate columns, constant columns and rank.

Red lines enforced: visit / conversion / spend / segment / row_id never enter X.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "hillstrom.csv"
PROC = ROOT / "data" / "processed"
SPLIT_CSV = PROC / "split_indices.csv"
SPLIT_CFG = PROC / "split_config.json"

SEGMENT_TO_T = {"No E-Mail": 0, "Mens E-Mail": 1, "Womens E-Mail": 2}
T_TO_SEGMENT = {v: k for k, v in SEGMENT_TO_T.items()}
FEATURE_VERSIONS = ("A", "B", "C")
FORBIDDEN_FEATURES = {"visit", "conversion", "spend", "segment", "row_id",
                      "t", "actual_treatment", "actual_outcome", "fold_id"}
CHANNEL_CATS = ["Web", "Phone", "Multichannel"]
ZIP_CATS = ["Suburban", "Urban", "Rural"]
PREF_CATS = ["Mens Only", "Womens Only", "Both"]


def load_dev_frame() -> pd.DataFrame:
    """Load locked dev split with integrity checks; never reads test rows."""
    cfg = json.loads(SPLIT_CFG.read_text(encoding="utf-8"))
    md5 = hashlib.md5(RAW_CSV.read_bytes()).hexdigest()
    assert md5 == cfg["raw_csv_md5"], f"Raw CSV MD5 mismatch: {md5}"
    df = pd.read_csv(RAW_CSV)
    sp = pd.read_csv(SPLIT_CSV)
    assert len(df) == cfg["n_rows"] == 64000
    assert sp.row_id.is_unique and sp.row_id.between(0, len(df) - 1).all()
    assert (sp.segment.values == df.segment.values).all()
    assert (sp.conversion.values == df.conversion.values).all()
    dev_ids = sp.loc[sp.split == "dev", "row_id"].to_numpy()
    assert len(dev_ids) == cfg["dev_n"] == 51200
    assert len(sp.loc[sp.split == "test", "row_id"]) == cfg["test_n"] == 12800
    assert set(df.segment.unique()) == set(SEGMENT_TO_T.keys())
    dev = df.loc[dev_ids].copy().reset_index(drop=True)
    dev.insert(0, "row_id", dev_ids)
    dev["t"] = dev.segment.map(SEGMENT_TO_T).astype(int)
    dev["zip_code"] = dev.zip_code.replace({"Surburban": "Suburban"})
    assert (dev.zip_code.isin(ZIP_CATS)).all()
    assert (dev.channel.isin(CHANNEL_CATS)).all()
    assert int(dev.conversion.sum()) == cfg["dev_conversions"] == 463
    assert int(dev.visit.sum()) == 7521
    assert abs(float(dev.spend.sum()) - 52702.72) < 1e-6
    assert (dev.spend.gt(0) == dev.conversion.eq(1)).all()
    return dev


def assert_no_target_leakage(feature_names) -> None:
    bad = FORBIDDEN_FEATURES.intersection(set(feature_names))
    assert not bad, f"Forbidden columns in feature matrix: {sorted(bad)}"


def _unique_cuts(values: np.ndarray, ps: tuple[float, ...]) -> list[float]:
    cuts = sorted(set(float(np.quantile(values, p)) for p in ps))
    return cuts


class FeatureBuilder:
    """Fit all distribution-dependent transforms on the training fold only."""

    def __init__(self, version: str, random_state: int = 42):
        assert version in FEATURE_VERSIONS, f"Unknown feature version: {version}"
        self.version = version
        self.random_state = random_state
        self.fitted = False
        self.stats: dict = {}

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self.stats = {"version": self.version, "n_fit": int(len(df))}
        h = np.log1p(df.history.to_numpy(dtype=float))
        r = df.recency.to_numpy(dtype=float)
        self.stats["log_history_mean"] = float(h.mean())
        self.stats["log_history_std"] = float(h.std(ddof=0))
        self.stats["recency_mean"] = float(r.mean())
        self.stats["recency_std"] = float(r.std(ddof=0))

        self.s_log_history = StandardScaler().fit(h.reshape(-1, 1))
        self.s_recency = StandardScaler().fit(r.reshape(-1, 1))
        self.ohe_zip = OneHotEncoder(categories=[ZIP_CATS], drop="first",
                                     sparse_output=False, handle_unknown="ignore").fit(df[["zip_code"]])
        self.ohe_channel = OneHotEncoder(categories=[CHANNEL_CATS], drop="first",
                                         sparse_output=False, handle_unknown="ignore").fit(df[["channel"]])
        self.ohe_pref = OneHotEncoder(categories=[PREF_CATS], drop="first",
                                      sparse_output=False, handle_unknown="ignore").fit(
            self._preference(df)[["product_preference"]])

        if self.version == "B":
            self.recency_cuts = _unique_cuts(r, (0.25, 0.50, 0.75))
            self.history_cuts = _unique_cuts(df.history.to_numpy(dtype=float), (0.20, 0.40, 0.60, 0.80))
            self.stats["recency_band_cuts"] = self.recency_cuts
            self.stats["history_quintile_cuts"] = self.history_cuts
        if self.version == "C":
            self.sp_log_history = SplineTransformer(n_knots=5, degree=3, knots="quantile",
                                                    include_bias=False).fit(h.reshape(-1, 1))
            self.sp_recency = SplineTransformer(n_knots=4, degree=3, knots="quantile",
                                                include_bias=False).fit(r.reshape(-1, 1))
            self.stats["spline_log_history_knots"] = self.sp_log_history.bsplines_[0].t.tolist()
            self.stats["spline_recency_knots"] = self.sp_recency.bsplines_[0].t.tolist()
        self.fitted = True
        return self

    @staticmethod
    def _preference(df: pd.DataFrame) -> pd.DataFrame:
        pref = np.where(df.mens.eq(1),
                        np.where(df.womens.eq(1), "Both", "Mens Only"),
                        np.where(df.womens.eq(1), "Womens Only", "Neither"))
        return pd.DataFrame({"product_preference": pref}, index=df.index)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.fitted, "FeatureBuilder must be fitted on the training fold first"
        out = pd.DataFrame(index=df.index)
        h = np.log1p(df.history.to_numpy(dtype=float))
        r = df.recency.to_numpy(dtype=float)
        if self.version in ("A", "C"):
            if self.version == "A":
                out["recency_z"] = self.s_recency.transform(r.reshape(-1, 1)).ravel()
                out["log_history_z"] = self.s_log_history.transform(h.reshape(-1, 1)).ravel()
            out["mens"] = df.mens.to_numpy(dtype=float)
            out["womens"] = df.womens.to_numpy(dtype=float)
            out["newbie"] = df.newbie.to_numpy(dtype=float)
            c = pd.DataFrame(self.ohe_channel.transform(df[["channel"]]), index=df.index,
                             columns=[f"channel_{c.replace(' ', '_')}" for c in CHANNEL_CATS[1:]])
            z = pd.DataFrame(self.ohe_zip.transform(df[["zip_code"]]), index=df.index,
                             columns=[f"zip_{c}" for c in ZIP_CATS[1:]])
            out = pd.concat([out, c, z], axis=1)
        if self.version == "B":
            out["recency_z"] = self.s_recency.transform(r.reshape(-1, 1)).ravel()
            out["log_history_z"] = self.s_log_history.transform(h.reshape(-1, 1)).ravel()
            out["is_29_99"] = df.history.round(2).eq(29.99).to_numpy(dtype=float)
            out["newbie"] = df.newbie.to_numpy(dtype=float)
            pref = pd.DataFrame(self.ohe_pref.transform(self._preference(df)), index=df.index,
                                columns=[f"pref_{c.replace(' ', '_')}" for c in PREF_CATS[1:]])
            c = pd.DataFrame(self.ohe_channel.transform(df[["channel"]]), index=df.index,
                             columns=[f"channel_{c.replace(' ', '_')}" for c in CHANNEL_CATS[1:]])
            z = pd.DataFrame(self.ohe_zip.transform(df[["zip_code"]]), index=df.index,
                             columns=[f"zip_{c}" for c in ZIP_CATS[1:]])
            rb = np.asarray(pd.cut(r, bins=[-np.inf] + self.recency_cuts + [np.inf],
                                   labels=range(len(self.recency_cuts) + 1), right=True).astype(int))
            hb = pd.cut(df.history.to_numpy(dtype=float),
                        bins=[-np.inf] + self.history_cuts + [np.inf],
                        labels=[f"Q{i}" for i in range(1, len(self.history_cuts) + 2)],
                        right=True).astype(str)
            for j in range(1, len(self.recency_cuts) + 1):
                out[f"recency_band_{j}"] = (rb == j).astype(float)
            for q in sorted(set(hb))[1:]:
                out[f"history_quintile_{q}"] = (hb == q).astype(float)
            out["log_history_x_recency"] = out["log_history_z"] * out["recency_z"]
            out = pd.concat([out, pref, c, z], axis=1)
        if self.version == "C":
            hs = self.sp_log_history.transform(h.reshape(-1, 1))
            rs = self.sp_recency.transform(r.reshape(-1, 1))
            for j in range(hs.shape[1]):
                out[f"spline_log_history_{j}"] = hs[:, j]
            for j in range(rs.shape[1]):
                out[f"spline_recency_{j}"] = rs[:, j]
        out = out.astype(float)
        assert_no_target_leakage(out.columns)
        assert np.isfinite(out.to_numpy()).all(), "Non-finite values in feature matrix"
        return out


def feature_diagnostics(X: pd.DataFrame, tol: float = 1e-10) -> dict:
    """Audit duplicate columns, constant columns and exact linear dependence."""
    cols = list(X.columns)
    M = X.to_numpy(dtype=float)
    dup_pairs = []
    for i in range(M.shape[1]):
        for j in range(i + 1, M.shape[1]):
            if np.max(np.abs(M[:, i] - M[:, j])) <= tol:
                dup_pairs.append((cols[i], cols[j]))
    const = [c for c in cols if float(np.std(X[c].to_numpy(dtype=float))) <= tol]
    col_norms = np.linalg.norm(M, axis=0)
    scaled = M / np.where(col_norms > 0, col_norms, 1.0)
    s = np.linalg.svd(scaled, compute_uv=False)
    rank = int(np.sum(s > tol * s[0]))
    return {
        "n_features": int(M.shape[1]),
        "n_rows": int(M.shape[0]),
        "columns": cols,
        "duplicate_column_pairs": dup_pairs,
        "constant_columns": const,
        "numeric_rank": rank,
        "linear_dependence_count": int(M.shape[1] - rank),
        "min_singular_ratio": float(s[-1] / s[0]),
        "pass": (len(dup_pairs) == 0 and len(const) == 0),
    }


def build_interaction_design(X: pd.DataFrame, t: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Build [X, T_M, T_W, X*T_M, X*T_W] design matrix for a fixed treatment coding."""
    t = np.asarray(t, dtype=int)
    assert set(np.unique(t)).issubset({0, 1, 2})
    tm = (t == 1).astype(float)[:, None]
    tw = (t == 2).astype(float)[:, None]
    xv = X.to_numpy(dtype=float)
    cols = [X.columns.tolist(), ["T_Mens", "T_Womens"],
            [f"{c}_x_T_Mens" for c in X.columns], [f"{c}_x_T_Womens" for c in X.columns]]
    M = np.column_stack([xv, tm, tw, xv * tm, xv * tw])
    names = [n for group in cols for n in group]
    assert not FORBIDDEN_FEATURES.intersection(names)
    return M, names
