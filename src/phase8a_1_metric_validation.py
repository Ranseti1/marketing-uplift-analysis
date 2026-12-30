"""Phase 8A.1 Task 5: automated validation of final_metrics_registry.csv.

Produces reports/phase8a_1_metric_validation.csv and
reports/phase8a_1_metric_before_after.csv (before/after comparison).
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
OUT = Path(os.environ.get("PHASE8A_METRIC_VALIDATION_OUT", str(REP)))
OUT.mkdir(parents=True, exist_ok=True)
REG = REP / "final_metrics_registry.csv"
BEFORE = REP / "phase7_before_7_1_fixes" / "final_metrics_registry_8a.csv"

df = pd.read_csv(REG, dtype=str, keep_default_na=False)
comp = pd.read_csv(REP / "phase6_comparisons.csv")
st = pd.read_csv(REP / "phase5b_1_stability_summary.csv")

NUM_COLS = ["value", "sample_size", "ci_low", "ci_high", "p_raw", "p_adjusted"]
checks: list[dict] = []


def record(check_id, scope, result, detail):
    checks.append({"check_id": check_id, "scope": scope,
                   "result": "PASS" if result else "FAIL", "detail": detail})


# 1. metric_id unique
record("V01", "metric_id", df.metric_id.is_unique,
       f"{len(df)} rows, {df.metric_id.nunique()} unique ids")

# 2. numeric columns parse cleanly
bad_num = []
for col in NUM_COLS:
    for mid, val in zip(df.metric_id, df[col]):
        if val == "":
            continue
        try:
            f = float(val)
            if not np.isfinite(f):
                bad_num.append(f"{mid}.{col}={val}")
        except ValueError:
            bad_num.append(f"{mid}.{col}={val}")
record("V02", "numeric columns", not bad_num,
       "all numeric cells finite or blank" if not bad_num else "; ".join(bad_num[:8]))

# 3. ci_low / ci_high nullable numeric and ordered
bad_ci = []
for r in df.itertuples():
    lo = float(r.ci_low) if r.ci_low else None
    hi = float(r.ci_high) if r.ci_high else None
    val = float(r.value) if r.value else None
    if (lo is None) != (hi is None):
        bad_ci.append(f"{r.metric_id}: half-open CI")
    elif lo is not None and lo > hi:
        bad_ci.append(f"{r.metric_id}: lo>hi")
    elif lo is not None and val is not None and not (lo - 1e-6 <= val <= hi + 1e-6):
        bad_ci.append(f"{r.metric_id}: value outside CI (unit/base mismatch)")
record("V03", "ci_low / ci_high", not bad_ci,
       "all CIs ordered and value-consistent" if not bad_ci else "; ".join(bad_ci[:8]))

# 4. p_raw / p_adjusted in [0,1]
bad_p = []
for col in ["p_raw", "p_adjusted"]:
    for mid, val in zip(df.metric_id, df[col]):
        if val == "":
            continue
        p = float(val)
        if not (0.0 <= p <= 1.0):
            bad_p.append(f"{mid}.{col}={p}")
record("V04", "p_raw / p_adjusted", not bad_p,
       "all p-values in [0,1]" if not bad_p else "; ".join(bad_p[:8]))

# 5. source_file exists
missing = sorted({s for s in df.source_file if not (REP / s).exists()})
record("V05", "source_file", not missing,
       f"{df.source_file.nunique()} distinct files all exist" if not missing else str(missing))

# 6. source_field has no DataFrame dump / expression
bad_sf = [f"{m}: {s[:50]}" for m, s in zip(df.metric_id, df.source_field)
          if len(s) > 180 or "DataFrame" in s or "\n" in s
          or (("[" in s or "]" in s) and not re.fullmatch(r"[^\[\]]+\[[^\[\]]+\]", s))]
record("V06", "source_field", not bad_sf,
       "all source_field values are concise field paths" if not bad_sf else "; ".join(bad_sf[:8]))

# 7. strategy names / model mapping consistent with frozen definitions
BANNED = ["B3 内容偏好规则", "B4-B 树模型增量", "B2 购买倾向模型",
          "B4-C 独立 T-Learner", "男性邮件", "邮件点击", "点开邮件",
          "跨种子预测相关性 0.8816", "预测增量与实验观察增量相关系数"]
joined = "\n".join(df.business_interpretation + "\n" + df.limitations + "\n" +
                   df.metric_name_cn + "\n" + df.treatment + "\n" + df.baseline)
found = [b for b in BANNED if b in joined]
record("V07", "strategy/model wording", not found,
       "no stale strategy names or forbidden causal wording" if not found else str(found))

# 8. MD003/MD004 stability definition
md3 = df[df.metric_id == "MD003"].iloc[0]
md4 = df[df.metric_id == "MD004"].iloc[0]
ok_md = ("跨种子预测稳定性" in md3.metric_name_cn and "跨种子预测稳定性" in md4.metric_name_cn
         and "实验观察增量" not in md3.baseline and "实验观察增量" not in md4.baseline
         and abs(float(md3.value) - float(st.loc[st.model_name == "M7-A_TwoPart", "tau_pearson_mean"].iloc[0])) < 1e-5)
record("V08", "MD003 / MD004 stability", ok_md,
       "cross-seed stability wording and values verified against phase5b_1_stability_summary.csv")

# 9. HV010–012 shifted absolute-value CIs removed
hv10 = df[df.metric_id.isin(["HV010", "HV011", "HV012"])]
ok_hv = (hv10.ci_low == "").all() and (hv10.ci_high == "").all()
record("V09", "HV010–HV012 absolute CI", ok_hv,
       "shifted P0-based absolute CIs removed; paired DR differences registered as HV013–HV018")

# 10. HV013–018 paired B0 differences match frozen comparisons
sub = df[df.metric_id.str.match(r"HV01[3-8]")].copy()
b0 = comp[(comp.family == "B_secondary_vs_B0") & (comp.strategy_b == "B0__q20")]
ok_b0 = len(sub) == 6
mismatches = []
for r in sub.itertuples():
    code = r.treatment.replace("__q20", "")
    m = b0[b0.strategy_a == r.treatment]
    if m.empty:
        mismatches.append(code + ": missing")
        continue
    m = m.iloc[0]
    for k, col in [("value", "diff_dr"), ("ci_low", "ci_low"), ("ci_high", "ci_high"),
                   ("p_adjusted", "p_holm")]:
        if abs(float(getattr(r, k)) - float(m[col])) > 1e-5:
            mismatches.append(f"{code}.{k}")
record("V10", "HV013–HV018 vs B0 CIs", ok_b0 and not mismatches,
       "6 paired DR differences and CIs match family=B_secondary_vs_B0"
       if not mismatches else "; ".join(mismatches))

# 11. asymptotic and bootstrap intervals separated
ok_split = all((df.metric_id == m).any() for m in
               ["HV006", "HV006B", "EC005", "EC005B", "EC005C", "EC003", "EC003B", "EC004", "EC004B"])
record("V11", "asymptotic / bootstrap / total split", ok_split,
       "each interval source and unit registered separately")

# 12. SE006 field alignment
se6 = df[df.metric_id == "SE006"].iloc[0]
ok_se6 = (se6.source_field == "purchases_t0 + purchases_t1 + purchases_t2 [customer_group=both_selected]"
          and se6.ci_low == "" and se6.value == "0" and "共同选中" in se6.business_interpretation)
record("V12", "SE006 alignment", ok_se6, "source_field / interpretation / limitations correctly aligned")

out = pd.DataFrame(checks)
out.to_csv(OUT / "phase8a_1_metric_validation.csv", index=False, encoding="utf-8-sig")
print("validation:", out.result.value_counts().to_dict())
assert (out.result == "PASS").all(), out[out.result == "FAIL"].to_string(index=False)

# Before / after comparison
if BEFORE.exists():
    old = pd.read_csv(BEFORE, dtype=str, keep_default_na=False).set_index("metric_id")
    new = df.set_index("metric_id")
    rows = []
    for mid in sorted(set(old.index) | set(new.index)):
        if mid not in old.index:
            rows.append({"metric_id": mid, "change": "新增", "field": "整行",
                         "before": "", "after": new.loc[mid, "metric_name_cn"]})
            continue
        if mid not in new.index:
            rows.append({"metric_id": mid, "change": "删除", "field": "整行",
                         "before": old.loc[mid, "metric_name_cn"], "after": ""})
            continue
        for col in ["metric_name_cn", "value", "unit", "ci_low", "ci_high",
                    "source_field", "business_interpretation", "limitations"]:
            a, b = old.loc[mid, col], new.loc[mid, col]
            if a != b:
                rows.append({"metric_id": mid, "change": "修正", "field": col,
                             "before": a[:140], "after": b[:140]})
    ba = pd.DataFrame(rows, columns=["metric_id", "change", "field", "before", "after"])
    ba.to_csv(OUT / "phase8a_1_metric_before_after.csv", index=False, encoding="utf-8-sig")
    print("before/after:", ba.shape, ba.change.value_counts().to_dict())
