"""Phase 8A.1: single source of truth for portfolio strategy names, mappings and wording.

All display deliverables (figures, one-page summary, PPT, case study, metrics registry)
must import from this module so that strategy labels, underlying models and evidence
levels never drift from the frozen Phase 6 artifacts.

Frozen mapping evidence:
  - reports/phase6_model_manifest.json (model roles)
  - src/phase6_predict.py (B2 = conv_p0, B3 = conv_p1)
  - reports/phase6_comparisons.csv (family = B_secondary_vs_B0 / B_primary_B4_vs_B1)
  - reports/phase5b_1_stability_summary.csv (tau_pearson_mean = cross-seed prediction stability)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"

# Visual identity (kept across Phase 8A and 8A.1)
NAVY_HEX = "#17365D"
BLUE_HEX = "#3976B8"
TEAL_HEX = "#16857A"
ORANGE_HEX = "#D97735"
GRAY_HEX = "#738091"
LIGHT_HEX = "#F3F6FA"
MIDBLUE_HEX = "#8FB3D9"
DARK_HEX = "#1B2733"

COLORS = {
    "NAVY": NAVY_HEX, "BLUE": BLUE_HEX, "TEAL": TEAL_HEX,
    "ORANGE": ORANGE_HEX, "GRAY": GRAY_HEX, "LIGHT": LIGHT_HEX,
    "MIDBLUE": MIDBLUE_HEX, "DARK": DARK_HEX,
}

# Stricter frozen strategy definitions.  key = budget code, q20 = frozen action column.
STRATEGIES: dict[str, dict] = {
    "B0": {
        "code": "B0__q20", "name_cn": "同预算随机触达", "name_en": "Random reach at 20% budget",
        "short_cn": "随机触达", "model": "随机抽取（1/5 客户）", "score_field": "随机序",
        "baseline": "自身（零参考基准）", "color": GRAY_HEX,
        "evidence_type": "保留样本次要比较基准", "family": "B_secondary_vs_B0",
        "dr_vs_b0": 0.0, "ci_low_vs_b0": None, "ci_high_vs_b0": None,
        "holm_p_vs_b0": None,
    },
    "B1": {
        "code": "B1__q20", "name_cn": "历史消费金额排序", "name_en": "Historical spend ranking (Top 20%)",
        "short_cn": "历史消费排序", "model": "业务规则：历史消费金额降序", "score_field": "history",
        "baseline": "B0__q20（同预算随机触达）", "color": NAVY_HEX,
        "evidence_type": "保留样本次要比较", "family": "B_secondary_vs_B0",
        "dr_vs_b0": 0.402541, "ci_low_vs_b0": 0.107733, "ci_high_vs_b0": 0.697350,
        "holm_p_vs_b0": 0.044671,
    },
    "B2": {
        "code": "B2__q20", "name_cn": "自然购买概率排序", "name_en": "Organic purchase probability ranking",
        "short_cn": "自然购买概率", "model": "M3_LogitInteract_A_conversion（不发送臂 p0）",
        "score_field": "conv_p0",
        "baseline": "B0__q20（同预算随机触达）", "color": MIDBLUE_HEX,
        "evidence_type": "保留样本次要比较", "family": "B_secondary_vs_B0",
        "dr_vs_b0": 0.166148, "ci_low_vs_b0": -0.177847, "ci_high_vs_b0": 0.510143,
        "holm_p_vs_b0": 0.804121,
    },
    "B3": {
        "code": "B3__q20", "name_cn": "男士邮件后购买概率排序",
        "name_en": "Post-Mens-Email purchase probability ranking",
        "short_cn": "营销后购买概率", "model": "M3_LogitInteract_A_conversion（男士邮件臂 p1）",
        "score_field": "conv_p1",
        "baseline": "B0__q20（同预算随机触达）", "color": MIDBLUE_HEX,
        "evidence_type": "保留样本次要比较", "family": "B_secondary_vs_B0",
        "dr_vs_b0": 0.216873, "ci_low_vs_b0": -0.166908, "ci_high_vs_b0": 0.600654,
        "holm_p_vs_b0": 0.804121,
    },
    "B4-A": {
        "code": "B4-A__q20", "name_cn": "部分正则化收入增量",
        "name_en": "Partially regularized income uplift model",
        "short_cn": "部分正则化增量", "model": "M4-P_A_spend（同时为主 DR 评价模型）",
        "score_field": "tau_mens_pred",
        "baseline": "B0__q20（同预算随机触达）", "color": BLUE_HEX,
        "evidence_type": "保留样本次要比较 / 主比较", "family": "B_secondary_vs_B0",
        "dr_vs_b0": 0.187170, "ci_low_vs_b0": -0.170829, "ci_high_vs_b0": 0.545170,
        "holm_p_vs_b0": 0.804121,
    },
    "B4-B": {
        "code": "B4-B__q20", "name_cn": "Two-Part 两阶段收入增量",
        "name_en": "Two-Part income uplift model",
        "short_cn": "Two-Part 增量", "model": "M7-A_TwoPart（M3 购买概率 × 开发集正消费均值 $113.8288）",
        "score_field": "tau_mens_pred",
        "baseline": "B0__q20（同预算随机触达）", "color": BLUE_HEX,
        "evidence_type": "保留样本次要比较 / 主比较", "family": "B_secondary_vs_B0",
        "dr_vs_b0": 0.216990, "ci_low_vs_b0": -0.098566, "ci_high_vs_b0": 0.532546,
        "holm_p_vs_b0": 0.710912,
    },
    "B4-C": {
        "code": "B4-C__q20", "name_cn": "分臂线性 T-Learner",
        "name_en": "Arm-specific linear T-Learner",
        "short_cn": "分臂 T-Learner", "model": "M6-L_A_spend（分臂 Ridge，alpha=3000/100000/30000）",
        "score_field": "tau_mens_pred",
        "baseline": "B0__q20（同预算随机触达）", "color": ORANGE_HEX,
        "evidence_type": "保留样本次要比较 / 主比较", "family": "B_secondary_vs_B0",
        "dr_vs_b0": -0.131461, "ci_low_vs_b0": -0.278526, "ci_high_vs_b0": 0.015603,
        "holm_p_vs_b0": 0.398828,
    },
}

# P3 (scenario A) is a different rule and must NEVER be confused with B3.
SCENARIO_A_P3 = {
    "code": "P3", "name_cn": "历史商品偏好规则",
    "name_en": "Historical product-preference rule (scenario A only)",
    "note": "属于场景 A 的全量营销规则；B3 是场景 B 的男士邮件后购买概率排序，两者不可混用。",
}

# Three frozen revenue-uplift candidates shown on PPT slide 6.
# Values are read dynamically from frozen CSVs by model_candidate_rows().
MODEL_CANDIDATE_SPECS = [
    ("M4-P_A_spend", "B4-A", "部分正则化收入增量"),
    ("M7-A_TwoPart", "B4-B", "Two-Part 两阶段收入增量"),
    ("M6-L_A_spend", "B4-C", "分臂线性 T-Learner"),
]

# Phase-level data scope (accurate description; Phase 1–3 do use the full 64,000 rows).
PHASE_DATA_SCOPE = [
    ("Phase 1", "全量 64,000 条", "数据质量审计、SRM 与重复行诊断"),
    ("Phase 2", "全量描述性分析（部分预评估仅开发集）", "EDA"),
    ("Phase 3", "全量 64,000 条", "三组随机实验平均处理效应"),
    ("Phase 4", "开发集 51,200 条", "异质性与内容偏好探索"),
    ("Phase 5", "开发集 51,200 条", "特征、响应与增量模型训练/交叉验证"),
    ("Phase 6", "保留测试集 12,800 条", "冻结策略样本外评价"),
    ("Phase 7", "冻结策略输出", "假设成本与毛利率的经营情景模拟"),
]

FOOT = ("数据范围：Hillstrom 64,000 条记录 | 开发建模 51,200 条 | 保留样本 12,800 条（115 次购买）"
        " | DR 主评价模型 M4-P_A_spend")


def vs_b0_rows() -> pd.DataFrame:
    """Paired DR strategy differences vs B0 at q=20%, sorted by effect.

    Reads the frozen comparison family B_secondary_vs_B0; these are paired
    differences with correct DR covariance, NOT shifted absolute-value CIs.
    """
    comp = pd.read_csv(REP / "phase6_comparisons.csv")
    d = comp[comp.family == "B_secondary_vs_B0"].copy()
    assert set(d.strategy_a) == {STRATEGIES[k]["code"] for k in STRATEGIES if k != "B0"}
    assert (d.strategy_b == "B0__q20").all()
    d["code"] = d.strategy_a.str.replace("__q20", "", regex=False)
    d["name_cn"] = d.code.map(lambda c: STRATEGIES[c]["name_cn"])
    d["color"] = d.code.map(lambda c: STRATEGIES[c]["color"])
    return d[["code", "strategy_a", "diff_dr", "ci_low", "ci_high", "p_raw", "p_holm",
              "name_cn", "color"]].sort_values("diff_dr", ascending=False).reset_index(drop=True)


def model_candidate_rows() -> pd.DataFrame:
    """Cross-seed stability (dev) paired with held-out strategy value vs B1 (test)."""
    st = pd.read_csv(REP / "phase5b_1_stability_summary.csv").set_index("model_name")
    comp = pd.read_csv(REP / "phase6_comparisons.csv")
    prim = comp[comp.family == "B_primary_B4_vs_B1"].set_index("strategy_a")
    rows = []
    for model, code, cn in MODEL_CANDIDATE_SPECS:
        c = prim.loc[f"{code}__q20"]
        rows.append({
            "model": model, "code": code, "name_cn": cn,
            "tau_pearson_mean": float(st.loc[model, "tau_pearson_mean"]),
            "diff_dr_vs_b1": float(c["diff_dr"]),
            "holm_p": float(c["p_holm"]),
        })
    return pd.DataFrame(rows)


def label(code: str, with_code: bool = True) -> str:
    """Canonical display label for a B-strategy code, e.g. 'B1 历史消费金额排序'."""
    s = STRATEGIES[code]
    return f"{code} {s['name_cn']}" if with_code else s["name_cn"]


def validate_against_frozen() -> None:
    """Assert that every configured numeric mapping matches frozen CSV values."""
    d = vs_b0_rows().set_index("code")
    for code, spec in STRATEGIES.items():
        if code == "B0":
            continue
        r = d.loc[code]
        for cfg_key, col in [("dr_vs_b0", "diff_dr"), ("ci_low_vs_b0", "ci_low"),
                             ("ci_high_vs_b0", "ci_high"), ("holm_p_vs_b0", "p_holm")]:
            assert abs(float(spec[cfg_key]) - float(r[col])) < 1e-5, (code, cfg_key)
    mc = model_candidate_rows().set_index("model")
    expected = {"M4-P_A_spend": (0.0047, -0.2154, 0.4610),
                "M7-A_TwoPart": (0.8816, -0.1856, 0.4610),
                "M6-L_A_spend": (0.7053, -0.5340, 0.0080)}
    for model, (tau, dr, p) in expected.items():
        r = mc.loc[model]
        assert abs(r.tau_pearson_mean - tau) < 5e-5, (model, "tau")
        assert abs(r.diff_dr_vs_b1 - dr) < 5e-5, (model, "dr")
        assert abs(r.holm_p - p) < 5e-5, (model, "p")


if __name__ == "__main__":
    validate_against_frozen()
    print("portfolio_definitions OK;", len(STRATEGIES), "strategies")
    print(vs_b0_rows()[["code", "name_cn", "diff_dr", "ci_low", "ci_high", "p_holm"]].to_string(index=False))
    print(model_candidate_rows().to_string(index=False))
