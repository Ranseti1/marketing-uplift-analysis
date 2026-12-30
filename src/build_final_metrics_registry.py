"""Phase 8A Task 1: build the single source of truth for all portfolio numbers.

Every value is read from frozen Phase 1–7.1 result files; no new analysis is done.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"

FIELDS = [
    "metric_id", "metric_name_cn", "metric_name_en", "value", "unit",
    "population", "sample_size", "treatment", "baseline", "estimation_method",
    "ci_low", "ci_high", "p_raw", "p_adjusted", "evidence_level",
    "source_file", "source_field", "business_interpretation", "limitations",
]

# Evidence levels (strictly separated, never mixed in a single claim)
EV_EXP = "全量随机实验结果"
EV_DEV = "开发集探索结果"
EV_MAIN = "保留样本主要比较"
EV_SEC = "保留样本次要比较"
EV_POST = "事后探索"
EV_SCEN = "假设成本情景"
EV_ARITH = "确定性算术结果"

rows: list[dict] = []


def _num(v, field: str, mid: str, allow_blank: bool = True):
    """Strict numeric parser: rejects DataFrame text, expressions and NaN."""
    if v is None or v == "":
        if allow_blank:
            return None
        raise ValueError(f"{mid}.{field} is required")
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise TypeError(f"{mid}.{field} must be numeric, got {type(v).__name__}: {str(v)[:60]}")
    f = float(v)
    if not np.isfinite(f):
        raise ValueError(f"{mid}.{field} is not finite: {f}")
    return f


def add(*, metric_id, cn, en, value, unit, population, sample_size, treatment,
        baseline, method, evidence, source_file, source_field, interpretation,
        limitations, ci_low="", ci_high="", p_raw="", p_adjusted=""):
    """Keyword-only registration with strict type/range checks (Phase 8A.1)."""
    texts = dict(metric_id=metric_id, cn=cn, en=en, unit=unit, population=population,
                 treatment=treatment, baseline=baseline, method=method, evidence=evidence,
                 source_file=source_file, source_field=source_field,
                 interpretation=interpretation, limitations=limitations)
    for k, v in texts.items():
        if not isinstance(v, str):
            raise TypeError(f"{metric_id}.{k} must be str, got {type(v).__name__}")
    if len(source_field) > 180 or "DataFrame" in source_field or "\n" in source_field:
        raise ValueError(f"{metric_id}.source_field looks like a dumped object: {source_field[:80]}")
    if re.search(r"\[[a-zA-Z_]+\s*=", interpretation + " " + limitations):
        raise ValueError(f"{metric_id}: interpretation/limitations contains a field expression")
    if not (ROOT / "reports" / source_file).exists():
        raise FileNotFoundError(f"{metric_id}: missing source file {source_file}")

    num_fields = {k: _num(v, k, metric_id) for k, v in
                  dict(value=value, sample_size=sample_size, ci_low=ci_low,
                       ci_high=ci_high, p_raw=p_raw, p_adjusted=p_adjusted).items()}
    for k in ("p_raw", "p_adjusted"):
        p = num_fields[k]
        if p is not None and not (0.0 <= p <= 1.0):
            raise ValueError(f"{metric_id}.{k} out of [0,1]: {p}")
    lo, hi, val = num_fields["ci_low"], num_fields["ci_high"], num_fields["value"]
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"{metric_id}: ci_low > ci_high")
    if lo is not None and hi is not None and not (lo - 1e-6 <= val <= hi + 1e-6):
        raise ValueError(f"{metric_id}: value {val} outside CI [{lo}, {hi}] (unit/base mismatch?)")

    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            return f"{float(v):.10g}"
        return str(v)

    rows.append({
        "metric_id": metric_id, "metric_name_cn": cn, "metric_name_en": en,
        "value": fmt(value), "unit": unit, "population": population,
        "sample_size": fmt(sample_size), "treatment": treatment, "baseline": baseline,
        "estimation_method": method, "ci_low": fmt(ci_low), "ci_high": fmt(ci_high),
        "p_raw": fmt(p_raw), "p_adjusted": fmt(p_adjusted),
        "evidence_level": evidence, "source_file": source_file,
        "source_field": source_field, "business_interpretation": interpretation,
        "limitations": limitations,
    })


def jload(name):
    return json.loads((REP / name).read_text(encoding="utf-8"))


def cload(name):
    return pd.read_csv(REP / name)


p1 = jload("phase1_audit_results.json")
dedup = jload("phase1_1_dedup_sensitivity.json")
ate = cload("phase3_ate_results.csv")
gm = cload("phase3_group_metrics.csv")
pm = cload("phase4_preference_matching.csv")
it = cload("phase4_interaction_tests.csv")
st8 = cload("phase5b_1_stability_summary.csv")
m5a = cload("phase5a_model_metrics.csv")
p6 = jload("phase6_results.json")
full = cload("phase6_full_marketing.csv")
bud = cload("phase6_1_budget_baselines.csv")
comp = cload("phase6_comparisons.csv")
boot = cload("phase6_1_exploratory_bootstrap.csv")
ov = cload("phase6_policy_overlap.csv")
b4c = cload("phase6_1_b4c_diagnostics.csv")
scen = cload("phase7_profit_scenarios.csv")
be = cload("phase7_break_even.csv")
t20 = cload("phase7_top20_vs_full.csv")
inv = cload("phase7_model_investment_value.csv")
marg = cload("phase7_marginal_returns.csv")


def ate_row(comparison, metric):
    r = ate[(ate.comparison == comparison) & (ate.metric == metric)].iloc[0]
    return r


def pm_row(metric, quantity):
    return pm[(pm.metric == metric) & (pm.quantity == quantity)].iloc[0]


def bud_row(strategy):
    return bud[bud.strategy == strategy].iloc[0]


def comp_row(a, b, family=None):
    q = comp[(comp.strategy_a == a) & (comp.strategy_b == b)]
    if family:
        q = q[q.family == family]
    return q.iloc[0]


# ---------- 数据质量 ----------
add(metric_id="DQ001", cn="实验记录总数", en="Total experimental records", value=p1["n_rows"], unit="条", population="全量 Hillstrom 数据", sample_size="", treatment="不适用", baseline="不适用", method="SQLite COUNT(*)", evidence=EV_ARITH, source_file="phase1_audit_results.json", source_field="n_rows", interpretation="三组随机营销实验覆盖的客户记录总数，是全部分析的分母", limitations="含重复客户行；机械去重会改变口径，故保留全量并做敏感性分析")
add(metric_id="DQ002", cn="完全重复额外行", en="Extra exact duplicate rows", value=p1["duplicate_full_rows"], unit="条", population="全量 Hillstrom 数据", sample_size="", treatment="不适用", baseline="不适用", method="全字段 GROUP BY 计数", evidence=EV_ARITH, source_file="phase1_audit_results.json", source_field="duplicate_full_rows", interpretation="全量 64,000 行中有 6,562 行与先前记录完全相同", limitations="重复行在各实验臂近似均衡；不能未经验证直接删除")
add(metric_id="DQ003", cn="机械去重导致转化率虚增", en="Conversion rate inflation if deduplicated", value=dedup["cvr_rel_change_pct"], unit="%", population="全量 Hillstrom 数据", sample_size="", treatment="不适用", baseline="不适用", method="(去重转化率−全量转化率)/全量转化率", evidence=EV_ARITH, source_file="phase1_1_dedup_sensitivity.json", source_field="cvr_rel_change_pct", interpretation="若机械去重，整体购买转化率相对上升 11.42%，说明行级去重会改变实验估计", limitations="0.9031%→1.0063%；此为敏感性诊断，不是主口径")
add(metric_id="DQ004", cn="样本比例失衡检验卡方值", en="SRM chi-square statistic", value=p1["srm"]["chi2"], unit="χ²", population="随机分配检验", sample_size=p1["n_rows"], treatment="三组分配", baseline="均匀 1/3", method="卡方拟合优度检验", evidence=EV_ARITH, source_file="phase1_audit_results.json", source_field="srm.chi2", interpretation="三组分配比例与 1:1:1 无显著偏离，随机化正常", limitations="检验 p=0.903693；只检验分配，不检验后续指标", p_raw=p1["srm"]["p"])

# ---------- 实验平均效果 ----------
for mid, compname, label_cn in [
    ("EX001", "Mens-Control", "男士邮件相对不发送的人均收入增量"),
    ("EX002", "Womens-Control", "女士邮件相对不发送的人均收入增量"),
    ("EX003", "Mens-Womens", "男士邮件相对女士邮件的人均收入增量"),
]:
    r = ate_row(compname, "RPU")
    add(metric_id=mid, cn=label_cn, en=f"RPU ATE: {compname}", value=r["ate"], unit="美元/人", population="全量随机实验", sample_size=p1["n_rows"], treatment=r["treatment"], baseline=r["control"], method="Welch t 检验（RPU=人均消费）", evidence=EV_EXP, source_file="phase3_ate_results.csv", source_field=f"ate [comparison={compname}, metric=RPU]", interpretation=r["business_interpretation"], limitations="消费分布长尾且购买稀疏，依赖随机化与大样本；9 项 Holm 校正", ci_low=r["ci_low"], ci_high=r["ci_high"], p_raw=r["p_raw"], p_adjusted=r["p_holm"])

for mid, compname, metric, cn in [
    ("EX004", "Mens-Control", "Visit", "男士邮件相对不发送的访问率增量"),
    ("EX005", "Mens-Control", "Conversion", "男士邮件相对不发送的购买转化率增量"),
    ("EX006", "Womens-Control", "Visit", "女士邮件相对不发送的访问率增量"),
    ("EX007", "Womens-Control", "Conversion", "女士邮件相对不发送的购买转化率增量"),
    ("EX008", "Mens-Womens", "Visit", "男士邮件相对女士邮件的访问率增量"),
    ("EX009", "Mens-Womens", "Conversion", "男士邮件相对女士邮件的购买转化率增量"),
]:
    r = ate_row(compname, metric)
    add(metric_id=mid, cn=cn, en=f"{metric} ATE: {compname}", value=r["ate_display"], unit="百分点", population="全量随机实验", sample_size=p1["n_rows"], treatment=r["treatment"], baseline=r["control"], method="两比例 Wald Z + Newcombe CI", evidence=EV_EXP, source_file="phase3_ate_results.csv", source_field=f"ate_display [comparison={compname}, metric={metric}]", interpretation=r["business_interpretation"], limitations="9 项 Holm 校正；CI 由比例乘 100 转为百分点", ci_low=r["ci_low"] * 100, ci_high=r["ci_high"] * 100, p_raw=r["p_raw"], p_adjusted=r["p_holm"])

# ---------- 开发集异质性 ----------
r = pm_row("Visit", "DID (D_M - D_W)")
add(metric_id="HT001", cn="历史商品偏好匹配访问 DID", en="Preference-matching DID on Visit", value=r["estimate"] * 100, unit="百分点", population="开发集探索", sample_size=51200, treatment="男士邮件 vs 女士邮件（仅男士偏好−仅女士偏好）", baseline="交叉组基准", method="LPM + HC3 交互线性对比（比例×100 转为百分点）", evidence=EV_DEV, source_file="phase4_preference_matching.csv", source_field="estimate×100 [metric=Visit, quantity=DID (D_M - D_W)]", interpretation="历史仅买男士商品者对男士邮件访问响应更高，访问端存在显著内容匹配效应", limitations="开发集探索性发现；非时间序列双重差分；收入端未证显著", ci_low=r["ci_low"] * 100, ci_high=r["ci_high"] * 100, p_raw=r["p_raw"], p_adjusted=r["p_adj_holm"])

r = pm_row("RPU", "DID (D_M - D_W)")
add(metric_id="HT002", cn="历史商品偏好匹配收入 DID", en="Preference-matching DID on RPU", value=r["estimate"], unit="美元/人", population="开发集探索", sample_size=51200, treatment="男士邮件 vs 女士邮件（仅男士偏好−仅女士偏好）", baseline="交叉组基准", method="OLS + HC3 交互线性对比", evidence=EV_DEV, source_file="phase4_preference_matching.csv", source_field="estimate [metric=RPU, quantity=DID (D_M - D_W)]", interpretation="收入端匹配效应点估计为正但置信区间跨零，不能据此宣称内容偏好带来收入优势", limitations="p=0.07675，Holm 校正后 0.130338（不显著）", ci_low=r["ci_low"], ci_high=r["ci_high"], p_raw=r["p_raw"], p_adjusted=r["p_adj_holm"])

r = it[(it.dimension == "history_quintile") & (it.metric == "RPU")].iloc[0]
add(metric_id="HT003", cn="历史消费五分位 RPU 交互检验", en="History quintile × treatment RPU F-test", value=r["F_stat"], unit="F 值", population="开发集探索", sample_size=51200, treatment="三组实验 × 历史消费五分位", baseline="基准分位", method="OLS + HC3 联合交互检验", evidence=EV_DEV, source_file="phase4_interaction_tests.csv", source_field="F_stat [dimension=history_quintile, metric=RPU]", interpretation="历史消费分层在收入端存在统计可检出的异质性（Holm p=0.0475）", limitations="探索性联合检验，不直接等价于可用的增量排序能力", p_raw=r["p_raw"], p_adjusted=r["p_adj"])

# ---------- 开发集模型评价 ----------
r = m5a[m5a.model_name == "M3_LogitInteract_C_visit"].iloc[0]
add(metric_id="MD001", cn="M3 访问响应模型 OOF AUC", en="M3 visit OOF ROC-AUC", value=r["roc_auc"], unit="AUC", population="开发集五折 OOF", sample_size=51200, treatment="M3_LogitInteract_C（Feature C）", baseline="M1 分臂基准", method="分层五折 OOF", evidence=EV_DEV, source_file="phase5a_model_metrics.csv", source_field="roc_auc [model_name=M3_LogitInteract_C_visit]", interpretation="响应模型能较好区分访问倾向，但访问倾向不等于营销增量", limitations="仅预测绝对响应，非因果增量；AUC 无法直接转为预算决策价值")
r = m5a[m5a.model_name == "M3_LogitInteract_C_conversion"].iloc[0]
add(metric_id="MD002", cn="M3 购买响应模型 OOF AUC", en="M3 conversion OOF ROC-AUC", value=r["roc_auc"], unit="AUC", population="开发集五折 OOF", sample_size=51200, treatment="M3_LogitInteract_C（Feature C）", baseline="M1 分臂基准", method="分层五折 OOF", evidence=EV_DEV, source_file="phase5a_model_metrics.csv", source_field="roc_auc [model_name=M3_LogitInteract_C_conversion]", interpretation="购买响应排序能力中等", limitations="463 次开发集购买事件，类别高度稀疏")

r = st8[st8.model_name == "M7-A_TwoPart"].iloc[0]
add(metric_id="MD003", cn="8 个收入模型中最高跨种子预测稳定性（M7-A Two-Part）", en="Highest cross-seed prediction stability among 8 spend models", value=r["tau_pearson_mean"], unit="相关系数", population="开发集稳定性 3 种子", sample_size=51200, treatment="M7-A_TwoPart（Two-Part 两阶段模型）", baseline="另一随机种子下的同模型预测", method="跨随机种子预测增量 τ 的 Pearson 相关", evidence=EV_DEV, source_file="phase5b_1_stability_summary.csv", source_field="tau_pearson_mean [model_name=M7-A_TwoPart]", interpretation="跨种子预测相关系数衡量固定超参数下不同训练划分的预测一致性，不是预测增量与真实个体处理效应的相关性", limitations="真实个体处理效应不可直接观测；高稳定性不等于保留样本策略有效（M7-A 对应的 B4-B 相对 B1 收入差 −$0.1856，Holm p=0.4610）")
add(metric_id="MD004", cn="M4-P_A 跨种子预测稳定性", en="M4-P_A cross-seed prediction stability", value=st8[st8.model_name == "M4-P_A_spend"].iloc[0]["tau_pearson_mean"], unit="相关系数", population="开发集稳定性 3 种子", sample_size=51200, treatment="M4-P_A_spend（部分正则化收入增量）", baseline="另一随机种子下的同模型预测", method="跨随机种子预测增量 τ 的 Pearson 相关", evidence=EV_DEV, source_file="phase5b_1_stability_summary.csv", source_field="tau_pearson_mean [model_name=M4-P_A_spend]", interpretation="跨种子预测一致性接近零，说明该模型在不同划分下给出的增量预测高度不稳定", limitations="衡量稳定性而非真实个体增量准确率；AUUC 与 DR 策略价值需分别评价")

# ---------- 保留样本独立验证 ----------
add(metric_id="HV001", cn="封存测试集规模", en="Held-out test set size", value=p6["n_test"], unit="人", population="Phase 6 封存测试集", sample_size=p6["n_test"], treatment="不适用", baseline="不适用", method="开发/测试固定切分（80/20）", evidence=EV_ARITH, source_file="phase6_results.json", source_field="n_test", interpretation="Phase 4–5 建模与策略筛选未触碰的独立验证人群；Phase 1–3 全量实验效应估计包含该人群", limitations="测试集购买事件仅 115 次，统计功效有限")
add(metric_id="HV002", cn="封存测试集购买次数", en="Held-out test conversions", value=p6["test_conversions"], unit="次", population="Phase 6 封存测试集", sample_size=p6["n_test"], treatment="不适用", baseline="不适用", method="事件计数", evidence=EV_ARITH, source_file="phase6_results.json", source_field="test_conversions", interpretation="保留样本购买稀疏，是所有策略差异区间较宽的根本原因", limitations="不能支持等效性或非劣性结论")

r = full[full.strategy == "P1"].iloc[0]
add(metric_id="HV003", cn="全量营销 P1 vs 不发送 P0 收入增量", en="P1 vs P0 DR incremental revenue", value=r["uplift_vs_p0_dr"], unit="美元/人", population="封存测试集", sample_size=p6["n_test"], treatment="P1（全量统一男士邮件）", baseline="P0（不发送）", method="DR 策略价值估计（M4-P_A 评价模型）", evidence=EV_MAIN, source_file="phase6_full_marketing.csv", source_field="uplift_vs_p0_dr [strategy=P1]", interpretation="保留样本中全量统一男士邮件相对不发送的人均收入增量为 +$0.4712", limitations="95% CI [−$0.1973, +$1.1397] 跨零；该结果与 Phase 3 全量 ATE 不同且人群更小", ci_low=r["ci_low_vs_p0"], ci_high=r["ci_high_vs_p0"], p_raw=r["p_vs_p0"])

b1, b0 = bud_row("B1__q20"), bud_row("B0__q20")
for mid, row, cn, treatment in [
    ("HV010", b1, "历史消费金额排序 B1 预计人均收入（点估计）", "B1__q20（历史消费金额排序）"),
    ("HV011", b0, "同预算随机触达 B0 预计人均收入（点估计）", "B0__q20（同预算随机触达）"),
    ("HV012", full[full.strategy == "P1"].iloc[0], "全量营销 P1 预计人均收入（点估计）", "P1（全量统一男士商品邮件）"),
]:
    add(metric_id=mid, cn=cn, en=f"DR value: {row['strategy']}", value=row["v_dr"], unit="美元/人", population="封存测试集", sample_size=p6["n_test"], treatment=treatment, baseline="P0（不发送）", method="DR 策略价值估计（M4-P_A 评价模型）", evidence=EV_MAIN, source_file="phase6_1_budget_baselines.csv" if mid != "HV012" else "phase6_full_marketing.csv", source_field=f"v_dr [strategy={row['strategy']}]", interpretation="DR 策略价值的点估计；相对 P0 的收入差区间见对应 u_vs_p0 字段", limitations="不登记绝对策略收入的 95% CI：将相对 P0 的收入差区间平移到 P0 点估计会忽略 P0 自身不确定性与协方差；相对 B0 的配对 DR 区间单独登记于 HV013–HV018", p_raw=row["p_vs_p0"])

# 七策略相对 B0 的配对 DR 收入差（核心图 Fig03 的唯一区间口径）
from portfolio_definitions import vs_b0_rows
for i, r in vs_b0_rows().iterrows():
    code = r.code
    mid = f"HV{13 + i:03d}"
    add(metric_id=mid, cn=f"{code} 相对 B0 预计人均收入差",
        en=f"{code} vs B0 paired DR incremental revenue (q=20%)",
        value=r.diff_dr, unit="美元/人", population="封存测试集", sample_size=p6["n_test"],
        treatment=f"{code}__q20", baseline="B0__q20（同预算随机触达）",
        method="配对 DR 策略差异 + Holm 校正（六项次要比较）",
        evidence=EV_SEC, source_file="phase6_comparisons.csv",
        source_field=f"diff_dr [strategy_a={code}__q20, strategy_b=B0__q20, family=B_secondary_vs_B0]",
        interpretation=f"{code} 相对同预算随机触达的预计人均收入差为 {r.diff_dr:+.4f} 美元/人",
        limitations="逐项 95% 配对区间；Holm 校正针对六项次要比较；保留样本仅 115 次购买，区间较宽",
        ci_low=r.ci_low, ci_high=r.ci_high, p_raw=r.p_raw, p_adjusted=r.p_holm)
bc = comp_row("B1__q20", "B0__q20", "B_secondary_vs_B0")
bb = boot[(boot.strategy_a == "B1__q20") & (boot.strategy_b == "B0__q20")].iloc[0]
add(metric_id="HV004", cn="历史消费排序相对同预算随机触达收入差", en="B1 vs B0 incremental revenue (q=20%)", value=b1["uplift_vs_b0_dr"], unit="美元/人", population="封存测试集", sample_size=p6["n_test"], treatment="B1__q20（历史消费金额排序）", baseline="B0__q20（同预算随机触达）", method="配对 DR 策略差异 + 5,000 次分层 Bootstrap", evidence=EV_SEC, source_file="phase6_1_budget_baselines.csv", source_field="uplift_vs_b0_dr [budget_share=0.2, strategy=B1__q20]", interpretation="同为发送 2,560 封时，历史消费金额排序预计人均收入高于随机触达 $0.4025（约 $5,153/样本）", limitations="保留样本次要比较；Holm p=0.0447；Bootstrap CI [+$0.1314, +$0.7001]", ci_low=bc["ci_low"], ci_high=bc["ci_high"], p_raw=bc["p_raw"], p_adjusted=bc["p_holm"])
add(metric_id="HV005", cn="B1 vs B0 Bootstrap 均值", en="B1 vs B0 bootstrap mean difference", value=bb["boot_mean"], unit="美元/人", population="封存测试集", sample_size=p6["n_test"], treatment="B1__q20", baseline="B0__q20", method="5,000 次分层 Bootstrap（seed=42）", evidence=EV_POST, source_file="phase6_1_exploratory_bootstrap.csv", source_field="boot_mean [strategy_a=B1__q20, strategy_b=B0__q20]", interpretation="Bootstrap 分布支持 B1 点估计方向（正值占比 99.88%）", limitations="探索性稳健性检验，不替代主比较结论", ci_low=bb["boot_ci_low"], ci_high=bb["boot_ci_high"])

b1p1 = boot[(boot.strategy_a == "B1__q20") & (boot.strategy_b == "P1")].iloc[0]
bbp1 = b1p1
add(metric_id="HV006", cn="历史消费金额排序 B1 相对全量营销收入差（渐近 CI）", en="B1 vs P1 incremental revenue, asymptotic CI", value=b1p1["diff_dr"], unit="美元/人", population="封存测试集", sample_size=p6["n_test"], treatment="B1__q20", baseline="P1（全量发送）", method="DR 策略差异（渐近方差）", evidence=EV_POST, source_file="phase6_1_exploratory_bootstrap.csv", source_field="diff_dr / ci_low / ci_high [strategy_a=B1__q20, strategy_b=P1]", interpretation="发送量减少 80% 时收入点估计仅相差 +$0.0256，但远不足以证明收入非劣或等效", limitations="渐近 95% CI 跨零；Bootstrap 区间单独登记于 HV006B", ci_low=b1p1["ci_low"], ci_high=b1p1["ci_high"], p_raw=b1p1["p_raw"])
add(metric_id="HV006B", cn="历史消费金额排序 B1 相对全量营销收入差（Bootstrap CI）", en="B1 vs P1 incremental revenue, bootstrap CI", value=b1p1["diff_dr"], unit="美元/人", population="封存测试集", sample_size=p6["n_test"], treatment="B1__q20", baseline="P1（全量发送）", method="5,000 次分层 Bootstrap", evidence=EV_POST, source_file="phase6_1_exploratory_bootstrap.csv", source_field="boot_ci_low / boot_ci_high [strategy_a=B1__q20, strategy_b=P1]", interpretation="Bootstrap 95% CI [−$0.4253, +$0.4902]/人，与渐近区间一致跨零", limitations="渐近区间单独登记于 HV006；未证收入等效或非劣", ci_low=b1p1["boot_ci_low"], ci_high=b1p1["boot_ci_high"])

b4c_cmp = comp_row("B4-C__q20", "B1__q20", "B_primary_B4_vs_B1")
add(metric_id="HV007", cn="分臂线性 T-Learner B4-C vs B1 收入差", en="B4-C vs B1 incremental revenue", value=b4c_cmp["diff_dr"], unit="美元/人", population="封存测试集", sample_size=p6["n_test"], treatment="B4-C__q20（M6-L_A 分臂线性 T-Learner）", baseline="B1__q20（历史消费金额排序）", method="DR 策略差异", evidence=EV_MAIN, source_file="phase6_comparisons.csv", source_field="diff_dr [strategy_a=B4-C__q20, strategy_b=B1__q20, family=B_primary_B4_vs_B1]", interpretation="B4-C 相对历史消费金额排序出现显著负向收入差（−$0.5340/人）", limitations="保留样本主比较族之一；Holm p=0.007963；但不能仅凭此断言正则化或模型收缩是唯一原因", ci_low=b4c_cmp["ci_low"], ci_high=b4c_cmp["ci_high"], p_raw=b4c_cmp["p_raw"], p_adjusted=b4c_cmp["p_holm"])
for mid, s, cn in [
    ("HV008", "B4-A__q20", "B4-A vs B1 收入差"),
    ("HV009", "B4-B__q20", "B4-B vs B1 收入差"),
]:
    r = comp_row(s, "B1__q20", "B_primary_B4_vs_B1")
    add(metric_id=mid, cn=cn, en=f"{s} vs B1 incremental revenue", value=r["diff_dr"], unit="美元/人", population="封存测试集", sample_size=p6["n_test"], treatment=s, baseline="B1__q20", method="DR 策略差异", evidence=EV_MAIN, source_file="phase6_comparisons.csv", source_field=f"diff_dr [strategy_a={s}, strategy_b=B1__q20, family=B_primary_B4_vs_B1]", interpretation="相对 B1 点估计为负但置信区间跨零，未显示增量模型优于历史消费排序", limitations="Holm p=0.461015；不显著", ci_low=r["ci_low"], ci_high=r["ci_high"], p_raw=r["p_raw"], p_adjusted=r["p_holm"])

# ---------- 客户名单重叠与画像 ----------
ovr = ov[(ov.strategy_a == "B1__q20") & (ov.strategy_b == "B4-C__q20")].iloc[0]
add(metric_id="SE001", cn="B1 与 B4-C 共同选中人数", en="B1 & B4-C selected customer overlap", value=ovr["intersection"], unit="人", population="封存测试集 20% 预算", sample_size=p6["n_test"], treatment="B1__q20 / B4-C__q20", baseline="不适用", method="行动向量交集计数", evidence=EV_ARITH, source_file="phase6_policy_overlap.csv", source_field="intersection [strategy_a=B1__q20, strategy_b=B4-C__q20]", interpretation="两套各选出 2,560 人的策略仅 62 人重合（重叠率 2.42%）", limitations="确定性算术结果；画像差异诊断无法单独识别模型失效的唯一原因")

g_b1 = b4c[b4c.customer_group == "only_b1"].iloc[0]
g_b4c = b4c[b4c.customer_group == "only_b4c"].iloc[0]
add(metric_id="SE002", cn="仅 B1 选中客户的历史消费均值", en="Mean historical spend of B1-only customers", value=g_b1["history_mean"], unit="美元", population="封存测试集 20% 预算", sample_size=int(g_b1["n"]), treatment="B1__q20 独占", baseline="B4-C__q20 独占", method="分组描述统计", evidence=EV_POST, source_file="phase6_1_b4c_diagnostics.csv", source_field="history_mean [customer_group=only_b1]", interpretation="B1 独占人群历史消费均值 $647.05，显著高于 B4-C 独占人群", limitations="事后画像诊断，非因果机制识别")
add(metric_id="SE003", cn="仅 B4-C 选中客户的历史消费均值", en="Mean historical spend of B4-C-only customers", value=g_b4c["history_mean"], unit="美元", population="封存测试集 20% 预算", sample_size=int(g_b4c["n"]), treatment="B4-C__q20 独占", baseline="B1__q20 独占", method="分组描述统计", evidence=EV_POST, source_file="phase6_1_b4c_diagnostics.csv", source_field="history_mean [customer_group=only_b4c]", interpretation="B4-C 独占人群历史消费均值 $86.21，与 B1 独占人群 $647.05 形成鲜明对照", limitations="事后画像诊断；重合 62 人无购买事件，无法单独解释失效原因")

add(metric_id="SE004", cn="仅 B1 选中客户的购买间隔均值", en="Mean recency of B1-only customers", value=g_b1["recency_mean"], unit="月", population="封存测试集 20% 预算", sample_size=int(g_b1["n"]), treatment="B1__q20 独占", baseline="B4-C__q20 独占", method="分组描述统计", evidence=EV_POST, source_file="phase6_1_b4c_diagnostics.csv", source_field="recency_mean [customer_group=only_b1]", interpretation="B1 独占客户距最近购买 4.33 个月，比 B4-C 独占客户更近期", limitations="事后画像诊断，非因果机制识别")
add(metric_id="SE005", cn="仅 B4-C 选中客户的购买间隔均值", en="Mean recency of B4-C-only customers", value=g_b4c["recency_mean"], unit="月", population="封存测试集 20% 预算", sample_size=int(g_b4c["n"]), treatment="B4-C__q20 独占", baseline="B1__q20 独占", method="分组描述统计", evidence=EV_POST, source_file="phase6_1_b4c_diagnostics.csv", source_field="recency_mean [customer_group=only_b4c]", interpretation="B4-C 独占客户距最近购买 7.89 个月", limitations="事后画像诊断，非因果机制识别")
g_both = b4c[b4c.customer_group == "both_selected"].iloc[0]
add(metric_id="SE006", cn="共同选中 62 人的购买事件数", en="Purchase events among the 62 overlapping customers", value=int(g_both["purchases_t0"] + g_both["purchases_t1"] + g_both["purchases_t2"]), unit="次", population="封存测试集共同选中人群", sample_size=int(g_both["n"]), treatment="B1__q20 ∩ B4-C__q20", baseline="不适用", method="实验臂事件计数", evidence=EV_POST, source_file="phase6_1_b4c_diagnostics.csv", source_field="purchases_t0 + purchases_t1 + purchases_t2 [customer_group=both_selected]", interpretation="共同选中的 62 人在三个实验臂中均无购买事件", limitations="因此无法从重叠样本中单独识别两套名单分歧的机制")

# ---------- 触达节约与假设成本情景 ----------
bb1 = b1p1
add(metric_id="EC001", cn="Top20% 相对全量发送减少邮件数", en="Emails avoided by B1 vs P1", value=abs(bb1["send_reduction"]), unit="封", population="封存测试集", sample_size=p6["n_test"], treatment="B1__q20（2,560 封）", baseline="P1（12,800 封）", method="行动向量发送量差", evidence=EV_ARITH, source_file="phase6_1_exploratory_bootstrap.csv", source_field="send_reduction [strategy_a=B1__q20, strategy_b=P1]", interpretation="发送量由 12,800 降至 2,560 封，确定性减少 10,240 封（80%）", limitations="这是不同策略之间的确定性发送量差异，不是企业实际成本节约")
add(metric_id="EC002", cn="假设单封成本 $0.05 下的发送成本节约", en="Assumed send cost saving at c=$0.05", value=float(t20[(t20.g == 0.4) & (t20.c == 0.05)].iloc[0]["send_cost_saving"]), unit="美元（样本）", population="封存测试集 12,800 人", sample_size=p6["n_test"], treatment="B1__q20", baseline="P1", method="10,240 × $0.05（假设统一边际成本）", evidence=EV_SCEN, source_file="phase7_top20_vs_full.csv", source_field="send_cost_saving [g=0.4, c=0.05]", interpretation="在假设统一单封成本 $0.05 时，样本发送成本可减少 $512（$640→$128）", limitations="c=$0.05 为情景假设，不是 Hillstrom 实际成本")

s_a = scen[(scen.scenario == "A_full_marketing") & (scen.strategy == "P1") &
           np.isclose(scen.g, 0.4) & np.isclose(scen.c, 0.05)].iloc[0]
s_b = scen[(scen.scenario == "B_budget") & (scen.strategy == "B1__q20") &
           (scen.baseline == "P0") & np.isclose(scen.g, 0.4) &
           np.isclose(scen.c, 0.05)].iloc[0]
t = t20[(t20.g == 0.4) & (t20.c == 0.05)].iloc[0]
add(metric_id="EC003", cn="全量营销 P1 人均增量贡献利润（渐近 CI）", en="P1 incremental contribution profit per customer (assumed)", value=s_a["delta_profit"], unit="美元/人", population="封存测试集 12,800 人", sample_size=p6["n_test"], treatment="P1", baseline="P0", method="g·ΔR/q − c，g=40%，c=$0.05", evidence=EV_SCEN, source_file="phase7_profit_scenarios.csv", source_field="delta_profit [scenario=A_full_marketing, strategy=P1, baseline=P0, g=0.4, c=0.05]", interpretation="假设 g=40%、c=$0.05 时，P1 人均增量贡献利润 $0.1385", limitations="利润 95% CI 跨零；参数均为假设，非企业真实利润", ci_low=s_a["ci_low_profit"], ci_high=s_a["ci_high_profit"])
add(metric_id="EC003B", cn="全量营销 P1 样本总增量贡献利润", en="P1 total incremental contribution profit (assumed)", value=s_a["total_profit"], unit="美元（样本）", population="封存测试集 12,800 人", sample_size=p6["n_test"], treatment="P1", baseline="P0", method="12,800 × delta_profit，g=40%，c=$0.05", evidence=EV_SCEN, source_file="phase7_profit_scenarios.csv", source_field="total_profit [scenario=A_full_marketing, strategy=P1, baseline=P0, g=0.4, c=0.05]", interpretation="假设情景下 12,800 人样本预计总增量贡献利润 $1,772.66", limitations="总额等于 EC003 人均值 × 12,800；假设成本与毛利率，非企业实际利润")
add(metric_id="EC004", cn="历史消费金额排序 B1 人均增量贡献利润（渐近 CI）", en="B1 incremental contribution profit per customer (assumed)", value=s_b["delta_profit"], unit="美元/人", population="封存测试集 12,800 人", sample_size=p6["n_test"], treatment="B1__q20", baseline="P0", method="g·ΔR/q − c，g=40%，c=$0.05", evidence=EV_SCEN, source_file="phase7_profit_scenarios.csv", source_field="delta_profit [scenario=B_budget, strategy=B1__q20, baseline=P0, g=0.4, c=0.05]", interpretation="假设情景下 B1 人均增量贡献利润 $0.1887", limitations="假设成本与毛利率情景，非企业实际利润；区间跨零", ci_low=s_b["ci_low_profit"], ci_high=s_b["ci_high_profit"])
add(metric_id="EC004B", cn="历史消费金额排序 B1 样本总增量贡献利润", en="B1 total incremental contribution profit (assumed)", value=s_b["total_profit"], unit="美元（样本）", population="封存测试集 12,800 人", sample_size=p6["n_test"], treatment="B1__q20", baseline="P0", method="12,800 × delta_profit，g=40%，c=$0.05", evidence=EV_SCEN, source_file="phase7_profit_scenarios.csv", source_field="total_profit [scenario=B_budget, strategy=B1__q20, baseline=P0, g=0.4, c=0.05]", interpretation="假设情景下 B1 样本预计总增量贡献利润 $2,415.54", limitations="总额等于 EC004 人均值 × 12,800；非企业实际利润")
add(metric_id="EC005", cn="B1 vs P1 人均增量贡献利润差（渐近 CI）", en="B1 vs P1 contribution profit difference per customer, asymptotic CI", value=t["delta_profit"], unit="美元/人", population="封存测试集 12,800 人", sample_size=p6["n_test"], treatment="B1__q20", baseline="P1", method="g·ΔR + c·(10,240/12,800)，g=40%，c=$0.05", evidence=EV_SCEN, source_file="phase7_top20_vs_full.csv", source_field="delta_profit [g=0.4, c=0.05]", interpretation="假设情景下人均贡献利润差点估计 +$0.0502，主要来自假设成本节约而非已证收入增益", limitations="渐近 95% CI 跨零；Bootstrap 区间单独登记于 EC005B", ci_low=t["ci_low_profit_asymptotic"], ci_high=t["ci_high_profit_asymptotic"])
add(metric_id="EC005B", cn="B1 vs P1 人均增量贡献利润差（Bootstrap CI）", en="B1 vs P1 contribution profit difference per customer, bootstrap CI", value=t["delta_profit"], unit="美元/人", population="封存测试集 12,800 人", sample_size=p6["n_test"], treatment="B1__q20", baseline="P1", method="5,000 次分层 Bootstrap，g=40%，c=$0.05", evidence=EV_SCEN, source_file="phase7_top20_vs_full.csv", source_field="ci_low_profit_bootstrap / ci_high_profit_bootstrap [g=0.4, c=0.05]", interpretation="Bootstrap 95% CI [−$0.1301, +$0.2361]/人，与渐近区间一致跨零", limitations="渐近区间单独登记于 EC005；尚未证明利润显著提升", ci_low=t["ci_low_profit_bootstrap"], ci_high=t["ci_high_profit_bootstrap"])
add(metric_id="EC005C", cn="B1 vs P1 样本总增量贡献利润差", en="B1 vs P1 total contribution profit difference (assumed)", value=t["total_profit_change"], unit="美元（样本）", population="封存测试集 12,800 人", sample_size=p6["n_test"], treatment="B1__q20", baseline="P1", method="12,800 × delta_profit，g=40%，c=$0.05", evidence=EV_SCEN, source_file="phase7_top20_vs_full.csv", source_field="total_profit_change [g=0.4, c=0.05]", interpretation="假设情景下样本预计总贡献利润差 +$642.88", limitations="总额等于 EC005 人均值 × 12,800；区间跨零，非企业实际利润改善")
be_p1 = be[(be.scenario == "A_full_marketing") & (be.strategy == "P1") & np.isclose(be.g, 0.4)].iloc[0]
add(metric_id="EC006", cn="P1 单封盈亏平衡成本", en="P1 break-even marginal cost per email", value=be_p1["breakeven_cost"], unit="美元/封", population="封存测试集 12,800 人", sample_size=p6["n_test"], treatment="P1", baseline="P0", method="c* = g·ΔR/q，g=40%", evidence=EV_SCEN, source_file="phase7_break_even.csv", source_field="breakeven_cost [scenario=A_full_marketing, strategy=P1, g=0.4]", interpretation="在 g=40% 假设下，单封盈亏平衡成本 c*=$0.1885，高于情景网格最大值 $0.10", limitations="收入增量 CI 跨零，c* 的 CI [−$0.0789, +$0.4559] 不稳定", ci_low=be_p1["breakeven_cost_ci_low"], ci_high=be_p1["breakeven_cost_ci_high"])

for mid, s, cn in [
    ("IV001", "B4-A__q20", "B4-A 相对 B1 预计贡献利润差"),
    ("IV002", "B4-B__q20", "B4-B 相对 B1 预计贡献利润差"),
    ("IV003", "B4-C__q20", "B4-C 相对 B1 预计贡献利润差"),
]:
    r = inv[(inv.strategy == s) & np.isclose(inv.g, 0.4) & np.isclose(inv.c, 0.05)].iloc[0]
    add(metric_id=mid, cn=cn, en=f"{s} vs B1 contribution profit difference (assumed)", value=r["total_profit"] if "total_profit" in r else r["delta_profit"] * p6["n_test"], unit="美元（样本）", population="封存测试集 12,800 人", sample_size=p6["n_test"], treatment=s, baseline="B1__q20", method="g=40%、c=$0.05 假设下的贡献利润差", evidence=EV_SCEN, source_file="phase7_model_investment_value.csv", source_field=f"delta_profit × 12,800 [strategy={s}, g=0.4, c=0.05]", interpretation=f"可覆盖额外非负固定投入为 $0（带符号 f_star={r['f_star_total']:+,.2f} 美元）", limitations="同预算成本抵消；区间跨零（B4-C 上界仍为负）；当前收益点估计不足以支持新增模型投入", ci_low=r["f_star_ci_low"], ci_high=r["f_star_ci_high"], p_raw=float(comp_row(s, "B1__q20", "B_primary_B4_vs_B1")["p_raw"]), p_adjusted=float(comp_row(s, "B1__q20", "B_primary_B4_vs_B1")["p_holm"]))

# ---------- 预算扩张边际收益 ----------
for mid, qf, qt, cn in [
    ("MG001", 0.0, 0.1, "0%→10% 预算档边际收入/封"),
    ("MG002", 0.1, 0.2, "10%→20% 预算档边际收入/封"),
    ("MG003", 0.2, 0.3, "20%→30% 预算档边际收入/封"),
    ("MG004", 0.3, 0.5, "30%→50% 预算档边际收入/封"),
    ("MG005", 0.5, 1.0, "50%→100% 预算档边际收入/封"),
]:
    r = marg[(np.isclose(marg.q_from, qf)) & (np.isclose(marg.q_to, qt)) &
             np.isclose(marg.g, 0.4) & np.isclose(marg.c, 0.05)].iloc[0]
    add(metric_id=mid, cn=cn, en=f"Marginal revenue per send {qf:.0%}->{qt:.0%}", value=r["marginal_revenue_per_send"], unit="美元/封", population="封存测试集沿冻结 B1 名单", sample_size=p6["n_test"], treatment=f"B1__q{int(qt*100)}", baseline=f"B1__q{int(qf*100)}", method="相邻预算档位 DR 收入差 / 新增发送数", evidence=EV_POST, source_file="phase7_marginal_returns.csv", source_field=f"marginal_revenue_per_send [q_from={qf}, q_to={qt}, g=0.4, c=0.05]", interpretation="用于观察沿冻结 B1 名单继续扩张的收益变化，非连续优化曲线", limitations="事后探索；覆盖率 >20% 后区间较宽且跨零；不宣称存在唯一最优预算", ci_low=r["ci_low_marginal_revenue"], ci_high=r["ci_high_marginal_revenue"], p_raw=r["p_delta_revenue"])

out = pd.DataFrame(rows, columns=FIELDS)
assert out.metric_id.is_unique
assert out.source_file.notna().all() and (out.source_file != "").all()
assert out.evidence_level.isin([EV_EXP, EV_DEV, EV_MAIN, EV_SEC, EV_POST, EV_SCEN, EV_ARITH]).all()
out.to_csv(REP / "final_metrics_registry.csv", index=False, encoding="utf-8-sig")
print(f"final_metrics_registry.csv: {out.shape[0]} rows x {out.shape[1]} cols")
print(out.evidence_level.value_counts().to_string())
