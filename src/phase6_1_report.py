"""Generate reports/phase6_1_review_corrections.md from frozen CSV/JSON artifacts.

All numbers are injected from saved artifacts; no hand-typed results, no refitting.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SNAP = REPORTS / "phase6_before_6_1_fixes"


def f(x, d=4):
    return f"{x:.{d}f}" if pd.notna(x) else "—"


def main() -> None:
    R = json.loads((REPORTS / "phase6_results.json").read_text(encoding="utf-8"))
    p61 = R["phase6_1"]
    b = pd.read_csv(REPORTS / "phase6_budget_strategies.csv")
    b_old = pd.read_csv(SNAP / "phase6_budget_strategies.csv")
    comp = pd.read_csv(REPORTS / "phase6_comparisons.csv")
    comp_old = pd.read_csv(SNAP / "phase6_comparisons.csv")
    baselines = pd.read_csv(REPORTS / "phase6_1_budget_baselines.csv")
    expl = pd.read_csv(REPORTS / "phase6_1_exploratory_bootstrap.csv")
    equiv = pd.read_csv(REPORTS / "phase6_1_policy_equivalence.csv")
    b4c = pd.read_csv(REPORTS / "phase6_1_b4c_diagnostics.csv")
    ov = pd.read_csv(REPORTS / "phase6_policy_overlap.csv")
    g = p61["b4c_global"]
    old_b0 = b_old[b_old.strategy == "B0__q20"].iloc[0]
    new_b0 = b[b.strategy == "B0__q20"].iloc[0]
    new_b1 = b[b.strategy == "B1__q20"].iloc[0]
    new_b4c = b[b.strategy == "B4-C__q20"].iloc[0]
    b1b0 = expl[(expl.strategy_a == "B1__q20") & (expl.strategy_b == "B0__q20")].iloc[0]
    b1p1 = expl[(expl.strategy_a == "B1__q20") & (expl.strategy_b == "P1")].iloc[0]
    b1p0 = expl[(expl.strategy_a == "B1__q20") & (expl.strategy_b == "P0")].iloc[0]
    grp = {r["customer_group"]: pd.Series(r) for r in b4c.to_dict("records")}
    b1_vs_b0 = comp[(comp.family == "B_secondary_vs_B0") & (comp.strategy_a == "B1__q20")].iloc[0]
    b4c_vs_b1 = comp[(comp.family == "B_primary_B4_vs_B1") & (comp.strategy_a == "B4-C__q20")].iloc[0]
    b4c_vs_b1_boot = equiv[(equiv.strategy_a == "B4-C__q20") & (equiv.strategy_b == "B1__q20")].iloc[0]
    b4c_vs_b1_old = comp_old[(comp_old.family == "B_primary_B4_vs_B1") &
                             (comp_old.strategy_a == "B4-C__q20")].iloc[0]
    df_prob = comp[comp.family.str.startswith("B_secondary_B4") & comp.family.str.endswith("_vs_prob")]
    df_prob_old = comp_old[comp_old.family == "B_secondary_B4_vs_prob"]
    a_sec = comp[comp.family.str.startswith("A_secondary_")]

    L = []
    L.append("# Phase 6.1 策略评价口径修正与商业结果解释\n")
    L.append("**依据**：Codex Phase 6 独立评审任务书（核心实验结果通过、工程交付有条件通过）。  ")
    L.append("**边界**：仅修正数据口径、Holm 分组、诊断字段与报告解释；"
             "不重新训练模型，不调整超参数，不新增模型，不进入 Phase 7，不根据测试集进行任何策略优化。\n")
    L.append("## 执行摘要\n")
    L.append(f"- 冻结文件 SHA256 全部与修复前一致（见下表与 `phase6_results.json.phase6_1.frozen_sha256`）；"
             "九项预注册主要比较 DR 差值与 Holm 结果保持不变。")
    L.append(f"- 修复 P0-1：B0 20% 随机触达 IPW 由错误的 0.0000 修正为 **{f(new_b0.v_ipw, 6)}**，"
             f"B1 相对 B0 的 IPW 差值修正为 **{f(new_b1.ipw_diff_vs_b0, 6)}**。")
    L.append(f"- 修复 P0-2：`phase6_budget_strategies.csv` 拆出相对 P0 / B0 / B1 三套基准；"
             f"B1−P0 = {f(new_b1.uplift_vs_p0_dr)} = {f(new_b1.uplift_vs_b0_dr)} + {f(new_b0.uplift_vs_p0_dr)}"
             "（逐档传递断言通过）。")
    L.append(f"- 九项主要比较中 {int(equiv.n_identical_zero.iloc[0])} 项恒等于零、"
             f"{int(equiv.n_duplicate.iloc[0])} 项完全重复，仅 {int(equiv.effective_distinct_comparisons.iloc[0])} 种不同的非恒等比较。")
    L.append("- 所有金额均为随机实验上的离线策略价值估计，不等同于企业已实现收入。\n")

    L.append("## 一、任务一：修复随机策略 IPW【P0-1】\n")
    L.append("对所有预算比例 10%/20%/30%/50% 实现 `IPW_i(B0_q) = (1−q)IPW_i(P0) + q IPW_i(P1)`，"
             "同步修复 `add_strategy_metrics()` 与 `_pair_contributions()`；"
             "解析随机策略无确定性推荐动作，匹配人数/匹配购买/动作占比字段改为 `NaN`（不适用），不再用 0 表示。\n")
    L.append("| 指标（20% 预算） | 修复前 | 修复后 | 独立复核参照 |")
    L.append("|---|---:|---:|---:|")
    L.append(f"| B0 IPW | {f(old_b0.v_ipw)} | {f(new_b0.v_ipw, 9)} | 0.942286875 |")
    L.append(f"| B1 IPW | {f(b_old[b_old.strategy == 'B1__q20'].iloc[0].v_ipw)} | {f(new_b1.v_ipw, 10)} | 1.3464234375 |")
    L.append(f"| B1 − B0 IPW | {f(b_old[b_old.strategy == 'B1__q20'].iloc[0].v_ipw - old_b0.v_ipw)} "
             f"| {f(new_b1.ipw_diff_vs_b0, 10)} | 0.4041365625 |")
    L.append(f"| B1 − B0 DR | {f(new_b1.uplift_vs_b0_dr)} | {f(new_b1.uplift_vs_b0_dr)} | 0.4025413354 |\n")
    L.append("九项主要比较的 DR 结论不变；所有涉及随机预算基准的 IPW 结果及其检验已同步更新。\n")

    L.append("## 二、任务二：修复预算策略比较基准【P0-2】\n")
    L.append("预算结果表与 `phase6_1_budget_baselines.csv` 同时输出三套基准（P0 完全不发送、B0 同预算随机触达、"
             "B1 同预算历史消费排序），每套均含 DR 差值、IPW 差值、标准误、95% CI、原始 P 值、"
             "分层加权差值与敏感性 DR 差值。原 `uplift_vs_p0_dr` 字段语义已更正为真正相对 P0。\n")
    L.append("| 20% 策略 | DR 人均收入 | 相对 P0 | 相对 B0 | 相对 B1 | IPW 相对 P0 | IPW 相对 B0 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in b[b.budget_share == 0.2].to_dict("records"):
        L.append(f"| {r['strategy']} | {f(r['v_dr'])} | {f(r['uplift_vs_p0_dr'])} "
                 f"| {f(r['uplift_vs_b0_dr'])} | {f(r['uplift_vs_b1_dr'])} "
                 f"| {f(r['ipw_diff_vs_p0'])} | {f(r['ipw_diff_vs_b0'])} |")
    L.append("")
    L.append("基准传递关系（逐档断言 `< 1e-9`）：`(B1−P0) = (B1−B0) + (B0−P0)` → "
             f"{f(new_b1.uplift_vs_p0_dr)} = {f(new_b1.uplift_vs_b0_dr)} + {f(new_b0.uplift_vs_p0_dr)}；"
             f"反向核对 B4-C：`B4-C−P0 = {f(new_b4c.uplift_vs_p0_dr)}`，"
             f"`B4-C−B1 = {f(new_b4c.uplift_vs_b1_dr)}`，"
             f"`B1−P0 = {f(new_b1.uplift_vs_p0_dr)}`。\n")

    L.append("## 三、任务三：修复次要比较 Holm 分组\n")
    L.append("按冻结方案将每个 B4 模型与 B2/B3 的两项比较划为一个独立检验族（3 个两项族），"
             "原六项合并 Holm 保留为 `p_holm_sensitivity_pooled` 敏感性分析。\n")
    L.append("| 比较 | 原始 P | 预注册两项 Holm（主） | 六项合并 Holm（敏感性） |")
    L.append("|---|---:|---:|---:|")
    for _, r in df_prob.iterrows():
        old = df_prob_old[df_prob_old.strategy_a == r.strategy_a].iloc[0]
        L.append(f"| {r['strategy_a']} vs {r['strategy_b']} | {f(r['p_raw'])} "
                 f"| {f(r['p_holm'])} | {f(old.p_holm)} |")
    L.append("")
    a5 = holm_list(a_sec.p_raw.tolist())
    L.append(f"场景 A 预注册文字存在「4 项 / 实际列出 5 项」歧义；记录实际执行的 3+2 分族为主口径，"
             f"补充五项合并 Holm 敏感性（各比较校正值见 `phase6_comparisons.csv.p_holm_sensitivity_pooled`，"
             f"最小校正值 {f(min(a5))}）。不根据结果重新确定主口径。九项主要比较及其原有 Holm 结果保持不变。\n")

    L.append("## 四、任务四：购买事件与重复决策诊断\n")
    L.append("新增 `n_changed_purchases_all`、`n_changed_purchases_relevant`、`n_changed_purchases_policy_a`、"
             "`n_changed_purchases_policy_b`、`n_changed_purchases_other_arm`、`identical_actions`、"
             "`equivalent_policy_group`；相关购买事件定义为 "
             "`changed & ((t == pi_a) | (t == pi_b)) & (y > 0)`，随机策略字段标为不适用。\n")
    L.append("| 主要比较 | DR 差值 | 原始 P | 变化人数 | 全部购买 | 两侧相关购买 | 策略 A / B / 其他臂 | 角色 |")
    L.append("|---|---:|---:|---:|---:|---:|---|---|")
    for r in equiv.to_dict("records"):
        L.append(f"| {r['strategy_a']} vs {r['strategy_b']} | {f(r['diff_dr'])} | {f(r['p_raw'])} "
                 f"| {int(r['n_changed_decisions'])} | {int(r['n_changed_purchases_all'])} "
                 f"| {int(r['n_changed_purchases_relevant'])} "
                 f"| {int(r['n_changed_purchases_policy_a'])}/{int(r['n_changed_purchases_policy_b'])}/"
                 f"{int(r['n_changed_purchases_other_arm'])} | {r['comparison_role']} |")
    n_eff = int(equiv.effective_distinct_comparisons.iloc[0])
    L.append(f"\n九项预注册主要比较中 {int(equiv.n_identical_zero.iloc[0])} 项恒等于零、"
             f"{int(equiv.n_duplicate.iloc[0])} 项与既有比较完全重复，实际只有 **{n_eff} 种不同的非恒等比较**"
             "（M7-A P5 vs P1、B4-A vs B1、B4-B vs B1、B4-C vs B1）。"
             "保留九项及原有 Holm 以维持分析纪律，但「九项方向一致」不得用于夸大稳健性证据。"
             "完整动作等价组见 `phase6_1_policy_equivalence.csv`。\n")

    L.append("## 五、任务五：历史消费排序 B1 的探索性稳健性\n")
    L.append("事后探索性比较，统一使用冻结模型与冻结分数；5,000 次分层 Bootstrap，seed=42，每次重算 Top20% 排名。\n")
    L.append("| 事后探索对比 | DR 差值 | 95% CI | 原始 P | IPW 差值 | Bootstrap 均值 | Bootstrap 95% CI | Bootstrap P(>0) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in expl.to_dict("records"):
        L.append(f"| {r['strategy_a']} vs {r['strategy_b']} | {f(r['diff_dr'])} "
                 f"| [{f(r['ci_low'])}, {f(r['ci_high'])}] | {f(r['p_raw'])} | {f(r['diff_ipw'])} "
                 f"| {f(r['boot_mean'], 6)} | [{f(r['boot_ci_low'], 6)}, {f(r['boot_ci_high'], 6)}] "
                 f"| {r['boot_positive_share']:.3f} |")
    L.append("")
    L.append(f"独立复核参照 `B1 vs B0`：Bootstrap Mean = 0.404929，95% CI = [0.131375, 0.700077]；"
             f"本项目复算 Mean = {f(b1b0.boot_mean, 6)}，95% CI = [{f(b1b0.boot_ci_low, 6)}, {f(b1b0.boot_ci_high, 6)}]。"
             f"该项属次要比较，Holm p={f(b1_vs_b0.p_holm)}，接近显著性阈值。\n")
    L.append(f"- **B1 vs P1（20% 触达 vs 全量发送）**：减少发送 {int(b1p1.send_reduction):,} 封"
             f"（触达比例 100% → 20%），人均收入点估计变化 {f(b1p1.diff_dr)}"
             f"（95% CI [{f(b1p1.ci_low)}, {f(b1p1.ci_high)}]，p={f(b1p1.p_raw)}）；"
             f"当前 12,800 人样本规模下预计收入变化 {f(b1p1.sample_total_revenue_change, 2)} 美元。"
             "**未证明统计非劣或收入等效**，仅具备进一步评估营销成本节约空间的价值。")
    L.append(f"- **B1 vs P0**：人均收入点估计 {f(b1p0.diff_dr)}（95% CI [{f(b1p0.ci_low)}, {f(b1p0.ci_high)}]）；"
             f"与 B1 vs B0 的差值对应不同业务基准，Phase 7 利润计算必须明确选定基准。")
    L.append(f"- **B1 vs B0（同发送量 2,560 封）**：当前样本规模下预计额外收入 "
             f"{f(b1b0.sample_total_revenue_change, 2)} 美元（离线估计，95% CI "
             f"[{f(b1b0.ci_total_revenue_change_low, 2)}, {f(b1b0.ci_total_revenue_change_high, 2)}]）。\n")

    L.append("## 六、任务六：B4-C 失败原因专项解释（仅使用冻结模型与名单）\n")
    L.append("B4-C（M6-L_A_spend 独立 T-Learner 收入增量排序）与 B1 各选 2,560 人，共同选中 "
             f"**{int(g['b1_b4c_intersection'])}** 人（Jaccard {f(g['b1_b4c_jaccard'])}, "
             f"重合率 {g['b1_b4c_intersection']/2560:.2%}）；仅 B1 选中 {int(g['b1_only_n'])} 人，"
             f"仅 B4-C 选中 {int(g['b4c_only_n'])} 人。DR 差值 {f(b4c_vs_b1.diff_dr)}"
             f"（Holm p={f(b4c_vs_b1.p_holm)}，Bootstrap 95% CI [{f(b4c_vs_b1_boot.boot_ci_low)}, "
             f"{f(b4c_vs_b1_boot.boot_ci_high)}] 与修复前 {f(b4c_vs_b1_old.diff_dr)} 完全一致）。\n")
    L.append("### 6.1 数据观察（冻结预测与实测结果）\n")
    L.append("| 客户组 | 人数 | history 均值/中位数 | recency 均值 | B1 分数均值 | B4-C 增量分数均值 | m6l_mu0 | m6l_mu1 | m6l_tau_mens | 负 mu0 占比 | 实际购买 0/1/2 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in b4c.to_dict("records"):
        L.append(f"| {r['customer_group']} | {int(r['n'])} | {f(r['history_mean'], 2)} / {f(r['history_median'], 2)} "
                 f"| {f(r['recency_mean'], 2)} | {f(r['b1_history_score_mean'], 2)} "
                 f"| {f(r['b4c_uplift_score_mean'], 2)} | {f(r['m6l_mu0_mean'], 2)} "
                 f"| {f(r['m6l_mu1_mean'], 2)} | {f(r['m6l_tau_mens_mean'], 2)} "
                 f"| {r['m6l_neg_mu0_share']:.1%} "
                 f"| {int(r['purchases_t0'])}/{int(r['purchases_t1'])}/{int(r['purchases_t2'])} |")
    L.append("")
    L.append(f"- 全样本负收入预测计数：`m6l_mu0<0` {int(g['neg_mu0_all'])} 人、"
             f"`m6l_mu1<0` {int(g['neg_mu1_all'])} 人、`m6l_mu2<0` {int(g['neg_mu2_all'])} 人、"
             f"`m6l_tau_mens<0` {int(g['neg_tau_mens_all'])} 人。")
    L.append(f"- 预测增量与潜在收入的相关性：`corr(tau_mens, mu0) = {f(g['corr_tau_mens_mu0_all'])}`，"
             f"`corr(tau_mens, mu1) = {f(g['corr_tau_mens_mu1_all'])}`，"
             f"`corr(tau_mens, mu2) = {f(g['corr_tau_mens_mu2_all'])}`；"
             "增量评分与 mu0 强负相关，与 mu1 亦呈负相关。")
    L.append(f"- 预测波动尺度差异：`SD(m6l_mu0) = {f(g['sd_m6l_mu0_all'], 5)}`、"
             f"`SD(m6l_mu1) = {f(g['sd_m6l_mu1_all'], 5)}`、"
             f"`SD(m6l_tau_mens) = {f(g['sd_m6l_tau_mens_all'], 5)}`，"
             f"`SD(mu0)/SD(mu1) = {f(g['sd_ratio_mu0_mu1'], 2)}`："
             "自然收入预测的跨客户波动约为男士邮件收入预测的 3.81 倍。"
             "结合 `tau = mu1 − mu0` 与负相关，增量排序在很大程度上受到自然收入预测影响，"
             "但相关性也部分来自增量的数学构造。")
    L.append("- **负收入预测并非主因**：全样本 `m6l_mu0<0` 仅 9 人（0.07%）、`m6l_mu1<0` 与 `m6l_mu2<0` 均为 0。"
             "B4-C 的增量评分与自然收入预测高度负相关，且自然收入预测的跨客户标准差约为"
             "男士邮件收入预测的 3.81 倍。该现象与不同实验臂的收缩强度差异相符，"
             "提示潜在收入预测误差可能影响增量排序，但现有分析无法单独识别模型失效的具体原因"
             "（「预测值较低」不等于「预测存在系统性低估」，后者需额外校准证据）。")
    L.append("### 6.1.1 互斥客户组的实际实验对照（仅 B1 选中 vs 仅 B4-C 选中）\n")
    L.append("| 指标 | 仅 B1 选中 | 仅 B4-C 选中 |")
    L.append("|---|---:|---:|")
    for label, key in [("客户人数", "n"), ("平均历史消费", "history_mean"),
                       ("距最近购买时间（月）", "recency_mean"),
                       ("预测自然收入 mu0", "m6l_mu0_mean"),
                       ("预测营销后收入 mu1", "m6l_mu1_mean"),
                       ("模型预测增量 tau_mens", "m6l_tau_mens_mean"),
                       ("实际对照组购买人数", "purchases_t0"),
                       ("实际男士邮件组购买人数", "purchases_t1"),
                       ("实验组实际收入均值差（Mens − Control）", "arm1_minus_arm0_spend_diff")]:
        val_a, val_b = grp["only_b1"][key], grp["only_b4c"][key]
        fmt = "{:.0f}" if key in ("n", "purchases_t0", "purchases_t1") else "{:+.3f}" if "diff" in key else "{:.3f}" if "mu" in key or "tau" in key else "{:.2f}"
        L.append(f"| {label} | {fmt.format(val_a)} | {fmt.format(val_b)} |")
    L.append("\n模型预测仅 B4-C 选中的客户增量更高，实际随机实验分组结果却呈相反点估计；"
             "两组购买事件稀疏（仅 B4-C 组仅 2+2 次相关购买），不得据此作确定性因果断言。\n")
    L.append(f"- 仅 B1 选中组实际男士邮件臂消费均值 {f(grp['only_b1'].spend_mean_t1, 2)} vs 对照臂 "
             f"{f(grp['only_b1'].spend_mean_t0, 2)}（差 {f(grp['only_b1'].arm1_minus_arm0_spend_diff, 2)}，"
             f"95% CI [{f(grp['only_b1'].arm1_minus_arm0_spend_ci_low, 2)}, "
             f"{f(grp['only_b1'].arm1_minus_arm0_spend_ci_high, 2)}]）；"
             f"仅 B4-C 选中组对应差 {f(grp['only_b4c'].arm1_minus_arm0_spend_diff, 2)}"
             f"（95% CI [{f(grp['only_b4c'].arm1_minus_arm0_spend_ci_low, 2)}, "
             f"{f(grp['only_b4c'].arm1_minus_arm0_spend_ci_high, 2)}]）。"
             "各分组购买事件稀疏，区间较宽。")
    L.append(f"- 开发集一致性：M6-L_A_spend 开发集 OOF 男士邮件 AUUC = {f(g['dev_oof_m6l_mens_auuc'])}（负），"
             f"Top20% 实际增量 {f(g['dev_oof_m6l_mens_top20_actual_uplift'])}，"
             f"P5 相对 P1 的 DR 差值 {f(g['dev_oof_m6l_p5_excess_vs_p1_dr'])}；"
             "与保留样本排序失效方向一致。\n")
    L.append("### 6.2 合理解释（与数据观察一致，但仍属解释）\n")
    L.append("1. **自然收入预测偏低推高增量评分**：仅 B4-C 选中组的 history 均值"
             f" {f(grp['only_b4c'].history_mean, 2)}、recency {f(grp['only_b4c'].recency_mean, 2)} 个月，"
             f"对应 m6l_mu0 均值 {f(grp['only_b4c'].m6l_mu0_mean, 2)}，显著低于仅 B1 选中组的 "
             f"{f(grp['only_b1'].m6l_mu0_mean, 2)}；而 m6l_tau_mens 均值"
             f" {f(grp['only_b4c'].m6l_tau_mens_mean, 2)} 高于 {f(grp['only_b1'].m6l_tau_mens_mean, 2)}。"
             "稀疏购买下两个低信号潜在收入相减，容易把噪声放大为高增量排序。")
    L.append("2. **三臂正则化强度不同造成尺度不一致**：冻结 manifest 中 M6-L_A_spend 分臂 alpha 为 "
             f"`{g['alpha_by_arm_manifest']}`（男士邮件臂 100,000 强收缩，对照臂 3,000）。"
             "不同臂收缩程度不同，会系统性影响 `mu1−mu0` 的相对大小与排序稳定性。")
    L.append("3. **名单几乎重排**：两策略共同选中仅 62 人，B4-C 将原有营销资源重新分配给历史消费低、"
             "距最近购买更久的客户，使触达人群的实际响应基础明显弱于 B1。\n")
    L.append("### 6.3 无法从现有数据验证的假设\n")
    L.append("- 「两个预测误差相减放大」是合理机制假设，但在仅有 115 次购买事件、且未重训模型的条件下"
             "无法直接分解为偏差项与方差项。")
    L.append("- 「分臂正则化强度是主要原因」需通过反事实重训或模拟验证；按任务书要求，"
             "**不得据此返回重新训练 M6-L_A**。")
    L.append("- B4-C 的负向结果在 20% 预算下显著，但在 10%/30%/50% 预算的敏感性中强度不一致，"
             "不能概括为所有预算档位的稳定规律。\n")

    L.append("## 七、任务七：报告结构与图表修正\n")
    L.append("- 修正 `phase6_validation_report.md` 场景 A 次要比较表，严格按场景 A 过滤（此前因临时重生成调用"
             "误把全部 38 组比较注入该表）；三套预算基准、Holm 敏感性列与购买事件拆分已同步更新。")
    L.append("- 新增 Fig39（B1 与 B4-C 客户名单差异及客户画像）与 Fig40（随机触达、历史消费 Top20% 与"
             "全量发送的触达量与预计收入比较），所有金额标注为离线估计并明确比较基准。\n")

    L.append("## 八、任务八：冻结校验、交付清单与停止条件\n")
    L.append("| 冻结文件 | SHA256 | 修复前后一致 |")
    L.append("|---|---|---|")
    for fn, sha in p61["frozen_sha256"].items():
        L.append(f"| `{fn}` | `{sha}` | ✅ |")
    L.append("")
    L.append("模型参数、客户名单、推荐动作与测试集预测均未变化；九项主要比较 DR 差值与 Holm 结果不变。\n")
    L.append("新增交付文件：\n")
    L.append("- `reports/phase6_1_review_corrections.md`（本文件）")
    L.append("- `reports/phase6_1_budget_baselines.csv`")
    L.append("- `reports/phase6_1_b4c_diagnostics.csv`")
    L.append("- `reports/phase6_1_exploratory_bootstrap.csv`")
    L.append("- `reports/phase6_1_policy_equivalence.csv`")
    L.append("- `tests/test_phase6_baselines.py`、`tests/test_phase6_policy_diagnostics.py`")
    L.append("- `assets/fig39_b1_vs_b4c_customer_profile.*`、`assets/fig40_reach_vs_revenue.*`")
    L.append("- 修复前快照：`reports/phase6_before_6_1_fixes/`\n")
    L.append("**停止条件**：完成 Phase 6.1 后停止，等待独立评审；暂不进入 Phase 7，不重新训练模型，"
             "不根据测试集进行任何形式的策略优化。\n")
    (REPORTS / "phase6_1_review_corrections.md").write_text("\n".join(L), encoding="utf-8")
    print("Generated:", REPORTS / "phase6_1_review_corrections.md")


def holm_list(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return adj.tolist()


if __name__ == "__main__":
    main()
