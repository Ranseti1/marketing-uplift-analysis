# Phase 7.1 评审修正说明：财务指标基准修复与实验方案校准

> 依据 Codex「Phase 7 独立评审」的 Phase 7.1 最终修订任务书（8 项任务）。
> 修正前快照保留在 `reports/phase7_before_7_1_fixes/`；修正后逐项验收见 `reports/phase7_1_metric_audit.csv`。
> **未重新训练模型、未重新选择客户、未新增排序策略、未修改测试集策略；Phase 6 冻结文件 SHA256 与 Phase 6.1 快照完全一致。全部成本与毛利率仍为情景假设。**

---

## 一、两项 P0 工程错误修复

### P0-1：同预算 ROI 与每千次触达利润重复扣除发送成本

**原因**：`profit_analysis.py` 对所有比较基准统一套用 `1000(gΔR/q − c)` 与 `(gΔR − cq)/(cq)`；同预算下 `q_A = q_B`，增量发送成本为零，两项指标错误地把策略自身成本当作增量成本再次扣除。

**修复**：区分绝对营销指标与策略差异指标。

| 指标 | 定义 | 适用范围 |
|---|---|---|
| `marketing_roi_vs_p0` | `(gΔR_vs_P0 − cq_A)/(cq_A)` | 策略相对 P0 的绝对营销 ROI，独立列示；`cq_A=0` 标 N/A |
| `profit_per_1000` / `profit_per_1000_difference` | `1000 × ΔΠ(A,B)/q_A` | 相对 P0 时与 `1000(gΔR/q − c)` 恒等；同预算时即 `1000×gΔR/q_A` |
| `roi` / `incremental_roi` | `ΔΠ(A,B)/ΔC(A,B)` | 仅 `ΔC>0` 有定义；同预算及 `c=0` 标 `NaN` |

**验收案例（B1__q20 vs B1，g=0.4，c=$0.05）**：

| 字段 | 修复前 | 修复后 |
|---|---:|---:|
| `delta_revenue` / `delta_cost` / `delta_profit` | 0 / 0 / 0 | 0 / 0 / 0 |
| `profit_per_1000` / `profit_per_1000_difference` | −50.0 | 0.0 |
| `roi` / `incremental_roi` | −1.0（−100%） | NaN |
| `marketing_roi_vs_p0` | 未单列 | 18.871441（相对 P0 绝对营销 ROI） |

受影响的 **840 行同预算情景**（其中 630 行非零成本）全部修正；主要 `delta_profit` 与 `total_profit` 在 1,500 行中逐行保持不变。

### P0-2：盈亏平衡成本在同预算比较中失去经济含义

**原因**：375 行盈亏平衡表对所有比较基准都输出 `breakeven_cost = gΔR/q_A`，但同预算下 `ΔΠ = gΔR` 与 `c` 无关，不存在有限单封成本临界点。

**修复**：新增 `threshold_applicable`、`point_estimate_state`、`inequality_direction`、`reason` 字段；修正临界点、区间与毛利率临界点。

| 比较类型 | 成本临界点 | 毛利率临界点 | 点估计状态 |
|---|---|---|---|
| 策略 vs P0（`q_A≠q_B`） | `gΔR/(q_A−q_B)`，附收入 CI 转换区间 | `c q_A/ΔR`（ΔR>0） | 存在非负临界点 / 非负成本无交点 |
| 相同触达比例、收入不同 | `N/A`（成本抵消） | `N/A` | 始终占优 / 始终处于劣势 |
| 相同触达比例、收入相同（含自身比较与 100% 退化） | `N/A` | `N/A` | 所有成本下持平 |

- 216 行不适用（210 行 B0/B1 同预算 + 6 行 P0 vs P0）的 `breakeven_cost`、CI、`breakeven_margin_at_c005`、`cost_threshold_vs_baseline` 全部为 `NaN`，`threshold_applicable=False`，逐行写入 `reason`。
- 6 行负的代数临界点保留原值，明确标记为「非负成本范围内不存在交点」。
- 相对 P0 的成本临界点保持不变（P1，`g=40%`：`c*=$0.1884894`，CI `[−$0.0789, +$0.4559]`）。
- 新增 `breakeven_cost_ci()` 按 `q_A−q_B` 的符号正确排序区间上下界。

---

## 二、模型投入上限、情景等价性与措辞修订

1. **模型投入上限（`phase7_model_investment_value.csv`，36 行）**：保留 `f_star_total`（相对 B1 的带符号预计贡献利润差）与 `f_star_ci_low/high`，新增 `affordable_fixed_cost_point = max(0, f_star_total)`（本样本全部为 `$0`），并更新 `verdict`，明确点估计为负代表收益缺口而非负的可投入预算。
2. **等价分组修复**：7 种 `__q100` 预算策略由 `ANALYTIC_RANDOM` 统一归入 P1 的等价组 `EQ02`（数学退化为全量触达）；`B0__q10..q50` 保留 `ANALYTIC_RANDOM`（解析随机，无冻结确定性动作向量）；新增 `equivalence_basis` 列。明确 1,500 行是**情景计算记录数**，不是 1,500 项独立实验或独立策略；`A_full_marketing` 与 `C_dynamic` 使用完全相同的 10 项全量策略输入（各 120 行，跨场景重复展示）。
3. **经营措辞统一**：
   - 边际收益改为「沿历史消费排序扩张时，边际收入点估计总体下降；覆盖率超过 20% 后各扩张区间估计不确定性较大，尚不足以确定最优触达比例」，并注明 −$0.2167 → −$0.1603 非严格单调递减；
   - 三层事实区分：80% 发送量下降是策略定义事实、80% 成本节约依赖统一单封边际成本假设、贡献利润改善仍存在收入不确定性；
   - 12 组 `(g,c)` 情景共享同一收入估计，不构成 12 次独立验证；
   - 所有「总利润」统一为「预计总增量贡献利润」并注明相对基准。

---

## 三、下一轮实验提案校准（`docs/next_experiment_proposal.md`）

| 评审问题 | 修订 |
|---|---|
| 用 `segment × conversion` 分层 | 删除；改用历史消费五分位 × 距最近购买时间分组 × 历史商品偏好 × 是否多渠道客户（均为实验前变量） |
| 以 `row_id` 为随机化单位 | 改为企业真实客户唯一标识 `customer_id`；`row_id` 仅用于离线模拟演示 |
| 沿用旧测试集名单 | 在新实验目标人群与实验前历史窗口按冻结 B1 规则重算资格并冻结 |
| 旧配对 DR 方差直接外推 | 主估计量改为平行组 ITT 人均贡献利润差，DR/回归调整仅作辅助；独立臂等样本量按 `n ≈ (z_{1−α/2}+z_{1−β})²(σ_A²+σ_B²)/δ²` 重新规划 |
| 9.6 万样本量 | 明确定位为旧离线配对 DR 精度的参考情景，不作为新实验确定的样本量 |
| 单侧 α=0.025 与 95% 单侧/双侧 CI 混用 | 统一为单侧 α=0.025 对应单侧 97.5% 置信下限（等价于双侧 95% CI 下限）；事前确定优效性/非劣性、护栏指标与 Holm 多重推断规则，并锁定分析计划、客户资格、`c` 与 `g` |

---

## 四、自动化验收与交付

- 新增 `tests/test_profit_baseline_consistency.py`（11 项断言），覆盖 Codex 要求的全部 10 类必测项与验收案例；全量自动化测试 **73/73 通过**。
- `reports/phase7_1_metric_audit.csv`：16 项修复前后对照检查，16/16 PASS。
- 同步更新：`src/profit_analysis.py`、`src/budget_marginal_analysis.py`、`src/phase7_figures.py`、`src/build_phase7_notebook.py`、`src/phase7_1_audit.py`、5 个 Phase 7 CSV、`reports/phase7_results.json`、`reports/phase7_profit_report.md`、`docs/next_experiment_proposal.md`、`docs/decision_log.md`、`README.md`、`notebooks/07_profit_and_budget_analysis.ipynb`（执行 0 报错）及 Fig41–Fig47。
- **停止条件**：完成 Phase 7.1 后停在独立评审，不进入 Phase 8，不上传 GitHub，不修改测试集策略。
