# Phase 5A.1 基础框架修正与对照报告

**依据**：Codex「Hillstrom营销增量分析」对话框 2026-12-25 16:29 UTC 对 Phase 5A 的有条件通过评审与 Phase 5A.1 任务书。
**数据纪律**：仅锁定开发集 `n=51,200`（463 次购买），独立测试集 12,800 行 / 115 次购买保持封存；修正前后结果独立保留，修正前快照位于 `reports/phase5a_before_corrections/`。

## 1. 修正清单与落地位置

| 编号 | 问题 | 修正措施 | 代码/产物 |
|---|---|---|---|
| P0-1 | 内层 3 折调参前已在整个外层训练集拟合预处理器，内层验证集参与标准化/分位点/样条结点估计 | 内层每折仅在**内层训练集**独立 `fit(FeatureBuilder)`；参数选定后在**完整外层训练集**重拟合预处理器与模型，再预测外层验证折 | `src/features.py`、`src/baseline_models.py` |
| P0-2 | Ridge `alpha` 15/15 命中网格上界 1000 | 扩展至 `0.1/1/10/100/1000/3000/10000/30000/100000`；保存全部候选参数的 CV 误差与边界命中 | `reports/phase5a_1_tuning_grid.csv`、`phase5a_1_grid_boundary_summary.csv` |
| P1-1 | Feature C 同时含 `is_multichannel` 与 `channel_Multichannel`，且保留与样条线性冗余的原始 `recency_z` | 统一 A/B/C 渠道口径为完整 channel one-hot（Web 参考），移除 `is_multichannel`；C 移除原始连续项，其余控制变量与 A 完全一致；增加重复列/常量列/矩阵秩审计 | `src/features.py`、`phase5a_1_feature_audit.csv` |
| P1-2 | M1/M2 单臂模型构建了常量处理变量与重复处理交互特征 | 单臂模型直接用普通特征矩阵 `X`，无处理交互设计 | `src/baseline_models.py` |
| P1-3 | M0/M1/M2 OOF 排序分数未持久化 | 保存宽表 `reports/phase5a_baseline_rankings.parquet`（含 `history_score`/`natural_conversion_score`/`mens_response_score`/`womens_response_score`） | `reports/phase5a_baseline_rankings.parquet` |
| 新增 | 缺少「仅用分组均值」的事实预测基准 | 新增 M-1：按训练折各营销组结果均值预测，比较 Visit/Conversion Log Loss 与 Spend RMSE | `phase5a_1_m1_baseline_oof.parquet`、`phase5a_1_m1_baseline_metrics.csv` |
| 新增 | 增量排序分组受折间尺度影响，缺少 Top20−Bottom20 区间与折间方向 | 同时保留全局 OOF 分位数与折内独立分位数，增加 Top20%/Bottom20% 实际增量差、95% CI 与折间方向一致性 | `phase5a_1_calibration_extended.csv` |

## 2. 特征矩阵审计（消除重复编码与线性冗余）

| 版本 | 列数 | 完全重复列对 | 常量列 | 数值秩 | 线性依赖数 | 最小归一奇异值 |
|---|---:|---:|---:|---:|---:|---:|
| A | 9 | 2 | 2 | 9 | 0 | 0.26249 |
| B | 18 | 2 | 2 | 18 | 0 | 0.05840 |
| C | 18 | 2 | 2 | 18 | 0 | 0.00677 |

A/B/C 均统一包含 `channel_Phone`、`channel_Multichannel`、`zip_Urban`、`zip_Rural`；A 与 C 的其余客户控制变量完全一致，差异仅在于 A 的连续线性项 vs C 的 B-spline 基函数，因此 A/C 对照可归因于非线性表示。

## 3. M-1 实验分组均值基准：复杂模型到底带来多少事实预测改善？

M-1 完全不看客户特征，仅用每个外层训练折中对应营销组的结果均值作为折外预测。

| 目标 | 指标 | M-1 分组均值 | 代表性模型 | 绝对改善 | 相对改善 |
|---|---|---:|---|---:|---:|
| visit | Log Loss | 0.413353 | M3_LogitInteract_C_visit = 0.399707 | +0.013646 | +3.3013% |
| conversion | Log Loss | 0.051120 | M3_LogitInteract_B_conversion = 0.050687 | +0.000433 | +0.8479% |
| spend | RMSE | 14.753473 | M4_RidgeInteract_A_spend = 14.752714 | +0.000758 | +0.0051% |
| spend | RMSE | 14.753473 | M4_RidgeInteract_B_spend = 14.752598 | +0.000875 | +0.0059% |
| spend | RMSE | 14.753473 | M4_RidgeInteract_C_spend = 14.750828 | +0.002645 | +0.0179% |

**解读**：分类目标仅获得个位数百分比的 Log Loss 改善；收入预测 RMSE 的改善幅度极小（不足 0.01%）。这说明当前实验前客户特征对**事实消费金额**的额外预测能力非常有限，后续必须区分事实预测能力与增量排序能力，并以策略价值评价判断是否值得投入个性化。

## 4. 扩展 Ridge 正则化网格与边界命中

| 模型族 | 候选数/折 | 命中边界的候选参数组合数 | 五折选中值 |
|---|---:|---:|---|
| M4_RidgeInteract_A_spend | 45 | 10 | 10000, 10000, 10000, 10000, 3000 |
| M4_RidgeInteract_B_spend | 45 | 10 | 3000, 10000, 10000, 3000, 10000 |
| M4_RidgeInteract_C_spend | 45 | 10 | 3000, 3000, 3000, 3000, 3000 |

完整候选参数 CV 误差与边界标记见 `phase5a_1_tuning_grid.csv`。

## 5. 修正前后结果对照（严禁为追求旧结果一致而保留错误流程）

修正同时改变了三处影响数值的因素：嵌套预处理、扩展 alpha 网格、统一渠道与去冗余特征。以下列出关键指标变化，完整表格见 `phase5a_1_before_after.csv`。

| 模型 | 指标 | 修正前 | 修正后 | 差值（后−前） |
|---|---|---:|---:|---:|
| M3_LogitInteract_A_visit (A) | average_precision | 0.22572 | 0.22780 | +0.002074 |
| M3_LogitInteract_A_visit (A) | log_loss | 0.40093 | 0.40002 | -0.000916 |
| M3_LogitInteract_B_conversion (B) | average_precision | 0.01449 | 0.01460 | +0.000114 |
| M3_LogitInteract_B_conversion (B) | log_loss | 0.05069 | 0.05069 | -0.000006 |
| M3_LogitInteract_C_visit (C) | average_precision | 0.22865 | 0.22874 | +0.000097 |
| M3_LogitInteract_C_visit (C) | log_loss | 0.39971 | 0.39971 | -0.000007 |
| M4_RidgeInteract_A_spend (A) | rmse | 14.75298 | 14.75271 | -0.000267 |
| M4_RidgeInteract_C_spend (C) | rmse | 14.75259 | 14.75083 | -0.001761 |

参数变化（五折选中值）：

- `M1_NaturalConversion`：修正前 `[0.1, 0.1, 0.1, 1.0, 0.1]` → 修正后 `[0.1, 0.1, 0.1, 1.0, 0.1]`
- `M2_ResponseMens`：修正前 `[0.01, 0.01, 0.01, 0.01, 0.01]` → 修正后 `[0.01, 0.01, 0.01, 0.01, 0.01]`
- `M2_ResponseWomens`：修正前 `[1.0, 0.1, 1.0, 0.01, 0.1]` → 修正后 `[1.0, 0.01, 1.0, 0.01, 0.1]`
- `M3_LogitInteract_A_conversion`：修正前 `[0.1, 0.1, 0.1, 1.0, 0.1]` → 修正后 `[0.1, 0.1, 0.1, 0.1, 0.1]`
- `M3_LogitInteract_A_visit`：修正前 `[0.1, 0.1, 0.1, 0.1, 0.1]` → 修正后 `[10.0, 0.1, 1.0, 0.1, 0.1]`
- `M3_LogitInteract_B_conversion`：修正前 `[0.01, 0.1, 0.1, 0.1, 0.1]` → 修正后 `[0.01, 0.1, 0.1, 0.1, 0.1]`
- `M3_LogitInteract_B_visit`：修正前 `[0.1, 0.1, 0.1, 0.1, 0.1]` → 修正后 `[0.1, 0.1, 0.1, 0.1, 0.1]`
- `M3_LogitInteract_C_conversion`：修正前 `[0.1, 0.1, 0.1, 0.1, 0.1]` → 修正后 `[0.1, 0.1, 0.1, 0.1, 0.1]`
- `M3_LogitInteract_C_visit`：修正前 `[0.1, 0.1, 0.1, 0.1, 0.1]` → 修正后 `[0.1, 0.1, 0.1, 0.1, 0.1]`
- `M4_RidgeInteract_A_spend`：修正前 `[1000.0, 1000.0, 1000.0, 1000.0, 1000.0]` → 修正后 `[10000.0, 10000.0, 10000.0, 10000.0, 3000.0]`
- `M4_RidgeInteract_B_spend`：修正前 `[1000.0, 1000.0, 1000.0, 1000.0, 1000.0]` → 修正后 `[3000.0, 10000.0, 10000.0, 3000.0, 10000.0]`
- `M4_RidgeInteract_C_spend`：修正前 `[1000.0, 1000.0, 1000.0, 1000.0, 1000.0]` → 修正后 `[3000.0, 3000.0, 3000.0, 3000.0, 3000.0]`

## 6. OOF 增量校准：全局分位数 vs 折内分位数，Top20%−Bottom20% 差异与折间方向

以主要商业目标 Spend（Mens−No E-Mail）为例，同时保留两种分组口径：

| 模型 | 分组口径 | 预测最低20%实际增量 | 预测最高20%实际增量 | Top−Bottom 差 | 95% CI | 折间正向数 |
|---|---|---:|---:|---:|---|---:|
| M4_RidgeInteract_A_spend | global | +0.5239 | +0.3387 | -0.1852 | [-1.2737, +0.9033] | 2.0/5.0 |
| M4_RidgeInteract_A_spend | fold_local | +0.3083 | +0.6397 | +0.3314 | [-0.7827, +1.4456] | 4.0/5.0 |
| M4_RidgeInteract_B_spend | global | +1.1420 | +0.4863 | -0.6558 | [-1.7287, +0.4172] | 2.0/5.0 |
| M4_RidgeInteract_B_spend | fold_local | +1.3487 | +0.3701 | -0.9786 | [-2.0829, +0.1257] | 1.0/5.0 |
| M4_RidgeInteract_C_spend | global | +0.7920 | +0.9454 | +0.1533 | [-1.0076, +1.3143] | 4.0/5.0 |
| M4_RidgeInteract_C_spend | fold_local | +0.7055 | +0.6157 | -0.0898 | [-1.1772, +0.9976] | 3.0/5.0 |

Visit（Mens−No E-Mail）同样保留两种口径：

| 模型 | 分组口径 | 最低20%实际增量 | 最高20%实际增量 | Top−Bottom 差 | 95% CI | 折间正向数 |
|---|---|---:|---:|---:|---|---:|
| M3_LogitInteract_A_visit | global | +0.0857 | +0.0921 | +0.0064 | [-0.0176, +0.0303] | 4.0/5.0 |
| M3_LogitInteract_A_visit | fold_local | +0.0768 | +0.0926 | +0.0158 | [-0.0080, +0.0397] | 5.0/5.0 |
| M3_LogitInteract_B_visit | global | +0.0745 | +0.0853 | +0.0108 | [-0.0133, +0.0348] | 3.0/5.0 |
| M3_LogitInteract_B_visit | fold_local | +0.0756 | +0.0857 | +0.0101 | [-0.0140, +0.0341] | 3.0/5.0 |
| M3_LogitInteract_C_visit | global | +0.0708 | +0.0913 | +0.0204 | [-0.0029, +0.0438] | 3.0/5.0 |
| M3_LogitInteract_C_visit | fold_local | +0.0709 | +0.0929 | +0.0220 | [-0.0013, +0.0453] | 4.0/5.0 |

**结论纪律**：两种分组口径下最高增量组的实际增量均未稳定高于最低组；这不等于模型具有反向排序能力，也不等于特征完全无增量信息。更准确的结论是：**当前线性基础模型在开发集折外评价中，尚未展现出稳定识别高收入增量客群的能力**。

## 7. 进入 Phase 5B 的口径调整

- Phase 5B 所有模型输出统一三动作 `mu_control / mu_mens / mu_womens` 与 `tau_mens / tau_womens / tau_mens_vs_womens`。
- 增量排序评价同时报告全局 OOF 分位数与折内分位数，并附 Top20%−Bottom20% 差值、置信区间与折间方向一致性。
- 事实预测必须对比 M-1 分组均值基准；策略价值必须对比「全部发送男士邮件」这一强基准。
- 修正后主产物已覆盖 `phase5a_oof_predictions.parquet` 等文件；修正前快照独立保留于 `reports/phase5a_before_corrections/`。

