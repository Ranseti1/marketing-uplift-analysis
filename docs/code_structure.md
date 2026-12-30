# 研究代码目录导览

`src/` 共 45 个脚本，按研究阶段逐步积累而成。为保持 Notebooks、84 项测试与现有相对导入路径完全可用，**本轮不做物理搬迁**，而是提供职责索引与唯一主运行路径，降低招聘方的阅读成本。

## 主运行路径（从原始数据到成品报告）

按 [README.md](../README.md)「如何复现」一节的顺序执行即可，核心链路为：

```text
load_data / audit / phase1_1_supplement   → 数据加载、质量审计与开发/保留集划分
eda / experiment / heterogeneity          → 探索性分析、随机实验 ATE、异质性
cross_validation / baseline_models / uplift_models / two_part_model / run_phase5b
                                          → 交叉验证与增量/两阶段模型
phase6_refit / phase6_predict / phase6_validation
                                          → 保留集重训、冻结预测与策略评估
profit_analysis / budget_marginal_analysis→ 利润与预算边际分析
build_final_metrics_registry              → 汇总最终指标登记表
build_portfolio_figures / build_budget_scenario_figure
build_executive_summary / build_decision_report / convert_pptx_to_pdf
                                          → 图表、一页摘要与 10 页决策报告
```

核心业务数字的唯一来源是 `reports/final_metrics_registry.csv` 与冻结结果表；`src/build_executive_summary.py`、`src/build_decision_report.py`、`src/build_budget_scenario_figure.py` 均从登记表读取。

## 按职责分类的脚本索引

### 1. 数据加载与质量审计

| 脚本 | 职责 |
|---|---|
| `src/load_data.py` | 读取 Hillstrom 原始数据并生成统一输入 |
| `src/audit.py` | 数据质量与随机分组平衡性审计 |
| `src/phase1_1_supplement.py` | 生成开发集 / 保留集分层划分索引 |

### 2. 探索分析、随机实验与异质性

| 脚本 | 职责 |
|---|---|
| `src/eda.py` | 描述性统计与探索性分析 |
| `src/experiment.py` | 随机实验 ATE、DID 与信度区间 |
| `src/heterogeneity.py` | 按历史商品偏好等维度的处理异质性 |
| `src/policy_diagnostics.py` | 策略诊断与分组对比 |

### 3. 建模、验证与冻结预测

| 脚本 | 职责 |
|---|---|
| `src/features.py` | 特征构造与编码 |
| `src/cross_validation.py` | 交叉验证框架 |
| `src/baseline_models.py` | 历史消费、最近购买等基线排序 |
| `src/phase5a_1_corrections.py` | 建模阶段 A 修正记录 |
| `src/uplift_models.py` | 增量模型（Uplift Modeling） |
| `src/two_part_model.py` | 两阶段收入模型 |
| `src/run_phase5b.py` | 建模阶段 B 统一执行入口 |
| `src/stability.py` | 跨种子预测稳定性评估 |
| `src/phase6_refit.py` | 保留集重训与冻结预测生成 |
| `src/phase6_predict.py` | 冻结预测应用 |
| `src/phase6_validation.py` | 保留样本策略比较与 Holm 校正 |

### 4. 策略评估与利润 / 预算

| 脚本 | 职责 |
|---|---|
| `src/policy_evaluation.py` | 策略收益的离线双重稳健估计 |
| `src/profit_analysis.py` | 贡献利润情景测算 |
| `src/budget_marginal_analysis.py` | 预算边际收益与发送量分析 |

### 5. 指标登记与一致性校验

| 脚本 | 职责 |
|---|---|
| `src/build_final_metrics_registry.py` | 生成 `reports/final_metrics_registry.csv` |
| `src/phase8a_1_metric_validation.py` | 指标登记表与结果表一致性校验 |
| `src/phase8a_content_audit.py` | 交付物内容审计 |

### 6. 报告与作品集构建

| 脚本 | 职责 |
|---|---|
| `src/portfolio_definitions.py` | 作品集报告共用配色、文本与表格定义 |
| `src/build_portfolio_figures.py` | 作品集核心图（Fig1–Fig3 等） |
| `src/build_budget_scenario_figure.py` | 预算档位情景图 `fig04_budget_scenarios.png` |
| `src/report_fonts.py` | 跨平台中文字体检测与环境变量覆盖 |
| `src/build_executive_summary.py` | 一页管理层摘要 PDF + Markdown |
| `src/build_decision_report.py` | 10 页商业决策报告 PPTX |
| `src/convert_pptx_to_pdf.py` | Windows 可选：PPTX → PDF 转换 |

### 7. Notebook 生成与阶段性图表 / 修正记录

以下脚本用于生成 `notebooks/` 中 8 个已执行 Notebook，或记录研究过程中的阶段性图表与修正，**不是主运行路径的必需步骤**：

`src/build_notebook.py`、`src/build_eda_notebook.py`、`src/build_experiment_notebook.py`、`src/build_heterogeneity_notebook.py`、`src/build_phase5a_notebook.py`、`src/build_phase5b_notebook.py`、`src/build_phase6_notebook.py`、`src/build_phase7_notebook.py`、`src/phase5b_1_figures.py`、`src/phase5b_figures.py`、`src/phase6_1_report.py`、`src/phase6_figures.py`、`src/phase7_1_audit.py`、`src/phase7_figures.py`。

## 阅读建议

- **只想看结论**：直接打开 `portfolio/executive_summary.pdf` 与 `portfolio/marketing_decision_report.pdf`。
- **复核指标来源**：从 `reports/final_metrics_registry.csv` 的 `source_file` 列追溯到对应阶段结果表，再按上表定位脚本。
- **运行测试**：公开快速验证 `pytest -m "unit or portfolio"`；完整 84 项需先按 README 完成全部研究复现。
