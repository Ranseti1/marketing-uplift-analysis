# 项目分析计划（统一 8 阶段路线）

**项目**：Hillstrom 营销增量分析 / Marketing Incrementality Analysis & Customer Targeting Optimization
**目标岗位**：数据分析 / 商业分析 / 增长策略 / 营销科学
**最终交付**：GitHub 仓库 + 10–12 页商业分析报告 + 交互式营销策略模拟器 + 简历条目

> 阶段编号统一说明：早期规划为 9 阶段，落地时将「业务理解 + 指标定义」前置为 `docs/` 文档，整体统一为以下 **8 个阶段**，所有文档、notebook 与报告均以本表为准。Phase 1.1 为 Phase 1 评审补充，不单独占阶段编号。

## 一、业务问题

1. **Q1** 营销邮件到底有没有用？访问率、购买转化率、人均消费的提升是否显著且有商业价值？
2. **Q2** 男士邮件与女士邮件哪种更有效？差异是否显著？
3. **Q3** 不同用户的反应是否一致？是否存在负向响应人群（Sleeping Dogs）？
4. **Q4** 如何找到真正值得营销的人？（高购买概率 ≠ 高营销价值）
5. **Q5** 预算有限时怎么花？只触达 10%/20%/50% 时选谁，成本变化时最佳触达比例如何变？

## 二、分析假设

| 编号 | 假设 | 检验阶段 |
|---|---|---|
| H1 | 任一邮件相对不发邮件能提升访问率 | Phase 3 |
| H2 | 任一邮件相对不发邮件能提升购买转化率与 RPU | Phase 3 |
| H3 | 男士邮件与女士邮件效果存在显著差异 | Phase 3 |
| H4 | 效果在不同生命周期、消费水平、商品偏好人群间存在异质性 | Phase 4 |
| H5 | Uplift 模型筛选出的高增量人群优于高购买概率人群与历史消费排序 | Phase 5–6 |
| H6 | 在给定成本与毛利率下存在最优触达比例，使增量利润最大 | Phase 7 |

> 假设只用于指导分析，不预设结论；若数据不支持，如实报告。

## 三、阶段路线与准入闸门

| 阶段 | 内容 | 交付物 | 状态 |
|---|---|---|---|
| **Phase 1** | 数据审计与实验设计：下载校验、十项质量检查、SRM、SMD、MDE | `01_data_audit.ipynb`、`data_audit_report.md`、SQL、图表 | ✅ 通过 |
| **Phase 1.1** | 补充审计：29.99 美元专项诊断、机械去重敏感性、异方差正态近似下数值求解 MDE（0.05/3 与 0.05/9）、锁定 80/20 分层测试集 | `phase1_duplicate_deep_dive.md`、`phase1_1_supplement.py`、`split_indices.csv` | ✅ 已完成 |
| **Phase 2** | 探索性数据分析 EDA：7 大模块（历史消费价值、R-M 生命周期、商品偏好、渠道地域、行为漏斗、结果分布、CUPED 预评估） | `02_exploratory_analysis.ipynb`、`eda.py`、6 组图表、`phase2_eda_report.md` | ✅ 评审通过 |
| **Phase 3** | A/B 实验效果评估：3 比较 × 3 指标 9 项 Holm 校正、Bootstrap、CUPED 与高额消费敏感性、RPU 驱动拆解 | `03_experiment_analysis.ipynb`、`experiment.py`、Fig7–Fig11、`phase3_experiment_report.md` | 🔄 执行中 |
| **Phase 4** | 异质性处理效应 HTE：分群 CATE、交互项回归、组间差异直接检验 | `04_treatment_heterogeneity.ipynb`、策略矩阵 | ⏳ |
| **Phase 5** | Uplift 模型构建：S/T/X-Learner、Causal Forest；四类人群划分 | `05_uplift_modeling.ipynb`、训练脚本、参数记录 | ⏳ |
| **Phase 6** | 营销策略评估：5 种策略 × 多触达比例，Uplift/Qini 曲线、AUUC、Uplift@K | `06_policy_evaluation.ipynb`、策略对比图 | ⏳ |
| **Phase 7** | 预算优化与 ROI 分析：成本/毛利率情景、最优触达比例、盈亏平衡、下轮实验设计 | `07_budget_optimization.ipynb`、ROI 情景表 | ⏳ |
| **Phase 8** | 项目交付与作品集展示：仓库整理、10–12 页报告、HTML 策略模拟器、简历条目 | `reports/`、`assets/simulator.html` | ⏳ |

## 四、两条分析路线（数据与验证隔离）

```text
                 Hillstrom 全量数据 (64,000)
                      │                  │
      总体实验效果分析 │                  │ 策略建模与评估
      使用全量 64,000  │                  │ 80% 开发集 (51,200) / 20% 独立测试集 (12,800)
      ATE / CI / CUPED │                  │ 开发集内交叉验证；测试集仅最终评估
```

- 分层变量：`segment × conversion`，固定 `random_state=42`，稳定行索引 `row_id=0..63999`。
- 划分索引保存于 `data/processed/split_indices.csv`，版本与配置见 `data/processed/split_config.json`。
- 测试集**不得**用于特征选择、调参或策略选择；全量数据仅用于总体 ATE 与总体描述。

## 五、方法纪律

1. **先写方案再看结果**：`docs/metric_definition.md` 与本文档在分析前定稿。
2. **结果必须真实运行**：禁止模拟数据、禁止硬编码预设结论、禁止为美观删除极端值。
3. **防止数据泄漏**：`visit / conversion / spend` 绝不做处理前特征；测试集固定且只用于最终评估。
4. **不夸大结论**：SRM/SMD 仅作诊断证据；描述性相关不等于因果；若 Uplift 策略未稳定优于历史消费排序，必须如实报告。
5. **阶段闸门**：每一阶段评审通过后再进入下一阶段，禁止提前进入 Uplift 与 ROI。
