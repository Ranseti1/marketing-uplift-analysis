# Phase 4 分析计划：异质性处理效应分析与营销内容匹配研究

**制定时点**：Phase 3 评审通过后、Phase 4 任何正式计算之前（2026-12-25）
**性质**：基于已完成 EDA 与总体 ATE 的**当前阶段预先制定方案**，不属于原始实验开展前注册的假设；Phase 4 结果明确标注为开发集上的探索性异质性研究。
**可复现入口**：`src/heterogeneity.py`、`sql/04_customer_segments.sql`、`notebooks/04_treatment_heterogeneity.ipynb`

---

## 1. 数据纪律与版本校验

- **严格使用已锁定开发集**：`n = 51,200`，购买事件 `463` 人，访问 `7,521` 人，实验期收入 `$52,702.72`。
- 读取 `data/processed/split_indices.csv` 与 `split_config.json`，**不得重新划分数据**。
- 正式计算前校验：原始 CSV `data/raw/hillstrom.csv` 的 MD5 = `e52712042549a4f069fb38a2de05ebc4`（与 `split_config.json` 一致）；`row_id` 唯一、覆盖 `0..63999`；`segment` 与 `conversion` 列与原始 CSV 逐行一致；开发集 `51,200` 行 / `463` 次购买、测试集 `12,800` 行 / `115` 次购买。
- **禁止读取测试集结果开展探索、特征选择或策略选择**；测试集 12,800 行继续锁定至 Phase 6 最终策略评价。
- Phase 1–3 使用全量 64,000 做数据审计、总体画像与平均处理效应；自 Phase 4 起切换至开发集，避免后续选择偏差。

## 2. 研究问题与优先级

1. **第一优先级（核心）**：营销内容与历史商品偏好的匹配效应——男士邮件相对女士邮件的优势是否随历史偏好改变。
2. **第二优先级**：历史高价值客户是否就是高增量客户——自然购买倾向与营销增量响应是否同向变化。
3. **第三优先级**：`$29.99` 特殊聚集客群（EDA 后产生的研究假设，标注为探索性）的自然购买率与营销唤醒效果。
4. **第四优先级**：购买间隔（Recency）生命周期异质性——近期客户本来就更容易购买，其实际增量是否仍最高。
5. **第五优先级（探索性补充）**：`newbie`、`channel`、`zip_code`，不作为主要策略依据。

## 3. 分群变量设计（全部基于实验前特征）

| 优先级 | 变量 | 定义 |
|---|---|---|
| 主要 | `product_preference` | `Mens Only`(mens=1,womens=0) / `Womens Only`(0,1) / `Both`(1,1)；开发集无 `Neither` |
| 主要 | `history_quintile` | 开发集历史消费五分位 Q1–Q5，采用顺序统计量切点 `50.49 / 115.76 / 211.38 / 382.11`（Python 与 SQL 口径一致）；相同金额保持同组（`right=True`），不强制拆分；保存切点与实际各组规模 |
| 主要 | `recency_band` | `1–3 月` / `4–6 月` / `7–9 月` / `10–12 月` |
| 探索 | `is_29_99` | `history == 29.99` vs `history > 29.99`；用 `round(history, 2) == 29.99` 做可靠金额比较（避免浮点误差），并核对与原始值完全一致 |
| 探索 | `newbie` | `1`=新客 / `0`=老客 |
| 探索 | `channel` | `Web` / `Phone` / `Multichannel` |
| 探索 | `zip_code` | `Surburban` / `Urban` / `Rural`（原始拼写保留，展示层规范为 `Suburban`） |

## 4. 分群样本与事件诊断

对每个分群 × 三个随机实验组分别统计：`n`、访问人数、购买人数、访问率、购买转化率、RPU、ARPPU、历史消费均值与中位数；特别标注小样本（`n < 1,000`）与稀疏购买事件（购买人数 `< 30`），不依据少量事件的点估计制定确定性策略。

## 5. 分群平均处理效应（CATE 描述）

所有分群分别计算 `Mens vs Control`、`Womens vs Control`、`Mens vs Womens` × `visit / conversion / spend`：
- 报告各组样本数与事件数、原始均值、绝对处理效应、相对提升（基线为 0 时不计算）、标准误、单项 95% 置信区间、原始 P 值、多重调整后 P 值与不确定性说明。
- 比例指标：线性概率模型 + HC3 稳健标准误（与第 6 节交互回归口径一致）；RPU：Welch t（与 Phase 3 一致），单项 95% CI。
- 分群内两两比较的多重校正范围：按"每个分群维度 × 3 个结局 × 3 组比较"分别形成检验族，采用 BH-FDR 控制，报告调整后 P 值并明确所属族。

## 6. 直接检验异质性（禁止"一组显著、另一组不显著"推断）

对每个分群维度建立三组随机实验交互项回归（以 `No E-Mail` 为处理参考组）：

```
Y ~ C(segment) * C(subgroup)
```

- `visit` / `conversion`：线性概率模型 + HC3 稳健标准误；`spend`：OLS + HC3 稳健标准误。
- 对每个分群维度开展**全部处理交互项的联合 Wald 检验**，判断处理效应是否因分群而异。
- 补充 Logistic 交互回归作为敏感性分析（转换边际概率差异解释），不作为主口径。
- 明确"交互检验不显著 ≠ 完全没有异质性"，需结合检验功效与区间宽度解释。

## 7. 重点研究：商品内容匹配效应（DID 线性对比）

在 `Mens Only` 与 `Womens Only` 两个客群内分别计算 `D_M = E[Y|T=M,G=M] − E[Y|T=W,G=M]` 与 `D_W = E[Y|T=M,G=W] − E[Y|T=W,G=W]`，直接检验

```
H0: DID = D_M − D_W = 0
```

通过含 `segment × product_preference` 交互项的回归线性对比（`t_test` 线性约束）给出估计量、HC3 稳健标准误、95% CI 与 P 值；三个结局分别报告并做 **Holm 校正**（与第 8 节及实际执行口径一致，见文末勘误记录）。该检验是**随机实验中的交互效应对比**，不涉及时间维度，不称为双重差分政策评估。`Both` 客群单独展示，不强制归类到偏好匹配方向。

## 8. 多重比较控制方案

| 检验族 | 包含内容 | 校正方法 |
|---|---|---|
| **主要检验族（RPU）** | 商品偏好、历史消费五分组、Recency 分组 3 个维度的 RPU 交互项联合 Wald 检验 | **Holm**（FWER=0.05，共 3 项） |
| 主要匹配效应族 | `DID` 在 `visit / conversion / spend` 三个结局上的线性对比 | **Holm**（FWER=0.05，共 3 项） |
| 探索性交互检验族 | 其他指标（Visit/Conversion）的上述 3 个维度联合检验 + 4 个探索性分群（29.99/newbie/channel/zip）× 3 结局的联合检验 | **BH-FDR**（q=0.05） |
| 分群内两两比较族 | 各分群 × 3 比较 × 3 结局，按分群维度分别成族 | **BH-FDR**（q=0.05，分族报告） |

明确区分**阶段重点假设**与**探索性发现**；不以筛选出显著结果作为研究目标。

## 9. 核心图表（统一 PNG 180dpi + SVG，标明样本量与统计单位）

- Fig12 各分群的样本量与购买事件分布
- Fig13 商品偏好 × 邮件内容增量效果矩阵（含 95% CI 不确定性展示）
- Fig14 历史消费分层自然购买率与营销增量对照
- Fig15 购买间隔与营销响应异质性森林图（含区间）
- Fig16 `$29.99` 美元客群专项效果对比
- Fig17 各分群维度交互效应联合检验汇总（标注 Holm / BH-FDR 口径）

热力图与森林图必须展示不确定性，**不得仅依据点估计直接给出最优策略标签**。

## 10. 交付物与纪律

- 文档：`docs/phase4_analysis_plan.md`、`reports/phase4_hte_report.md`
- 代码/SQL/Notebook：`src/heterogeneity.py`、`sql/04_customer_segments.sql`、`notebooks/04_treatment_heterogeneity.ipynb`
- 结果表：`phase4_subgroup_profiles.csv`、`phase4_subgroup_effects.csv`、`phase4_interaction_tests.csv`、`phase4_preference_matching.csv`、`phase4_special_2999.csv`、`phase4_results.json`
- 更新 `README.md` 与分析进度。

**禁止事项**：禁止预设模型结果与用户群体；禁止强行划分个体反事实营销类型；禁止将不显著解释为完全没有异质性；禁止在本阶段开展最终营销策略效果评估、Uplift 建模与 ROI 优化。完成后停止，提交 Phase 4 成果等待评审。

---

## 11. 文档勘误记录（Phase 4.1，保留原文以便追溯）

| 位置 | 原文 | 修订后 | 说明 |
|---|---|---|---|
| 第 7 节 | 「三个结局分别报告并做 BH-FDR 校正」 | 「三个结局分别报告并做 Holm 校正」 | 与第 8 节「主要匹配效应族：3 项 DID 采用 Holm」及实际执行代码一致；不依据显著性结果重新挑选校正方法 |

补充方法落地（Phase 4.1 评审要求）：

- 第 6 节提到的「Logistic 交互回归敏感性分析」已在 `src/heterogeneity.py::module6_logistic_sensitivity()` 落地，针对商品历史偏好与邮件内容匹配，以 g-computation 平均边际概率差 + Delta method HC3 标准误解释，**不直接把 Logit 交互系数解释为概率尺度交互**。
- 第 5 节事件数口径明确：`visit` 用 `visit.sum()`、`conversion` 用 `conversion.sum()`、`RPU` 用 `conversion.sum()`（并断言与 `(spend>0).sum()` 一致）；禁止把 `spend.sum()` 当作购买事件数。
- 第 7 节 DID 线性对比约束明确为 `np.array([0, 0, 0, -1.0])`（即 `D_M − D_W = −β₃`），并加入 `DID == D_M − D_W` 自动断言。
- Q4 专项探索（事后线性对比、Bootstrap、截尾、分组方式稳定性）定义于 `reports/phase4_1_q4_sensitivity.md`，明确为探索性，校正不能完全消除事后选择偏差。
