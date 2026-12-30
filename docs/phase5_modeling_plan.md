# Phase 5A 建模计划：特征工程、交叉验证与基础增量响应模型

**立项依据**：Codex「Hillstrom营销增量分析」对话框 2026-12-25 15:59 对 Phase 4.1 的评审通过意见与 Phase 5A 正式任务书。
**保存时点**：正式建模计算之前（pre-registration），后续不依据测试集表现修改规则。
**数据纪律**：仅使用锁定的开发集 51,200 行（463 次购买、7,521 次访问、$52,702.72 收入）；独立测试集 12,800 行（115 次购买）封存至 Phase 6，不参与任何参数、阈值、特征、超参数或策略效果的计算。

---

## 1. 模型目的与预测定义

回答第三个核心问题：**在发送营销邮件之前，能否依据实验前客户特征，预测不同营销动作带来的条件期望增量？**

三种营销动作（统一编码）：

| T | 营销动作 | 含义 |
|---:|---|---|
| 0 | No E-Mail | 不发送（对照组） |
| 1 | Mens E-Mail | 发送男士商品邮件 |
| 2 | Womens E-Mail | 发送女士商品邮件 |

三个建模目标：`visit`（二分类，辅助）、`conversion`（二分类，辅助）、`spend`（零值集中非负连续，**主要商业目标**）。

对每个用户特征向量 X 估计三个潜在结果的条件均值：

\[
\hat\mu_0(X)=E[Y\mid T=0,X],\quad \hat\mu_M(X)=E[Y\mid T=M,X],\quad \hat\mu_W(X)=E[Y\mid T=W,X]
\]

并导出三个增量：

\[
\hat\tau_M(X)=\hat\mu_M(X)-\hat\mu_0(X),\quad
\hat\tau_W(X)=\hat\mu_W(X)-\hat\mu_0(X),\quad
\hat\tau_{M-W}(X)=\hat\mu_M(X)-\hat\mu_W(X)
\]

所有结果为**具有相似特征客户的条件期望估计**，不得表述为已观测的个体因果效应；不进行个体反事实营销类型硬分型。

---

## 2. 特征版本（Feature Set A / B / C）

### 特征工程红线

禁止进入预测特征矩阵：`visit`、`conversion`、`spend`、实验后购买金额统计、使用结果变量计算的用户分群、用户真实处理效果、`row_id`。`segment` 只能作为处理变量进入因果模型，不能混入普通客户特征。不使用 `history_segment`（与基于 history 的连续/五分位表示重复）。

### Feature Set A：原始基础特征

| 特征 | 处理 |
|---|---|
| `recency` | 标准化（仅训练折拟合均值与标准差） |
| `log_history` | `log1p(history)` 后标准化 |
| `mens`, `womens`, `newbie` | 保留 0/1 二元变量 |
| `channel` | One-Hot（Web / Phone / Multichannel，drop first） |
| `zip_code` | One-Hot（展示层 `Surburban`→`Suburban`，drop first） |

### Feature Set B：业务衍生特征（替换等价重复编码）

在 A 基础上做以下替换与增补：

| 衍生特征 | 构建逻辑 | 说明 |
|---|---|---|
| `is_29_99` | `history == 29.99` | Phase 1.1 发现的特殊聚集客群 |
| `product_preference` | `(mens, womens)` 组合 one-hot：Mens Only / Womens Only / Both | **替代** `mens` + `womens` 原始二元列，避免确定性重复编码 |
| `is_multichannel` | `channel == "Multichannel"` | **替代** `channel` one-hot，避免等价重复 |
| `recency_band` | 训练折 `recency` 四分位点切分的 4 区间 one-hot | 所有切点仅在训练折估计 |
| `history_quintile` | 训练折 `history` 五分位点切分的 5 组 one-hot | 所有切点仅在训练折估计 |
| `log_history_z × recency_z` | 标准化对数历史消费 × 标准化购买间隔 | 价值与活跃度交互 |

B 保留 `newbie`、`zip_code` one-hot、`recency` 标准化与 `log_history` 标准化主效应；不使用 `history_segment`，不重复堆叠 `mens/womens` 与 `product_preference`、`channel` 与 `is_multichannel`。

### Feature Set C：连续非线性特征（样条）

在 A 基础上，用低自由度 B-spline（`SplineTransformer`，`n_knots=5, degree=3, knots="quantile"`）替换 `log_history` 的单一对数变换，描述历史消费与营销响应的平滑非线性；`recency` 使用 `n_knots=4` 的 B-spline。样条结点**仅在训练折拟合**。

**历史消费四种表示对照**：连续线性（M0 `score=history`）、对数（A）、五分位分段（B）、平滑样条（C）——用于回答「非线性历史消费特征是否带来稳定改善」，不因 Q4 在开发集突出而构造「Q4 必发男士邮件」固定规则。

---

## 3. 交叉验证体系与防泄漏

- 独立测试集 12,800 行继续锁定；读取既有 `data/processed/split_indices.csv` 与 `split_config.json`，**禁止重新划分**。
- 开发集内部 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`，分层变量 `segment × conversion`（6 层），保证每折三组购买事件相对均衡；全部模型共享同一外层折划分，保存 `data/processed/dev_fold_indices.csv` 与 `reports/phase5a_fold_summary.csv`。
- 每个模型对每条开发集记录生成唯一折外（OOF）预测：仅在训练折拟合标准化、缺失值处理、分位点、One-Hot、样条结点、正则化参数；外层验证折仅用于预测与评价。
- 需要调参时，**在训练折内部**使用 3 折分层 CV（`StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`，同样按 `segment × conversion` 分层），禁止使用外层验证折选择超参数。
- Phase 4 的分群发现已使用整个开发集，因此 Phase 5A 的 OOF 结果属于**策略开发期证据**，最终泛化能力待 Phase 6 独立样本验证。

---

## 4. 基础模型清单（M0–M4）

| 模型 | 目标 | 设计 | 角色 |
|---|---|---|---|
| **M0** 历史消费排序 | 排序分数 | `score = history`，无需训练 | 传统运营基准（高价值优先） |
| **M1** 自然购买概率 | conversion | 仅用训练折 `No E-Mail` 样本，L2 正则化 Logistic | 验证自然购买倾向 vs 增量排序 |
| **M2** 营销响应概率 | conversion | 训练折 Mens/Womens 样本分别拟合购买概率（两套响应分数） | 传统响应排序基准 |
| **M3** 正则化 Logistic 交互 | visit, conversion | `X + T_M + T_W + X×T_M + X×T_W`，L2；`C ∈ {0.01, 0.1, 1, 10}`（训练折内 3 折 CV 选择） | 低复杂度二元增量响应基准 |
| **M4** Ridge 收入交互 | spend（原始美元） | 与 M3 同结构，Ridge；`alpha ∈ {0.1, 1, 10, 100, 1000}`（训练折内 3 折 CV 选择） | 直接估计美元尺度 RPU 增量 |

- **调参选择指标（预先锁定）**：训练折内 3 折分层 CV 中，M1/M2/M3 以平均 **Log Loss** 最小选 `C`（概率校准优先，同时记录 AP）；M4 以平均 **MSE** 最小选 `alpha`。允许并列时取较小正则强度（较大 C / 较小 alpha）。
- M3、M4 在 Feature Set A/B/C 上分别运行，形成特征版本敏感性对照。
- M3 预测三种处理条件下的概率，通过 `mu_control / mu_mens / mu_womens` 反事实代入得到；不采用 SMOTE，不默认使用 `class_weight="balanced"` 后把输出当真实概率，不以 Accuracy 作为核心指标。
- M4 保留**未截断**原始预测，记录负收入预测比例与范围；非负截断（`max(0, pred)`）仅作为敏感性方案单独报告，不得默默覆盖原始结果。

---

## 5. 评价体系与模型选择规则

### 第一层：事实结果预测（仅用实际接受处理的对应预测值）

- Visit / Conversion：ROC-AUC、Average Precision（PR-AUC）、Log Loss、Brier Score、校准曲线、实际发生率与平均预测概率。
- Spend：MAE、RMSE、平均预测偏差、负收入预测比例与范围。

### 第二层：增量估计合理性

- OOF 平均预测增量 vs 开发集实验均值差（Mens−Control / Womens−Control / Mens−Womens）。
- 各折增量均值与稳定性（标准差、极差）。
- 预测增量分位数分布与正负比例。
- 预测增量分组校准（Visit 十分组；Conversion/Spend 五分组，同时报告实际购买事件数与置信区间）。
- 不同特征版本（A/B/C）与不同非线性历史消费表示的影响。

### 第三层：因果排序与策略评价（Phase 5B / Phase 6）

Uplift Curve、Qini Curve、AUUC、Uplift@K、IPW 与 Doubly Robust 策略价值估计、增量收入及置信区间。多处理情景下分别评估两种邮件相对对照组的增量排序，并为动态内容策略建立统一策略价值评价体系，不把三种动作直接塞进仅支持二元处理的 Uplift 评价函数。

### 模型选择规则（预先锁定）

1. **不得**仅依据事实预测 AUC / AP 选择最终增量模型；事实预测能力 ≠ 增量识别能力。
2. 进入 Phase 5B 的候选筛选标准：① 平均预测增量与实验均值差方向一致、量级合理；② 各折增量均值稳定；③ 概率校准良好（Log Loss / Brier / 校准曲线）；④ 特征版本间结论稳健、非由单一分箱或单一折驱动；⑤ 复杂度与 463 次购买事件的数据规模相匹配。
3. 若 M0/M1 的排序与增量模型高度重合，或增量模型无法稳定超过简单基准，如实记录并保留简单策略候选，不预设复杂模型更优。

---

## 6. Phase 5A.1 基础框架修正（Codex 2026-12-25 16:29 UTC 评审要求）

在完成 Phase 5B 新模型训练前，先修正 5A 的基础框架，修正前后结果独立保留（`reports/phase5a_before_corrections/` vs 更新后的主产物）：

1. **严格嵌套交叉验证**：内层 3 折的每一折仅在**内层训练集**独立 `fit(FeatureBuilder)`，转换内层训练/验证；选参后在**完整外层训练集**重拟合预处理器与模型，再预测外层验证折。严禁在进入内层 CV 前统一拟合外层训练数据预处理器。
2. **扩展 Ridge alpha 网格**：`0.1, 1, 10, 100, 1000, 3000, 10000, 30000, 100000`，保存全部候选参数 CV 误差与边界命中（`phase5a_1_tuning_grid.csv`）。
3. **消除重复编码与统一渠道口径**：A/B/C 统一使用完整 channel one-hot（Web 参考，`channel_Phone` / `channel_Multichannel`），删除 `is_multichannel`；C 移除与样条线性冗余的原始 `recency_z` / `log_history_z`，其余控制变量与 A 完全一致；增加重复列、常量列、数值秩审计（`phase5a_1_feature_audit.csv`）。
4. **单臂模型简化**：M1/M2 只用普通特征矩阵 `X`，不构建常量处理变量与重复交互列。
5. **排序分数持久化**：保存 `reports/phase5a_baseline_rankings.parquet`（`history_score` / `natural_conversion_score` / `mens_response_score` / `womens_response_score`）。
6. **新增 M-1 分组均值基准**：仅用训练折各营销组结果均值预测，比较 Visit/Conversion Log Loss 与 Spend RMSE。
7. **增量校准双口径**：同时保留全局 OOF 分位数与折内独立分位数分组，增加 Top20%−Bottom20% 实际增量差、95% CI 与折间方向一致性（`phase5a_1_calibration_extended.csv`）。

---

## 7. Phase 5B 正式建模计划（建模前预注册）

**核心研究问题**：在有限购买事件（开发集 463 次购买、对照组仅 98 次）和弱预测信号条件下，利用部分正则化、非线性模型、独立处理组模型及两阶段收入模型，能否改善客户营销增量识别能力？个性化内容选择能否超过「统一发送男士邮件」这一强基准？

**数据纪律**：沿用 Phase 5A 锁定的外层五折划分（`data/processed/dev_fold_indices.csv`，seed=42，segment×conversion 分层）；仅开发集 51,200 行参与训练、调参与开发期诊断；独立测试集 12,800 行 / 115 次购买封存至 Phase 6。所有模型输出统一三动作 `mu_control / mu_mens / mu_womens` 与 `tau_mens / tau_womens / tau_mens_vs_womens`。

### 7.1 候选模型（仅四类，暂不增加 Causal Forest 与深度学习）

| 模型 | 形式 | 调参与复杂度控制 |
|---|---|---|
| **M4-P** 部分正则化收入交互 | `Y = β₀ + γ_M T_M + γ_W T_W + f(X) + g_M(X)T_M + g_W(X)T_W + ε`；截距与营销主效应不惩罚，X 与交互项分别 L2 惩罚（缩放等价实现） | 内层 3 折选 `(alpha_base, alpha_int)`，Feature A 为主，另附 C 版非线性对照 |
| **M5** 非线性 S-Learner | `HistGradientBoostingRegressor`（spend）与 `HistGradientBoostingClassifier`（visit/conversion），输入原始客户特征 + `T_M/T_W`，反事实代入求三动作预测 | 浅层树 `max_depth∈{2,3}`、`min_samples_leaf∈{200,500,1000}`、`max_iter∈{50,100,200}`、`learning_rate=0.05`、`l2_regularization=5`；内层 3 折选参；显式检查是否忽略处理变量 |
| **M6** T-Learner | 三组独立建模：`M6-L` L2 Logistic / Ridge（普通 X，扩展网格）；`M6-T` 浅层 HGB 树作补充 | 重点记录对照组仅 98 次购买导致的折间波动与偏差—方差权衡 |
| **M7** Two-Part 收入模型 | 第一阶段 `P(conversion=1\|X,T)` 复用严格嵌套的 M3-A OOF；第二阶段仅用训练折正消费记录：`M7-A` 统一正消费均值、`M7-B` 分处理组均值（向总体均值收缩 m=50）、`M7-C` 低维共享参数 Gamma 回归（log link） | 最终 `mu_t = p_t × A_hat_t(X)` 为原始美元尺度；记录每训练折正消费样本量 |

### 7.2 事实与增量排序评价口径

- 事实预测：分类 ROC-AUC、AP、Log Loss、Brier Score、分箱校准；收入 MAE、RMSE、预测均值偏差、负预测比例；**全部与 M-1 分组均值基准对照**。
- 增量排序（仅二元处理对比 Mens−Control、Womens−Control，严禁将三动作直接输入二元函数）：取 `T ∈ {0, t_hi}` 子样本，按 OOF `tau` 降序排序，前 k 名客户中 `m_t(k)=ȳ_t(k)`、`m_c(k)=ȳ_c(k)`：
  - `Uplift(k) = (m_t(k) − m_c(k)) × k`
  - `Qini(k) = Uplift(k) − ATE_global × k`（随机基准为 0）
  - `AUUC = ∫₀¹ Qini(f) df / N`（单位与结果变量一致，随机基线为 0）
  - 同时报告 Top20%、Top50% 实际增量及 95% CI；全局分位数与折内分位数双口径均保留。

### 7.3 多处理策略价值评价（开发集 OOF 诊断，非独立测试）

随机实验已知分配概率 `e_t(X)=1/3`。对确定性策略 `π(X) ∈ {0,1,2}`：

- `V_IPW(π) = (1/n) Σ I(T_i=π(X_i)) Y_i / e_{T_i}(X_i)`
- `V_DR(π) = (1/n) Σ [ μ̂_{π(X_i)}(X_i) + I(T_i=π(X_i))/e_{T_i}(X_i) · (Y_i − μ̂_{T_i}(X_i)) ]`

DR 结果模型采用交叉拟合（OOF）三动作预测；**所有策略统一采用同一评价模型**（主口径 M4-P，另以 M7-A 作敏感性对照），保证公平。预注册策略：

| 策略 | 规则（评价前固定） |
|---|---|
| P0 | 全部不发送 |
| P1 | 全部发送男士邮件（**强基准**） |
| P2 | 全部发送女士邮件 |
| P3 | 按历史商品偏好：Mens Only→1、Womens Only→2、Both→1（固定规则，不由 OOF 结果挑选） |
| P4 | 按预测营销后购买概率：`argmax(mu_mens_conversion, mu_womens_conversion)`，并列取 1 |
| P5 | 按预测收入增量选邮件内容：`argmax(tau_mens_spend, tau_womens_spend)`，并列取 1 |
| P6 | 三动作动态选择：`argmax(0, tau_mens_spend, tau_womens_spend)` |

报告每种动作分配比例、预期人均收入、相对 P0 增量收入、相对 P1 额外收入、匹配动作有效观测数、匹配动作实际购买事件数、IPW 与 DR 差异；使用同一批客户的配对策略价值差异给出 95% CI。若策略或超参数由 OOF 结果选择，明确可能存在选择乐观偏差。

### 7.4 稳定性诊断

对主要候选模型（M4-P、M5、M6-L、M7-A/C）增加 **3 组随机种子**（42、2024、7）重复外层五折，每组内所有候选模型使用相同折划分；固定主实验选中超参数，仅改变折划分。报告增量预测排序相关性、Top20% 客群重合度、动作推荐一致率、策略价值波动、预测增量分位数校准；**不得筛选表现最好的随机种子作为最终结果**。

**禁止事项**：禁止提前使用独立测试集；禁止实际 ROI 与成本优化；禁止根据开发集结果宣布最终最优营销方案；所有未达预期的结果必须保留并如实解释。完成 Phase 5B 后停止并提交独立评审。

---

## 7. 数据与结果交付清单

`docs/phase5_modeling_plan.md`、`docs/decision_log.md`、`notebooks/05A_baseline_modeling.ipynb`、`src/features.py`、`src/cross_validation.py`、`src/baseline_models.py`、`src/build_phase5a_notebook.py`、`reports/phase5a_modeling_report.md` 及配套 CSV/JSON/parquet、`data/processed/dev_fold_indices.csv`、`tests/test_baseline_modeling.py`、Fig18–Fig23、README 更新。

**完成 Phase 5A 后停止，提交独立评审，不提前解锁测试集。**

---

## 8. 阶段执行记录

- **Phase 5A**（2026-12-25）：完成框架与 M0–M4，提交 Codex 独立评审，获「有条件通过」。
- **Phase 5A.1**（2026-12-25）：按评审完成 7 项框架修正，独立保留修正前快照 `reports/phase5a_before_corrections/`，输出 `reports/phase5a_1_corrections.md` 与修正前后对照；M-1 基准与 Codex 独立复核完全一致（Visit Log Loss 0.413353、Conversion Log Loss 0.051120、Spend RMSE 14.753473）。
- **Phase 5B**（本节预注册，执行中）：M4-P / M5 / M6 / M7 + 增量排序 + IPW/DR 策略价值 + 3 种子稳定性诊断。
