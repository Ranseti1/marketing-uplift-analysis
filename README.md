# Hillstrom｜营销预算有限，应该把邮件发给谁？

**如果营销预算只够触达 20% 的客户，复杂的机器学习模型能比一条简单的消费排序规则带来更多收入吗？**

基于 Kevin Hillstrom / MineThatData 的 64,000 名客户随机营销实验，本项目比较了 7 种客户选择策略，并在 12,800 名独立保留样本上评估不同策略的增量收入和潜在利润。

结果发现，按历史消费金额选择客户，相较于同预算随机触达，离线估计人均收入增加约 **+$0.403**（精确值 +$0.4025，95% CI [+$0.108, +$0.697]，Holm p=0.0447）。三个增量模型驱动的策略均未超越这一简单规则。

**+$0.403 的业务含义**：该数字是每名**候选客户**的平均收入差估计，分母为 12,800 名候选客户（不是仅 2,560 名收件人）；对应样本总收入差点约 **+$5,153**，按 2,560 次触达折算约 **+$2,013/千次触达**。三者均为相对同预算随机触达的离线估计，不能表述为实际创造了 5,153 美元收入。

这一结果为营销团队提供了一个低成本、易解释、值得优先开展线上验证的方案。

`A/B Testing` `Causal Inference` `Uplift Modeling` `Policy Evaluation`

[一页决策摘要（PDF）](portfolio/executive_summary.pdf) · [完整商业报告（PDF）](portfolio/marketing_decision_report.pdf) · [商业案例长文](portfolio/business_case_study.md) · [English](README.en.md)

![20% 预算下七种策略对比](assets/portfolio/fig03_budget_comparison.png)

*固定发送 2,560 封；误差线为逐项配对 DR 95% 区间（非绝对收入区间）。Holm 校正用于六项次要比较；B4-C 相对 B1 的负收益属于另一组主比较。*

---

## 01 邮件营销真的有效吗？

利用 64,000 名客户的随机三组实验，区分自然购买与营销带来的新增收入（全量随机实验，9 项 Holm 校正）：

| 营销策略 | 相对不发送邮件的人均收入增量 | 95% CI | Holm p |
|---|---:|---:|---:|
| 不发送邮件 | 基准组 | — | — |
| 男士商品邮件 | **+$0.770** | [+$0.485, +$1.055] | 5.82e-07 |
| 女士商品邮件 | **+$0.424** | [+$0.169, +$0.680] | 0.00226 |

收入增长主要来自购买转化率提高（男士邮件 +0.681pp），而非客单价提升。

![邮件营销平均效应与置信区间](assets/portfolio/fig02_average_effect.png)

## 02 哪些客户最值得触达？

> 一个本来就会购买商品的客户，即使收到邮件后完成购买，也未必为营销活动贡献了新增收入。

因此，项目在 51,200 人开发集上分别构建三类客户选择策略，并在 12,800 人独立保留集（仅 115 次购买）上一次性冻结评价：按自然购买倾向排序（B2）、按男士邮件后购买概率排序（B3）、按历史消费金额排序（B1），以及基于 Uplift Modeling 的三种个性化增量策略（B4-A/B/C）。其中 B4-A 采用部分正则化收入增量模型，B4-B 为 Two-Part 两阶段收入增量模型，B4-C 为分臂线性 T-Learner。

Uplift Modeling 的价值在于直接估计「触达与否」带来的个体增量，而不是预测「会不会买」；但在本数据的样本量与噪声水平下，预测稳定性并不等于真实个体增量准确率。

## 03 复杂模型值得投入吗？

在 20% 预算（固定发送 2,560 封）的独立保留样本比较中：

- **历史消费金额排序（B1）**相对同预算随机触达（B0）的配对 DR 人均收入差为 **+$0.4025**（95% CI [+$0.108, +$0.697]，Holm p=0.0447），属于相对随机策略的次要比较。
- **三个增量模型策略（B4-A/B/C）相对 B0 的估计均低于 B1**，且其 95% CI 均跨零；其中 B4-C 相对 B1 显著更差 −$0.5340（Holm p=0.0080）。
- 保留样本仅包含 **115 次购买**，所有策略差异的置信区间较宽，估计仍有较大不确定性。

**不同预算档位（探索性比较，非事前选优）**：历史消费排序相对同预算随机触达的人均收入差在 10% / 20% / 30% / 50% 预算下分别为 **+$0.215 / +$0.403 / +$0.453 / +$0.316**；对应每新增一封邮件的边际收入差点由 **+$2.62** 降至 **+$2.35、+$0.98、−$0.22**，30% 以后边际收益点估计转负且区间跨零。分臂线性增量模型在四个档位均低于历史消费排序（−$0.247 / −$0.534 / −$0.660 / −$0.404）。详见 [预算情景图](assets/portfolio/fig04_budget_scenarios.png)。

**决策建议：** 优先验证历史消费金额排序，并将其作为后续增量模型必须超越的业务基准。现有结果仅说明「在本样本与冻结模型范围内未显示增量模型优于该规则」，不能扩大解释为复杂模型普遍无效。

## 04 减少 80% 的邮件发送量，能保持原有收入吗？

在 12,800 人的保留样本中，20% 预算策略只需向 2,560 人发送邮件，相较全量发送减少 **10,240 封**（80%）。

在商品毛利率 40%、单封成本 $0.05 的**情景假设**下（非 Hillstrom 企业真实经营参数），B1 预计人均增量贡献利润 $0.1887，全量男士邮件（P1）为 $0.1385，差值 +$0.0502，但渐近 95% CI [−$0.1802, +$0.2806] 跨零；B1 相对 P1 的收入差 Bootstrap 95% CI 同样跨零，**现有证据尚不足以证明收入非劣或等效**。按当前收益点估计，新增复杂模型可承担的非负额外固定投入为 $0，即暂不足以覆盖额外模型维护成本。

## 05 下一轮实验设计

下一步不是继续寻找更好的排序模型，而是在足够统计功效下确认「低触达」能否替代「全量发送」：

- **随机化与资格冻结**：以企业真实 `customer_id` 分层随机化，仅用实验前变量分层，在新人群与实验前历史窗口按冻结的 B1 规则重新计算名单，不沿用旧名单或旧排序分数。
- **主要估计量**：以平行组 ITT 人均增量贡献利润差为主，DR / 回归调整仅作精度提升与稳健性分析；样本量按各臂独立方差与业务确认的最小有意义利润差规划。
- **事前锁定口径**：由业务与财务共同签署单封边际成本 `c`、商品毛利率 `g` 与非劣性界值，并登记单侧 α=0.025 对应的 97.5% 置信下限；不得在看到结果后调整界值。
- **护栏指标**：退订率、投诉/举报率、打开率、长期复购率与客户生命周期价值需在下一轮埋点采集，并预设安全停止或缩量规则。详见 [下一轮实验提案](docs/next_experiment_proposal.md)。

## 数据质量与研究局限

- **样本与平衡**：64,000 条记录中有 7,634 条属于完全重复组（11.93%）；因缺少客户唯一标识，主分析保留完整样本并报告去重敏感性（若每组只留一条会删除 6,562 条，整体转化率相对虚增 11.42%）。三组样本比例检验 p=0.9037，54 项平衡检查的最大绝对标准化差异为 0.0169。
- **推断边界**：+$0.770 / +$0.424 来自全量随机实验；+$0.4025 来自 12,800 人保留样本上的离线配对 DR 策略比较（次要比较），并非新平行组实验的因果结论；收入等效与利润显著提升均未证明。
- **成本与利润**：毛利率 40%、单封成本 $0.05 为情景假设；数据集不含退订、投诉、真实邮件成本、毛利率与长期客户价值，不能据此核算企业实际 ROI。
- **复现范围**：公开仓库可独立运行快速验证测试；从零重建全部 84 项研究测试尚未在公开版独立验证，详见下方复现说明。

<details>
<summary>统计方法与稳健性检验</summary>

- **全量 ATE**：Welch t 检验估计人均收入（RPU）增量，9 项比较经 Holm 校正；转化率与访问率分别报告，并用 CUPED 与高消费人群做敏感性分析（见 `reports/phase3_experiment_report.md`、`reports/phase3_cuped_results.csv`）。
- **异质性与建模**：按历史消费、最近购买时间、商品偏好与渠道等维度检验处理异质性；开发集 51,200 条用于基线模型（自然购买概率、男士邮件后购买概率）、部分正则化收入增量模型、Two-Part 两阶段模型与分臂线性 T-Learner 的训练和折内筛选。
- **策略评价**：保留测试集 12,800 人（115 次购买）冻结评价，主评价模型为 M4-P_A_spend，采用配对 DR 策略差异与 5,000 次分层 Bootstrap；B1 相对 B0 的 Bootstrap 95% CI 为 [+$0.1314, +$0.7001]，B1 相对 P1 的收入差为 +$0.0256（Bootstrap 95% CI [−$0.4253, +$0.4902]）。跨种子预测稳定性（`tau_pearson_mean`）与真实个体增量准确率严格区分。
- **边际收益与盈亏平衡**：沿历史消费排序计算扩张边际收入，20%→30% 为 $0.9794/封、30%→50% 为 −$0.2167/封、50%→100% 为 −$0.1603/封（并非严格单调，高覆盖率区间不确定性较大）；P1 单封盈亏平衡成本 $0.1885（渐近 95% CI [−$0.0789, +$0.4559]，区间跨零）。

</details>

<details>
<summary>技术验证、测试与依赖说明</summary>

快速验证命令（无需原始数据、SQLite 或大型预测文件）：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -m "unit or portfolio"
```

GitHub Actions（`.github/workflows/ci.yml`）在每次 push / PR 上自动执行 `pytest -m "unit or portfolio"`。

测试按职责分层：基础单元测试 21 项、公开成果一致性测试 24 项，合计 **45 项推荐快速测试**；完整研究复现测试共 84 项，需先完成下方完整复现路径。已在 Windows + Python 3.12 环境验证 `pytest -m "unit or portfolio"` → **45 passed, 39 deselected**；全量 84 项在原完整研究仓库中通过，公开版尚未独立验证从零重建全部 84 项。测试输出均进入临时目录，不覆盖正式研究结果。

依赖按实际导入扫描分为三层：

- `requirements.txt`：pandas、numpy、scipy、matplotlib、seaborn、statsmodels、scikit-learn、pyarrow、joblib、ipython、nbformat、nbclient、ipykernel。
- `requirements-dev.txt`：追加 pytest、pymupdf、python-pptx、pillow、reportlab。
- `requirements-portfolio.txt`：追加 `pywin32; sys_platform == "win32"`。`src/convert_pptx_to_pdf.py` 是可选的 Windows 专属 PowerPoint 转 PDF 辅助脚本，不参与核心分析与测试；PDF 成品已随仓库提供，Linux / macOS 用户无需运行。

</details>

<details>
<summary>关键文档与结果表索引</summary>

- [最终指标登记表](reports/final_metrics_registry.csv)（所有公开数字的唯一登记与溯源） · [数据字典](docs/data_dictionary.md) · [指标定义](docs/metric_definition.md) · [分析计划](docs/analysis_plan.md)
- [决策日志](docs/decision_log.md) · [Phase 6 验证方案](docs/phase6_validation_plan.md) · [Phase 7 利润方案](docs/phase7_profit_plan.md) · [建模与分析中的关键问题及修正](docs/methodological_lessons.md)
- [A/B 实验主报告](reports/phase3_experiment_report.md) · [保留测试集验证报告](reports/phase6_validation_report.md) · [利润与预算报告](reports/phase7_profit_report.md)

</details>

---

## 如何复现

建议在副本中运行，部分脚本会重写报告。快速验证（45 项）见上方「技术验证」折叠区；以下为完整研究复现步骤，推荐 Python 3.12：

```bash
pip install -r requirements-portfolio.txt   # 核心 + 测试/文档依赖；pywin32 仅在 Windows 安装

# 1. 下载并校验官方数据（MD5: a68a81291f53a14f4e29002629803ba3），解压并写入 SQLite
python src/load_data.py
python src/audit.py
python src/phase1_1_supplement.py           # 生成开发/测试分层划分

# 2. 按阶段依次执行（或直接查看 notebooks/ 下 8 个已执行、含输出的 Notebook）
python src/eda.py                           # Phase 2 探索性分析
python src/experiment.py                    # Phase 3 随机实验与 ATE
python src/heterogeneity.py                 # Phase 4 处理异质性
python src/cross_validation.py              # Phase 5A 交叉验证
python src/baseline_models.py
python src/phase5a_1_corrections.py
python src/uplift_models.py                 # Phase 5B 增量建模
python src/two_part_model.py
python src/run_phase5b.py
python src/phase6_refit.py                  # Phase 6 保留集重训与冻结预测
python src/phase6_predict.py
python src/phase6_validation.py
python src/profit_analysis.py               # Phase 7 利润与预算分析
python src/budget_marginal_analysis.py
python src/build_final_metrics_registry.py  # Phase 8 汇总指标与作品集交付物
python src/build_portfolio_figures.py
python src/build_budget_scenario_figure.py  # 预算档位情景图（读取冻结结果表）
python src/build_executive_summary.py       # 需中文字体；跨平台自动检测，可用 HILLSTROM_FONT_REGULAR / HILLSTROM_FONT_BOLD 指定
python src/build_decision_report.py

# 3. 完整复现后运行全部 84 项测试
python -m pytest -m "unit or portfolio or integration"
```

> 数据划分索引在本地生成；历史冻结文件校验依赖原始文件字节，跨环境重建可能产生不同的序列化结果。

## 目录结构

```text
├── portfolio/            一页摘要、10 页报告 PDF/PPTX、商业案例长文
├── assets/               Fig1–Fig47 + 6 张作品集图（PNG 180dpi + SVG）
├── notebooks/            8 个已执行、含真实输出与内嵌图的 Notebook
├── reports/              各阶段报告、汇总 CSV/JSON 与最终指标登记表
├── src/                  分析与报告脚本（职责分类与主运行路径见 docs/code_structure.md）
├── tests/                84 项分层测试（pytest.ini 标记）
├── sql/                  6 份数据质量与分析 SQL
├── docs/                 数据字典、指标定义、分析计划、决策日志、方法教训、代码目录导览
├── data/                 仅含划分配置
├── requirements*.txt     核心 / 测试 / 完整文档构建三层依赖
└── LICENSE               MIT（原创分析、建模与测试代码）
```

## 数据来源与许可

- Hillstrom 数据集来自 [scikit-uplift 官方发布](https://github.com/maks-sh/scikit-uplift-data/releases/tag/hillstrom-v1)，原始挑战见 [MineThatData 说明](https://blog.minethatdata.com/2008/03/)。按原始数据许可处理，本仓库不直接再分发原始客户数据、SQLite 数据库或逐客户预测/策略动作文件。
- 公开文件清单与排除原因见 [公开文件清单](docs/public_file_manifest.md)，数据再分发核查见 [数据许可说明](docs/data_license_notes.md)。
- © 2026 Ranseti1。[MIT 许可](LICENSE)仅覆盖原创分析、建模和测试代码，第三方数据及作品集图文除外。
