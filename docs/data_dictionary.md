# 数据字典（Hillstrom Email Marketing Dataset）

## 1. 来源与版本

| 项目 | 内容 |
|---|---|
| 原始挑战 | Kevin Hillstrom, MineThatData E-Mail Analytics And Data Mining Challenge（2008） |
| 原始链接 | https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html |
| 分发版本 | scikit-uplift `hillstrom-v1` / `hillstorm_no_indices.csv.gz` |
| 下载链接 | https://github.com/maks-sh/scikit-uplift-data/releases/download/hillstrom-v1/hillstorm_no_indices.csv.gz |
| 压缩文件 MD5 | `a68a81291f53a14f4e29002629803ba3`（已校验一致） |
| 解压文件 | `data/raw/hillstrom.csv`（64,000 行 × 12 列） |
| SQLite 表 | `data/processed/hillstrom.db` → `hillstrom` |

**实验设计**：64,000 名过去 12 个月内有过购买行为的客户，按 1:1:1 随机分配至三组，邮件投放后追踪两周行为。

## 2. 字段说明

### 2.1 实验前客户特征（可用于建模 / 平衡性检验）

| 字段 | 类型 | 角色 | 含义 | 取值范围 / 实测 |
|---|---|---|---|---|
| `recency` | int | 协变量 | 距离上一次购买月数 | 1–12；mean 5.76，median 6 |
| `history_segment` | str | 协变量 | 过去一年消费金额分档 | 7 档：`1) $0 - $100` … `7) $1,000 +` |
| `history` | float | 协变量 | 过去一年实际消费金额（美元） | 29.99–3345.93；mean 242.09，median 158.11，p95 747.26 |
| `mens` | int | 协变量 | 过去一年是否买过男士商品 | {0,1}；**不是性别** |
| `womens` | int | 协变量 | 过去一年是否买过女士商品 | {0,1}；**不是性别** |
| `zip_code` | str | 协变量 | 地区类型 | `Rural` / `Surburban`（原数据拼写）/ `Urban` |
| `newbie` | int | 协变量 | 是否过去 12 个月新客 | {0,1} |
| `channel` | str | 协变量 | 过去一年购买渠道 | `Web` / `Phone` / `Multichannel` |

> `history` 与 `history_segment` 表达同一信息（连续 vs 分档），建模时择一或明确处理共线性；`zip_code` 的 `Surburban` 是原始数据拼写，**raw 字段保留原值**以免影响可复现性，所有展示图表与报告统一规范为 `Suburban`。
> `history=29.99` 是最小消费金额，共 7,947 人（12.42%），几乎集中了全部完全重复记录（99.16%），详见 `reports/phase1_duplicate_deep_dive.md`。

### 2.2 处理变量（随机分组）

| 字段 | 类型 | 含义 | 取值与实测数量 |
|---|---|---|---|
| `segment` | str | 客户收到的营销邮件类型 | `No E-Mail` 21,306；`Mens E-Mail` 21,307；`Womens E-Mail` 21,387 |

### 2.3 实验后结果变量（严禁作为建模特征）

| 字段 | 类型 | 含义 | 实测 |
|---|---|---|---|
| `visit` | int | 邮件后两周内是否访问网站 | {0,1}；整体约 14.7% |
| `conversion` | int | 邮件后两周内是否发生购买 | {0,1}；整体约 0.9% |
| `spend` | float | 邮件后两周内实际消费金额（美元） | 0–499；98%+ 为 0，mean 1.05，std 15.04 |

## 3. 重要口径与限制

1. **无唯一客户 ID**：无法按客户去重或追踪跨设备行为；12 列完全相同的行有 6,562 条额外重复（涉及 11.93% 行），经诊断保留全量，详见 `reports/data_audit_report.md`。
2. **无真实成本与毛利**：`spend` 是销售额而非利润；后续 ROI 必须显式声明单次触达成本与毛利率假设，并做情景敏感性分析。
3. **结果变量是实验后变量**：`visit / conversion / spend` 只用于评估与结果建模，绝不进入协变量平衡性检验或处理前特征集。
4. **样本量约束**：每组约 2.13 万人，转化率仅约 0.9%，购买用户仅数百人，CATE 与复杂 Uplift 模型存在高方差风险。
5. **时间信息有限**：`recency` 是月粒度，无邮件打开/点击、无具体时间戳，无法做时序漏斗或衰减分析。
