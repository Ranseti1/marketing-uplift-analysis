"""Generate and execute notebooks/01_data_audit.ipynb so committed outputs are real."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "01_data_audit.ipynb"
KERNEL_DIR = ROOT / ".jupyter_kernels" / "kernels" / "py312"

KERNEL_DIR.mkdir(parents=True, exist_ok=True)
(KERNEL_DIR / "kernel.json").write_text(
    json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python 3 (Project)",
        "language": "python",
    }, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
os.environ["JUPYTER_PATH"] = str(ROOT / ".jupyter_kernels")

import nbformat as nbf
from nbclient import NotebookClient


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    cells = [
        md("""
# 01 数据审计与实验设计诊断（Phase 1）

**项目**：Hillstrom 营销增量分析（Marketing Incrementality Analysis & Customer Targeting Optimization）

**本阶段目标**：确认数据真实性、随机化有效性与实验前协变量平衡性，为 Phase 4 的 A/B 效果评估建立可信基准。

**范围约束**：本 notebook **不做** Uplift 建模、ATE 显著性检验、ROI 测算或触达策略；这些留待通过 Phase 1 评审后开展。

**数据来源**：scikit-uplift 官方发布的 MineThatData / Kevin Hillstrom E-Mail Analytics Challenge 数据集
- 发布页：https://github.com/maks-sh/scikit-uplift-data/releases/tag/hillstrom-v1
- 原始挑战：https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html
- 64,000 名过去 12 个月有购买记录的客户，1:1:1 随机分为 No E-Mail / Mens E-Mail / Womens E-Mail，追踪两周。
"""),
        code("""
%matplotlib inline
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.path.insert(0, str(Path.cwd().parent / 'src'))
from load_data import RAW_CSV, DB_PATH, load_csv, load_sqlite
from audit import GROUPS, PRE_FEATURES, expand_features, smd

sns.set_theme(style='whitegrid', palette='deep')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans SC', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False
pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 140)

df = load_csv()
print('数据形状:', df.shape)


"""),
        md("""
## 1. 字段结构与十项质量检查

| 检查项 | 方法 | 判据 |
|---|---|---|
| 01 规模与结构 | 行数、列数、dtype | 64,000 × 12 |
| 02 缺失值 | 逐列 non-null | 0 |
| 03 重复行 | 全字段重复 + 重复率分组对比 | 确认是否自然碰撞，不盲目去重 |
| 04 二元合法性 | 取值集合 | `{0,1}` |
| 05 分类取值 | unique 列表 | 无异常类别 |
| 06 数值范围 | min/median/p95/max | recency∈[1,12]，金额≥0 |
| 07 逻辑一致性 | conversion/spend/visit 交叉 | 无矛盾 |
| 08 SRM | 1:1:1 卡方拟合优度 | p > 0.001 |
| 09 协变量平衡 | 两两 SMD（连续 + one-hot） | \\|SMD\\| < 0.1 |
| 10 描述性结果 | 分组件均值 | 仅核对量级，不做推断 |
"""),
        code("""
schema = pd.DataFrame({
    'dtype': df.dtypes.astype(str),
    'non_null': df.notna().sum(),
    'missing': df.isna().sum(),
    'nunique': df.nunique(),
})
schema
"""),
        code("""
dup_mask = df.duplicated(keep=False)
dup_sizes = df.groupby(list(df.columns), dropna=False).size()
print(f'总缺失单元格: {int(df.isna().sum().sum())}')
print(f'完全重复额外行数: {int(df.duplicated().sum())}，涉及重复组行数: {int(dup_mask.sum())} ({dup_mask.mean()*100:.2f}%)')
print(f'唯一 12 列画像数: {len(dup_sizes)}，最大完全相同组大小: {dup_sizes.max()}')
print('各组重复率:')
print(df.assign(is_dup=dup_mask).groupby('segment')['is_dup'].mean().round(5))
print(f'重复行中 conversion=1 的行数: {int(df.loc[dup_mask, "conversion"].sum())}')
print('结论：无唯一客户 ID，重复率三组几乎相同，且购买记录（spend 连续）不重复；符合粗粒度离散特征下的自然碰撞，保留全量 64,000 行。')
"""),
        code("""
binary_cols = ['mens', 'womens', 'newbie', 'visit', 'conversion']
print('二元变量取值:', {c: sorted(df[c].unique().tolist()) for c in binary_cols})
print('分类取值:', {c: sorted(df[c].unique().tolist()) for c in ['history_segment', 'zip_code', 'channel', 'segment']})
print(df[['recency', 'history', 'spend']].describe(percentiles=[.5, .95]).round(3))
logic = {
    'conversion=1 且 spend<=0': int(((df.conversion == 1) & (df.spend <= 0)).sum()),
    'conversion=0 且 spend>0': int(((df.conversion == 0) & (df.spend > 0)).sum()),
    'visit=0 且 conversion=1': int(((df.visit == 0) & (df.conversion == 1)).sum()),
}
print('逻辑一致性:', logic)
"""),
        md("""
## 2. SRM（Sample Ratio Mismatch）检验

若随机化被破坏，后续所有因果估计都不可信。原设计三组 1:1:1，用卡方拟合优度检验实际样本量是否偏离期望，阈值取 `p > 0.001`。
"""),
        code("""
counts = df['segment'].value_counts().reindex(GROUPS)
chi2, p_srm = stats.chisquare(counts.values, f_exp=np.full(3, len(df) / 3))
print(counts.to_string())
print(f'SRM 卡方: chi2={chi2:.4f}, df=2, p={p_srm:.4f} -> {"PASS" if p_srm > 0.001 else "FAIL"}')

fig, ax = plt.subplots(figsize=(7.2, 4.2))
bars = ax.bar(GROUPS, counts.values, color=['#4C72B0', '#DD8452', '#55A868'], width=0.55)
ax.axhline(len(df) / 3, color='#333333', linestyle='--', linewidth=1.2, label=f'期望每组 {len(df)/3:,.0f}')
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width()/2, v + 60, f'{v:,}\\n({v/len(df)*100:.2f}%)',
            ha='center', va='bottom', fontsize=10)
ax.set_ylim(0, max(counts.values) * 1.25)
ax.set_ylabel('客户数')
ax.set_title(f'三组样本分布与 SRM 检验（chi2={chi2:.3f}, p={p_srm:.4f}）')
ax.legend(frameon=False)
plt.tight_layout()
plt.show()
"""),
        md("""
## 3. 实验前协变量平衡性（SMD + Love Plot）

对 8 个处理前特征（分类变量 one-hot 展开）计算三组两两标准化均值差
`SMD = (mean_t - mean_c) / sqrt((var_t + var_c) / 2)`，以 `|SMD| < 0.1` 为平衡判据。
**只使用处理前变量**，绝不把 `visit / conversion / spend / segment` 放进平衡性检验。
"""),
        code("""
X = expand_features(df)
pairs = [('Mens E-Mail', 'No E-Mail'), ('Womens E-Mail', 'No E-Mail'), ('Mens E-Mail', 'Womens E-Mail')]
rows = []
for treat, ctrl in pairs:
    xt, xc = X.loc[df.segment == treat], X.loc[df.segment == ctrl]
    for col in X.columns:
        rows.append({'comparison': f'{treat} vs {ctrl}', 'feature': col,
                     'mean_treat': xt[col].mean(), 'mean_ctrl': xc[col].mean(),
                     'smd': smd(xt[col].values, xc[col].values)})
smd_df = pd.DataFrame(rows)
smd_df['abs_smd'] = smd_df['smd'].abs()
print(f'两两比较 {len(pairs)} 组 × {X.shape[1]} 个特征维度 = {len(smd_df)} 项')
print(f'max|SMD| = {smd_df.abs_smd.max():.4f}; |SMD|>0.1 项数 = {(smd_df.abs_smd > 0.1).sum()}; |SMD|>0.05 项数 = {(smd_df.abs_smd > 0.05).sum()}')
smd_df.sort_values('abs_smd', ascending=False).head(10)
"""),
        code("""
love = smd_df.pivot(index='feature', columns='comparison', values='smd').reindex(
    sorted(X.columns, key=lambda c: -smd_df.loc[smd_df.feature == c, 'abs_smd'].max()))
fig, ax = plt.subplots(figsize=(9.2, 6.6))
y = np.arange(len(love))
for i, col in enumerate(love.columns):
    ax.scatter(love[col].values, y + (i - 1)*0.18, label=col,
               s=55, alpha=0.9, marker=['o', 's', '^'][i])
ax.axvline(0, color='#333333', linewidth=1)
ax.axvline(0.1, color='#C44E52', linestyle='--', linewidth=1.2, label='|SMD| = 0.1 阈值')
ax.axvline(-0.1, color='#C44E52', linestyle='--', linewidth=1.2)
ax.set_yticks(y); ax.set_yticklabels(love.index, fontsize=9); ax.invert_yaxis()
ax.set_xlabel('标准化均值差 (SMD)')
ax.set_title('实验前协变量平衡性 Love Plot（两两比较）')
ax.legend(fontsize=8, loc='lower right', frameon=True)
plt.tight_layout()
plt.show()
"""),
        md("""
## 4. 结果变量描述性概览与最小可检测效应（MDE）

下表仅用于核对量级与发现明显异常，**不构成处理效应结论**。
MDE 按双侧 `alpha = 0.05/3 ≈ 0.0167`（三项比较规划参考，Bonferroni 口径；正式主检验为 9 项 Holm 逐步校正，0.05/9 ≈ 0.00556 的保守规划阈值见 `docs/metric_definition.md`）、`power = 0.80`、每组最小样本量估算。
"""),
        code("""
seg_desc = df.groupby('segment').agg(
    n=('visit', 'size'), visit_rate=('visit', 'mean'),
    conversion_rate=('conversion', 'mean'), rpu=('spend', 'mean'),
    avg_spend_if_buy=('spend', lambda s: s[s > 0].mean()), max_spend=('spend', 'max'),
).reindex(GROUPS)
seg_desc.round(5)
"""),
        code("""
n_per_group = int(counts.min())
alpha = 0.05 / 3
z_a, z_b = stats.norm.ppf(1 - alpha/2), stats.norm.ppf(0.80)
ctrl = df[df.segment == 'No E-Mail']
p_c, v_c, s_std = ctrl.conversion.mean(), ctrl.visit.mean(), ctrl.spend.std()
mde = {
    'n_per_group': n_per_group, 'alpha_2sided': round(alpha, 5), 'power': 0.80,
    'visit_abs_pp': round((z_a + z_b) * np.sqrt(2*v_c*(1-v_c)/n_per_group)*100, 4),
    'conversion_abs_pp': round((z_a + z_b) * np.sqrt(2*p_c*(1-p_c)/n_per_group)*100, 4),
    'spend_abs_usd': round((z_a + z_b) * np.sqrt(2*s_std**2/n_per_group), 4),
}
print('最小可检测效应 (MDE):', mde)
print(f"解读：在 80% 检验功效下，转化率绝对提升约需达到 {mde['conversion_abs_pp']:.3f} 个百分点才能在三组两两比较中检出；")
print(f"      人均消费 RPU 的绝对提升约需 {mde['spend_abs_usd']:.2f} 美元。这解释了为何 Phase 4 需要多重校正与 CUPED 等方差缩减。")
"""),
        md("""
## 5. Phase 1 评审结论

- 数据规模、字段、缺失、取值、逻辑一致性全部通过；无缺失单元格。
- 6,562 条完全重复额外行（涉及 11.93% 行）中 99.16% 集中在 `history=29.99` 美元（详见 `reports/phase1_duplicate_deep_dive.md`），三组重复率近似相等且购买记录无一重复，**保留全量**。
- SRM 卡方 `p = 0.9037 > 0.001`，未发现样本比例失衡；54 项两两 SMD 全部低于 0.05（max ≈ 0.0169），可观测处理前协变量高度平衡。
- 严谨表述：SRM 与 SMD 仅提供分配异常与可观测平衡性的诊断证据，不能单独证明随机化执行过程完全无误；上述证据支持后续按原始随机分组开展 ITT 分析。
- 结果变量量级与官方说明一致（平均访问率约 14.7%、转化率约 0.9%、spend∈[0, 499]）。

**允许进入 Phase 2（EDA）**；仍禁止在评审前拟合 Uplift 模型或给出策略/ROI 结论。
"""),
    ]

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    client = NotebookClient(nb, timeout=300, kernel_name="py312",
                            resources={"metadata": {"path": str(ROOT / "notebooks")}})
    client.execute()
    nbf.write(nb, OUT)
    print(f"Executed notebook saved: {OUT}")


if __name__ == "__main__":
    main()
