"""Generate and execute notebooks/04_treatment_heterogeneity.ipynb with real outputs."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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

OUT = ROOT / "notebooks" / "04_treatment_heterogeneity.ipynb"
ASSETS = ROOT / "assets"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    # Regenerate all CSV/JSON/Fig12-Fig17 from the locked dev split before executing the notebook.
    sys.path.insert(0, str(ROOT / "src"))
    import heterogeneity as ht
    ht.main()

    cells = [
        md("""
# 04 异质性处理效应分析与营销内容匹配研究（Phase 4）

**数据纪律**：严格使用已锁定的开发集 `n=51,200`（463 次购买），`split_indices.csv` / `split_config.json` 校验原始数据 MD5 与分层索引；测试集 12,800 行完全锁定，不参与任何探索。
**方法**：分群样本与事件诊断 → 分群 CATE → 三组实验交互项回归（LPM/OLS + HC3）联合 Wald 检验 → 商品内容匹配 DID 线性对比 → `$29.99` 特殊客群专项。
**多重校正**：主要检验族（3 个优先维度的 RPU 交互联合检验）与匹配效应 DID 采用 Holm；其余指标与探索性分群采用 BH-FDR。
**图表**：Fig12–Fig17，PNG 180dpi + SVG；展示不确定性，不依据点估计直接给出最优策略标签。
**Phase 4.1 修正**：修复内容匹配 DID 符号（`DID = D_M - D_W = -β₃`）与 RPU 事件计数（`conversion.sum()`），补充 Logistic 边际概率敏感性与 Q4 事后探索稳健性。
**纪律**：不做 Uplift 建模、最终策略排序与 ROI；不将不显著解释为完全没有异质性。
"""),
        code("""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import Image, display

sys.path.insert(0, str(Path.cwd().parent / 'src'))
import heterogeneity as ht

pd.set_option('display.max_columns', 40)
pd.set_option('display.width', 180)
ASSETS = Path.cwd().parent / 'assets'
dev, meta = ht.load_dev()
print('开发集校验通过：n=%d，购买=%d，访问=%d，实验期收入=%.2f' % (
    meta['dev_n'], meta['dev_conversions'], meta['dev_visits'], meta['dev_revenue']))
print('原始 CSV MD5:', meta['raw_csv_md5'])
print('开发集历史消费五分位切点（Python/SQL 一致）:', meta['quintile_cuts'])
"""),
        md("""
## 模块一：分群样本与购买事件诊断（SQL 与 Python 独立对账）
"""),
        code("""
profiles, recon = ht.module1_profiles(dev, meta['dims'])
print('SQL/Python 对账:', recon)
print('小样本单元:', int(profiles.small_sample.sum()),
      '| 稀疏购买事件单元(<30):', int(profiles.sparse_conversion.sum()), '/', len(profiles))
cols = ['dimension', 'subgroup', 'segment', 'n', 'visits', 'conversions',
        'visit_rate', 'conversion_rate', 'rpu', 'arppu', 'history_mean', 'history_median']
sub = profiles[(profiles.dimension == 'product_preference')][cols]
display(sub.style.format({'visit_rate': '{:.3%}', 'conversion_rate': '{:.3%}',
                          'rpu': '${:.3f}', 'arppu': '${:.2f}', 'history_mean': '${:.1f}',
                          'history_median': '${:.1f}'}))
display(Image(filename=ASSETS / 'fig12_subgroup_sample_events.png'))
"""),
        md("""
## 模块二：分群平均处理效应（CATE 描述）

每个分群 × 3 组比较 × 3 结局；Visit/Conversion 用线性概率模型 + HC3，RPU 用 Welch t；单项 95% CI；分群内 9 项比较用 BH-FDR 控制。基线为 0 时不计算相对提升。
"""),
        code("""
effects = ht.module2_effects(dev, meta['dims'])
print('分群效应记录数:', len(effects))
e = effects[(effects.dimension == 'product_preference') & (effects.metric == 'RPU')]
display(e[['subgroup', 'comparison', 'n_treat', 'n_ctrl', 'events_treat', 'events_ctrl',
           'ate_display', 'ci_low', 'ci_high', 'p_raw', 'p_adj_bh', 'uncertainty_note']]
        .style.format({'ate_display': '{:+.3f}', 'ci_low': '{:+.3f}', 'ci_high': '{:+.3f}',
                       'p_raw': '{:.3g}', 'p_adj_bh': '{:.3g}'}))
display(Image(filename=ASSETS / 'fig13_preference_uplift_matrix.png'))
display(Image(filename=ASSETS / 'fig14_history_natural_vs_incremental.png'))
display(Image(filename=ASSETS / 'fig15_recency_heterogeneity_forest.png'))
"""),
        md("""
## 模块三：直接检验异质性（交互项联合 Wald 检验）

`Y ~ C(segment) * C(subgroup)`，以 `No E-Mail` 为处理参考组；Visit/Conversion 为 LPM + HC3，Spend 为 OLS + HC3；对每个分群维度的全部处理交互项做联合 Wald 检验。
主要检验族：商品偏好、历史消费五分位、Recency 的 RPU 交互联合检验（3 项 Holm）；其余 18 项构成探索性检验族（BH-FDR）。
"""),
        code("""
interactions, inter_sum = ht.module3_interactions(dev)
print('交互检验汇总:', inter_sum)
display(interactions[['dimension', 'metric', 'model', 'F_stat', 'df_num', 'p_raw',
                      'method', 'p_adj', 'significant']]
        .style.format({'F_stat': '{:.3f}', 'p_raw': '{:.4g}', 'p_adj': '{:.4g}'}))
display(Image(filename=ASSETS / 'fig17_interaction_tests_summary.png'))
"""),
        md("""
## 模块四：商品内容匹配效应（DID 线性对比）

`DID = (Mens-Womens | Mens Only) − (Mens-Womens | Womens Only)`，通过含交互项的回归线性对比给出 HC3 稳健标准误、95% CI 与 P 值；三个结局的 DID 做 Holm 校正。这是随机实验中的交互效应对比，不涉及时间维度；`Both` 客群单独展示，不强制归类。
"""),
        code("""
matching, match_recon = ht.module4_preference_matching(dev)
print('SQL/Python 对账:', match_recon)
display(matching[['metric', 'quantity', 'estimate', 'se', 'ci_low', 'ci_high',
                  'p_raw', 'p_adj_holm', 'significant_holm']]
        .style.format({'estimate': '{:+.6f}', 'se': '{:.6f}', 'ci_low': '{:+.6f}',
                       'ci_high': '{:+.6f}', 'p_raw': '{:.4g}', 'p_adj_holm': '{:.4g}'}))
"""),
        md("""
## 模块五：`$29.99` 特殊聚集客群专项（探索性结论）
"""),
        code("""
special = ht.module5_special_2999(dev, effects, interactions)
display(special[special.metric == 'RPU'][['subgroup', 'comparison', 'n_treat', 'n_ctrl',
                                          'events_treat', 'events_ctrl', 'ate_display',
                                          'ci_low', 'ci_high', 'p_adj_bh_within_dim',
                                          'interaction_p_adj_bh']]
        .style.format({'ate_display': '{:+.3f}', 'ci_low': '{:+.3f}', 'ci_high': '{:+.3f}',
                       'p_adj_bh_within_dim': '{:.3g}', 'interaction_p_adj_bh': '{:.3g}'}))
display(Image(filename=ASSETS / 'fig16_special_2999_comparison.png'))
"""),
        md("""
## 模块六：Phase 4.1 独立评审修正与 Logistic 边际概率敏感性

- **P0-1**：`DID = D_M − D_W = −β₃`（contrast `[0,0,0,-1.0]`），并断言 `DID == D_M − D_W`。
- **P0-2**：RPU 事件数改为 `conversion.sum()` 并断言 `events <= n`，与 `(spend>0).sum()` 一致。
- **P1**：Logit 交互系数在 log-odds 尺度，不可直接解释为概率尺度交互；改用 g-computation 平均边际概率差 + Delta method（HC3）。
"""),
        code("""
logistic, logit_recon = ht.module6_logistic_sensitivity()
print('Logit/LPM 边际 DID 一致性:', logit_recon)
display(logistic[['metric', 'quantity', 'estimate', 'se', 'ci_low', 'ci_high',
                  'p_raw', 'p_adj_holm', 'logodds_interaction_beta', 'odds_ratio_interaction']]
        .style.format({'estimate': '{:+.6f}', 'se': '{:.6f}', 'ci_low': '{:+.6f}',
                       'ci_high': '{:+.6f}', 'p_raw': '{:.4g}', 'p_adj_holm': '{:.4g}',
                       'logodds_interaction_beta': '{:+.4f}', 'odds_ratio_interaction': '{:.3f}'}))
dpm = matching[matching.quantity == 'DID (D_M - D_W)']
display(dpm[['metric', 'estimate', 'ci_low', 'ci_high', 'p_raw', 'p_adj_holm', 'significant_holm']]
        .style.format({'estimate': '{:+.6f}', 'ci_low': '{:+.6f}', 'ci_high': '{:+.6f}',
                       'p_raw': '{:.4g}', 'p_adj_holm': '{:.4g}'}))
q4_chk = effects[(effects.dimension == 'history_quintile') &
                 (effects.subgroup == 'Q4') & (effects.metric == 'RPU')]
display(q4_chk[['comparison', 'n_treat', 'n_ctrl', 'events_treat', 'events_ctrl',
                'ate_display', 'uncertainty_note']])
"""),
        md("""
## 模块七：Q4 客群事后探索与稳健性（仅开发集）

事后线性对比 `L_q = D_q − mean(其余四组 D)`、Q4 组内 Bootstrap、统一高金额截尾、实验前特征平衡与四分位/五分位/连续分组稳定性。
校正不能完全消除事后选择偏差；**不可据此直接配置预算**。
"""),
        code("""
q4_sens, q4_summary = ht.module7_q4_sensitivity(dev, meta)
print('Q4 三组购买人数:',
      {k: v['conversions'] for k, v in q4_summary['q4_profile'].items()})
print('Q4 组内平衡 max SMD=%.4f, min F检验 p=%.4f' % (
    q4_summary['balance_max_smd'], q4_summary['balance_min_p']))
print('Q4 Bootstrap D=%.4f, 95%%CI=[%.4f, %.4f], P(D_boot<=0)=%.4f' % (
    q4_summary['bootstrap']['point'], q4_summary['bootstrap']['ci_low'],
    q4_summary['bootstrap']['ci_high'], q4_summary['bootstrap']['empirical_share_le_0']))
print('L_Q4 = %.4f (HC3 SE=%.4f), Holm p=%.4f' % (
    q4_summary['l_q']['Q4']['estimate'], q4_summary['l_q']['Q4']['se'],
    q4_summary['l_q_holm']['Q4']))
show = q4_sens[q4_sens.section.isin(['cap_sensitivity', 'q4_vs_others', 'grouping_stability'])]
display(show[['section', 'analysis', 'subgroup', 'quantity', 'estimate', 'se',
              'ci_low', 'ci_high', 'p_raw', 'p_adj']]
        .style.format({'estimate': '{:+.4f}', 'se': '{:.4f}', 'ci_low': '{:+.4f}',
                       'ci_high': '{:+.4f}', 'p_raw': '{:.4g}', 'p_adj': '{:.4g}'}))
"""),
        md("""
## 阶段结论纪律

- 所有分群结果均为**开发集探索性异质性研究**；不得仅依据一个子组显著、另一个子组不显著判断组间差异，必须依据交互项直接检验。
- 不显著不等于完全没有异质性，需结合事件稀疏度、置信区间宽度与检验功效解释。
- Q4 现象对分箱方式敏感且女士邮件组仅 21 次购买，属事后探索线索，不构成确定性策略依据。
- 本阶段不开展 Uplift 建模、最终策略排序与 ROI；测试集继续锁定至 Phase 6。
"""),
    ]

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "py312"}
    nb.metadata["language_info"] = {"name": "python"}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    client = NotebookClient(nb, timeout=600, kernel_name="py312",
                            resources={"metadata": {"path": str(ROOT / "notebooks")}})
    client.execute()
    nbf.write(nb, OUT)
    print(f"Executed notebook saved: {OUT}")


if __name__ == "__main__":
    main()
