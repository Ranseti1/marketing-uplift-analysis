"""Generate and execute notebooks/03_experiment_analysis.ipynb with real outputs."""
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

OUT = ROOT / "notebooks" / "03_experiment_analysis.ipynb"
ASSETS = ROOT / "assets"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    cells = [
        md("""
# 03 A/B 实验效果与收入增量评估（Phase 3）

**范围**：全量 64,000 行原始随机实验数据，ITT 口径；3 组两两比较 × 3 指标 = 9 项主检验，统一 Holm 校正（FWER = 0.05）。
**主指标**：RPU（人均消费金额，美元）；次指标：访问率、购买转化率；辅助指标：ARPPU、访问后购买率（仅描述性）。
**图表**：Fig7–Fig11，沿用 Phase 2 配色与字体，PNG 180dpi + SVG 矢量版。
**纪律**：不做 HTE、Uplift 建模、策略排序与 ROI 模拟；独立开发/测试集保持锁定不变，不用于策略调优。
"""),
        code("""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import Image, display

sys.path.insert(0, str(Path.cwd().parent / 'src'))
import experiment as exp

pd.set_option('display.max_columns', 30)
pd.set_option('display.width', 160)
ASSETS = Path.cwd().parent / 'assets'
df = exp.load_data()
print('样本量:', len(df), '实验组分布:')
print(df.segment.value_counts().reindex(exp.GROUPS))
"""),
        md("""
## 模块一：SQL 与 Python 独立计算三组核心指标并自动对账

SQL 直接执行 `sql/03_experiment_analysis.sql`，Python 独立用 Pandas 复算，逐列比对（容差 1e-4）。
"""),
        code("""
group_metrics, reconciliation = exp.module1_group_metrics(df)
print('三组指标对账:', 'PASS' if reconciliation['group_metrics_pass'] else 'FAIL',
      '| RPU 两两差异对账:', 'PASS' if reconciliation['pairwise_rpu_pass'] else 'FAIL')
cols = ['segment', 'n', 'visits', 'conversions', 'total_spend', 'visit_rate',
        'conversion_rate', 'visit_to_purchase_rate', 'rpu', 'arppu', 'spend_std', 'spend_se', 'n_499']
display(group_metrics[cols].style.format({
    'visit_rate': '{:.4%}', 'conversion_rate': '{:.4%}', 'visit_to_purchase_rate': '{:.4%}',
    'rpu': '${:.4f}', 'arppu': '${:.2f}', 'spend_std': '${:.4f}', 'spend_se': '${:.5f}',
}))
print('SQL vs Python 最大绝对偏差:', max(reconciliation['max_abs_diff_by_column'].values()))
"""),
        md("""
## 模块二：平均处理效应 ATE 与 9 项 Holm 多重校正

- 比例指标：主分析为**非合并方差 Wald Z 检验**，比例差采用 Newcombe 混合 Wilson 置信区间；购买转化补充 Fisher 精确检验；另追加**原假设合并比例 Score Z 检验**作为稳健性对照（不按 P 值大小切换主方法）。
- RPU：双侧 Welch t 检验，单项 95% 置信区间；另给出 Bonferroni 同时置信区间供参考。
- 9 项原始 P 值统一做 Holm 逐步校正；Holm 逐步校正与 Bonferroni 同时区间属于不同的多重推断程序，前者显著而后者含 0 并不矛盾；稳健性分析不重复计入主检验族。
"""),
        code("""
ate = exp.module2_ate(df)
show = ate[['comparison', 'metric', 'ate_display', 'rel_lift', 'se', 'ci_low', 'ci_high',
            'p_raw', 'p_holm', 'significant_holm']].copy()
show['rel_lift'] = show['rel_lift'] * 100
display(show.style.format({
    'ate_display': '{:+.4f}', 'rel_lift': '{:+.1f}%', 'se': '{:.4f}',
    'ci_low': '{:+.4f}', 'ci_high': '{:+.4f}',
    'p_raw': '{:.3g}', 'p_holm': '{:.3g}',
}))
print('9 项主检验中 Holm 校正后显著项数:', int(ate.significant_holm.sum()), '/ 9')
print('合并方差 Score Z 稳健性对照（6 项比例检验 Holm 校正后显著项数):',
      int(ate.score_significant_holm.sum()), '/ 6')
for _, r in ate.iterrows():
    print(f"  {r.comparison:15s} {r.metric:10s} {r.business_interpretation}")
"""),
        md("""
## 模块三：Bootstrap 稳健性分析（10,000 次，客户级重抽样）

在各实验组内部独立有放回重抽样，保持各组原样本量、包含零消费用户，分批向量化计算；固定 `seed=42`。
"""),
        code("""
boot, boot_means = exp.module3_bootstrap(df, n_boot=10000, seed=42)
display(boot[['comparison', 'point_estimate', 'welch_ci_low', 'welch_ci_high',
              'bootstrap_se', 'bootstrap_ci_low', 'bootstrap_ci_high',
              'ci_width_welch', 'ci_width_bootstrap', 'consistent_zero_exclusion']]
        .style.format({'point_estimate': '{:+.4f}', 'bootstrap_se': '{:.4f}',
                       'welch_ci_low': '{:+.4f}', 'welch_ci_high': '{:+.4f}',
                       'bootstrap_ci_low': '{:+.4f}', 'bootstrap_ci_high': '{:+.4f}',
                       'ci_width_welch': '{:.4f}', 'ci_width_bootstrap': '{:.4f}'}))
for _, r in boot.iterrows():
    print(f"  {r['comparison']}: {r['empirical_note']}")
display(Image(filename=ASSETS / 'fig8_bootstrap_rpu.png'))
"""),
        md("""
## 模块四：RPU 经营指标拆解（RPU = CVR × ARPPU）

对称分解：`ΔRPU = ΔCVR·(ARPPU₁+ARPPU₀)/2 + ΔARPPU·(CVR₁+CVR₀)/2`。
两项加总须严格等于实际 RPU 变化；贡献率采用**带符号占比**（`cvr_share_pct = cvr_contribution / actual_delta × 100`），保留负向贡献方向，两项合计恒为 100%；净变化接近 0 时不报告比例，仅展示金额贡献。该分解属于**经营指标描述性拆解**，显示转化率变化贡献了主要收入增量，不得将 ARPPU 变化解释为独立因果效应或声称"证明"因果驱动。
"""),
        code("""
decomp = exp.module4_decomposition(df)
cols = ['comparison', 'cvr_ctrl', 'cvr_treat', 'arppu_ctrl', 'arppu_treat',
        'rpu_actual_delta', 'cvr_contribution', 'arppu_contribution',
        'cvr_share_pct', 'arppu_share_pct', 'signed_share_sum_pct',
        'sum_of_contributions', 'absolute_check_error', 'check_pass']
display(decomp[cols].style.format({
    'cvr_ctrl': '{:.4%}', 'cvr_treat': '{:.4%}', 'arppu_ctrl': '${:.2f}', 'arppu_treat': '${:.2f}',
    'rpu_actual_delta': '{:+.4f}', 'cvr_contribution': '{:+.4f}', 'arppu_contribution': '{:+.4f}',
    'cvr_share_pct': '{:+.2f}%', 'arppu_share_pct': '{:+.2f}%', 'signed_share_sum_pct': '{:.2f}%',
    'sum_of_contributions': '{:+.4f}', 'absolute_check_error': '{:.2e}',
}))
print('加总校验全部通过:', bool(decomp.check_pass.all()),
      '| 带符号占比合计 100%:', bool(np.allclose(decomp.signed_share_sum_pct, 100.0)))
display(Image(filename=ASSETS / 'fig9_rpu_waterfall.png'))
"""),
        md("""
## 模块五：CUPED 敏感性分析（仅作敏感性，不切换主估计）

分别以 `history`、`recency` 为实验前协变量，对 `visit`、`conversion`、`spend` 做线性调整，采用 OLS + HC3 异方差稳健标准误，比较调整前后的实际估计方差（而非 EDA 的相关系数平方）。
除主口径（未调整 Wald/Welch vs 调整 OLS+HC3）外，同时给出**调整前后统一 OLS+HC3 标准误口径**的敏感性对照（`variance_reduction_hc3_pct`），避免标准误估计方式差异混入零点几个百分点的微小改善。
"""),
        code("""
cuped = exp.module5_cuped(df)
summary = cuped.groupby(['covariate', 'metric'])['variance_reduction_pct'].agg(['mean', 'min', 'max']).round(4)
display(summary)
print('实际估计方差缩减率最大值: %.4f%%（出现在 %s）' % (
    cuped.variance_reduction_pct.max(),
    cuped.loc[cuped.variance_reduction_pct.idxmax(), ['covariate', 'metric', 'comparison']].to_dict()))
print('统一 HC3 口径方差缩减范围: [%.4f%%, %.4f%%]' % (
    cuped.variance_reduction_hc3_pct.min(), cuped.variance_reduction_hc3_pct.max()))
display(Image(filename=ASSETS / 'fig11_cuped_highspend_sensitivity.png'))
"""),
        md("""
## 模块六：高额消费敏感性分析

单独标注 $499 并列记录；采用**正消费样本上的统一高分位数阈值**截尾（P98 = $489.99 仅影响 12 条 $499；P95 = $362.20 影响 28 条），
不对全体 spend 做 P99 缩尾（全体 P99 = 0）。主分析仍保留完整原始 spend。
"""),
        code("""
sens, sens_summary = exp.module6_high_spend(df, ate)
print('$499 人数:', sens_summary['count_499'], '贡献收入:', sens_summary['revenue_499'],
      '占总收入: %.2f%%' % sens_summary['share_of_total_revenue_pct'])
print('各组 $499 分布:', json.dumps(sens_summary['by_group'], ensure_ascii=False, indent=2))
display(sens[sens.metric == 'RPU'][['scenario', 'threshold', 'comparison', 'ate', 'se',
                                    'ci_low', 'ci_high', 'p_raw', 'p_holm', 'significant_holm', 'n_capped']]
        .style.format({'ate': '{:+.4f}', 'se': '{:.4f}', 'ci_low': '{:+.4f}',
                       'ci_high': '{:+.4f}', 'p_raw': '{:.3g}', 'p_holm': '{:.3g}'}))
"""),
        md("""
## 图表总览：Fig7 三组效果与 CI、Fig10 ATE 森林图
"""),
        code("""
display(Image(filename=ASSETS / 'fig7_group_effects_ci.png'))
display(Image(filename=ASSETS / 'fig10_ate_forest.png'))
"""),
        md("""
## 阶段结论纪律

- 所有主统计判断依据 9 项 Holm 校正后 P 值；95% 普通 CI 为单项区间。
- 不显著不能被解释为"完全没有效果"；无成本与毛利数据，不声称实现盈利。
- 本阶段不开展分群 CATE、Uplift 模型、策略排序与 ROI 模拟；独立测试集保持锁定。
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
