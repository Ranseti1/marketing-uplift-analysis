"""Generate and execute notebooks/06_holdout_validation.ipynb with real outputs (no refitting)."""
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
        "display_name": "Python 3 (Project)", "language": "python",
    }, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
os.environ["JUPYTER_PATH"] = str(ROOT / ".jupyter_kernels")

import nbformat as nbf  # noqa: E402
from nbclient import NotebookClient  # noqa: E402

OUT = ROOT / "notebooks" / "06_holdout_validation.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    cells = [
        md("""
# 06 保留测试集独立验证与预算约束下的营销资源分配

**依据**：`docs/phase6_validation_plan.md` v2（Codex Phase 5B.1 评审修订版）。
**流程纪律**：步骤 0 全开发集冻结四个模型 → 步骤 A 仅用实验前特征冻结预测与策略动作 → 步骤 B 一次性加载真实处理与结果评价。本 Notebook 只读取已冻结的结果文件，不重拟合、不调参、不新增模型。
**三个业务场景**：A 全量营销内容选择（P0–P3 + 三模型 P5）；B 有限预算（B0 解析期望、B1 历史消费、B2 自然购买概率、B3 营销后购买概率、B4-A/B/C 增量排序）；C 三动作动态营销（P6）。
**统计口径**：主 DR 评价模型 M4-P_A_spend，敏感性 DR M7-A_TwoPart，IPW e=1/3；主要比较族 Holm；主口径为分层构成下的条件策略价值，并给分层加权与 5,000 次分层 Bootstrap 敏感性。
"""),
        code("""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent
manifest = json.loads((ROOT / 'reports/phase6_model_manifest.json').read_text(encoding='utf-8'))
step_a = json.loads((ROOT / 'reports/phase6_frozen_step_summary.json').read_text(encoding='utf-8'))
res = json.loads((ROOT / 'reports/phase6_results.json').read_text(encoding='utf-8'))
a = pd.read_csv(ROOT / 'reports/phase6_full_marketing.csv')
b = pd.read_csv(ROOT / 'reports/phase6_budget_strategies.csv')
c = pd.read_csv(ROOT / 'reports/phase6_dynamic_policy.csv')
comp = pd.read_csv(ROOT / 'reports/phase6_comparisons.csv')
rob = pd.read_csv(ROOT / 'reports/phase6_robustness.csv')
ov = pd.read_csv(ROOT / 'reports/phase6_policy_overlap.csv')
pred = pd.read_parquet(ROOT / 'reports/phase6_frozen_predictions.parquet')
act = pd.read_parquet(ROOT / 'reports/phase6_frozen_policy_actions.parquet')

print('test n:', res['n_test'], '| purchases:', res['test_conversions'],
      '| arm purchases:', res['test_conversions_by_arm'])
print('step A outcome columns loaded:', step_a['outcome_columns_loaded'])
print('frozen predictions:', pred.shape, '| frozen actions:', act.shape)
print('Feature A columns:', manifest['feature_set_A']['columns'])
"""),
        md("""
## 1. 冻结模型配置与超参数（全部来自开发集）

全开发集 51,200 人重拟合；内层 3 折 CV（seed=42）一次性选参；M6-L_A 分实验臂独立选参。M4-P_A 为「先 OLS 估计处理主效应、再对残差做 Ridge」两步实现。
"""),
        code("""
for name, info in manifest['models'].items():
    print(name, '->', info['params'])
print('\\nselection rule:', manifest['hyperparameter_selection_rule'])
"""),
        md("""
## 2. 保留样本概况与 P1 vs P0 口径说明

测试集按 `segment × conversion` 分层抽取，实验组购买构成受人为固定；P1 vs P0 的比较不是 Phase 3 全量实验结论的完全独立复现。
"""),
        code("""
print('P0 DR:', round(res['v_dr_p0'], 6), '| P1 DR:', round(res['v_dr_p1'], 6))
print('P1 vs P0 DR:', res['p1_vs_p0_dr'])
print('B0 analytic q20:', round(res['b0_analytic_q20'], 6),
      '| 200-draw auxiliary mean:', round(res['b0_random_aux_q20']['mean'], 6))
"""),
        md("""
## 3. 场景 A：全量营销内容选择

主要比较为三个模型 P5 相对 P1 的配对 DR 差值（3 项 Holm）。完全相同动作单独标识，不重复解释为独立证据。
"""),
        code("""
cols_a = ['strategy','v_dr','v_ipw','uplift_vs_p0_dr','excess_vs_p1_dr',
          'action_share_T0','action_share_T1','action_share_T2','decision_change_vs_p1',
          'changed_purchase_events_vs_p1']
display(a[cols_a].style.format({'v_dr':'{:.4f}','v_ipw':'{:.4f}','uplift_vs_p0_dr':'{:+.4f}',
                                'excess_vs_p1_dr':'{:+.4f}','action_share_T0':'{:.2%}',
                                'action_share_T1':'{:.2%}','action_share_T2':'{:.2%}'}))
display(comp[comp.family == 'A_primary'][['strategy_a','strategy_b','diff_dr','ci_low','ci_high','p_raw','p_holm']]
        .style.format({'diff_dr':'{:+.4f}','ci_low':'{:+.4f}','ci_high':'{:+.4f}','p_raw':'{:.4f}','p_holm':'{:.4f}'}))
"""),
        code("display(Image(filename=str(ROOT / 'assets/fig33_scenario_a_forest.png'), width=980))"),
        md("""
## 4. 场景 B：有限营销预算（20% 主场景）

B0 使用解析期望 `V(B0_q)=qV(P1)+(1−q)V(P0)`；200 次随机抽样仅作辅助验证，其分位区间不是策略增量的统计置信区间。主要比较为 B4-A/B/C 相对 B1 历史消费排序（3 项 Holm）。
"""),
        code("""
b20 = b[b.budget_share == 0.2]
cols_b = ['strategy','v_dr','v_ipw','uplift_vs_p0_dr','uplift_vs_b0_dr','uplift_vs_b1_dr',
          'ipw_diff_vs_b0','incremental_revenue_per_1000_sends',
          'selected_mean_history','selected_mean_recency','added_vs_b1','removed_vs_b1']
display(b20[cols_b].style.format({'v_dr':'{:.4f}','v_ipw':'{:.4f}',
                                  'uplift_vs_p0_dr':'{:+.4f}','uplift_vs_b0_dr':'{:+.4f}',
                                  'uplift_vs_b1_dr':'{:+.4f}','ipw_diff_vs_b0':'{:+.4f}',
                                  'incremental_revenue_per_1000_sends':'{:.2f}',
                                  'selected_mean_history':'{:.2f}','selected_mean_recency':'{:.2f}'}))
display(comp[comp.family == 'B_primary_B4_vs_B1'][['strategy_a','strategy_b','diff_dr','ci_low','ci_high','p_raw','p_holm']]
        .style.format({'diff_dr':'{:+.4f}','ci_low':'{:+.4f}','ci_high':'{:+.4f}','p_raw':'{:.4f}','p_holm':'{:.4f}'}))
display(comp[comp.family.str.startswith('B_secondary_B4') & comp.family.str.endswith('_vs_prob')]
        [['strategy_a','strategy_b','p_raw','p_holm','p_holm_sensitivity_pooled']]
        .style.format({'p_raw':'{:.4f}','p_holm':'{:.4f}','p_holm_sensitivity_pooled':'{:.4f}'}))
"""),
        code("""
display(Image(filename=str(ROOT / 'assets/fig34_budget_20pct_value.png'), width=980))
display(Image(filename=str(ROOT / 'assets/fig35_budget_share_curves.png'), width=980))
"""),
        md("""
## 5. Top20% 名单重合与不同策略选入人群

对比历史消费、自然购买概率、营销后购买概率与因果增量排序究竟把名额分配给了谁。
"""),
        code("""
display(Image(filename=str(ROOT / 'assets/fig36_top20_overlap_heatmap.png'), width=760))
display(ov.sort_values('jaccard', ascending=False).head(8)
        .style.format({'jaccard':'{:.3f}','overlap_rate':'{:.3f}'}))
"""),
        md("""
## 6. 场景 C：三动作动态营销

重点回答模型是否真的决定不给部分客户发送邮件，以及是否以减少发送量为代价损失收入。
"""),
        code("""
cols_c = ['strategy','v_dr','excess_vs_p1_dr','action_share_T0','action_share_T1','action_share_T2',
          'send_reduction_vs_p1','decision_change_vs_p1','changed_purchase_events_vs_p1','p5_p6_action_overlap']
display(c[cols_c].style.format({'v_dr':'{:.4f}','excess_vs_p1_dr':'{:+.4f}',
                                'action_share_T0':'{:.2%}','action_share_T1':'{:.2%}',
                                'action_share_T2':'{:.2%}','p5_p6_action_overlap':'{:.2%}'}))
display(comp[comp.family == 'C_primary_P6_vs_P1'][['strategy_a','strategy_b','diff_dr','ci_low','ci_high','p_raw','p_holm']]
        .style.format({'diff_dr':'{:+.4f}','ci_low':'{:+.4f}','ci_high':'{:+.4f}','p_raw':'{:.4f}','p_holm':'{:.4f}'}))
display(Image(filename=str(ROOT / 'assets/fig37_dynamic_policy_actions.png'), width=980))
"""),
        md("""
## 7. 稳健性与分层 Bootstrap（5,000 次，seed=42）

每次重抽样按 `segment × conversion` 层内有放回抽样，模型参数与分数冻结，预算策略每次重算排名与触达名额；与常规配对 DR、分层加权、敏感性 DR（M7-A）与 IPW 并列展示。
"""),
        code("""
cols_r = ['family','strategy_a','strategy_b','diff_dr','diff_dr_weighted','diff_dr_sensitivity',
          'diff_ipw','boot_ci_low','boot_ci_high','n_changed_purchase_events']
display(rob[cols_r].style.format({k:'{:+.4f}' for k in
        ['diff_dr','diff_dr_weighted','diff_dr_sensitivity','diff_ipw','boot_ci_low','boot_ci_high']}))
"""),
        md("""
## 8. 开发集 OOF 与测试集效果对比

方向不一致如实展示；置信区间包含零不得解释为策略完全等效。
"""),
        code("display(Image(filename=str(ROOT / 'assets/fig38_dev_vs_holdout_effects.png'), width=980))"),
        md("""
## 9. Phase 6.1 口径修正与商业结果解释

仅修正 B0 解析 IPW、三套预算基准、Holm 分族、购买事件与重复决策诊断；冻结模型、客户名单与推荐动作均未变化。
"""),
        code("""
bl = pd.read_csv(ROOT / 'reports/phase6_1_budget_baselines.csv')
expl = pd.read_csv(ROOT / 'reports/phase6_1_exploratory_bootstrap.csv')
eqv = pd.read_csv(ROOT / 'reports/phase6_1_policy_equivalence.csv')
b4c = pd.read_csv(ROOT / 'reports/phase6_1_b4c_diagnostics.csv')
print('B0 q20 analytic IPW:', round(res['b0_analytic_ipw_q20'], 9))
print('B1 - P0 =', round(float(b[b.strategy=='B1__q20'].uplift_vs_p0_dr.iloc[0]), 6),
      '| B1 - B0 =', round(float(b[b.strategy=='B1__q20'].uplift_vs_b0_dr.iloc[0]), 6),
      '| B0 - P0 =', round(float(b[b.strategy=='B0__q20'].uplift_vs_p0_dr.iloc[0]), 6))
display(eqv[['strategy_a','strategy_b','diff_dr','identical_actions',
             'n_changed_purchases_all','n_changed_purchases_relevant','comparison_role']]
        .style.format({'diff_dr':'{:+.4f}'}))
display(expl[['strategy_a','strategy_b','diff_dr','ci_low','ci_high','boot_mean',
              'boot_ci_low','boot_ci_high','send_reduction','sample_total_revenue_change']]
        .style.format({k:'{:+.4f}' for k in ['diff_dr','ci_low','ci_high','boot_mean','boot_ci_low','boot_ci_high']}
                      | {'sample_total_revenue_change':'{:+.2f}'}))
display(b4c[['customer_group','n','history_mean','recency_mean','m6l_mu0_mean',
             'm6l_mu1_mean','m6l_tau_mens_mean','m6l_neg_mu0_share']]
        .style.format({'history_mean':'{:.2f}','recency_mean':'{:.2f}',
                       'm6l_mu0_mean':'{:.2f}','m6l_mu1_mean':'{:.2f}',
                       'm6l_tau_mens_mean':'{:.2f}','m6l_neg_mu0_share':'{:.1%}'}))
display(Image(filename=str(ROOT / 'assets/fig39_b1_vs_b4c_customer_profile.png'), width=980))
display(Image(filename=str(ROOT / 'assets/fig40_reach_vs_revenue.png'), width=980))
"""),
        md("""
## 10. 结论与停止条件

十个商业问题的完整回答与全部表格见 `reports/phase6_validation_report.md`；口径修正明细见 `reports/phase6_1_review_corrections.md`。
**Phase 6.1 完成后停止，等待独立评审；不进入 Phase 7，不重新训练模型，不根据测试集进行任何形式的策略优化。**
"""),
        code("""
print((ROOT / 'reports/phase6_1_review_corrections.md').read_text(encoding='utf-8')[-1200:])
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
