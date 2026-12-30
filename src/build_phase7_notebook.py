"""Generate and execute notebooks/07_profit_and_budget_analysis.ipynb with real outputs."""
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

OUT = ROOT / "notebooks" / "07_profit_and_budget_analysis.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    cells = [
        md("""
# 07 营销增量贡献利润与预算决策分析（Phase 7.1 口径修正版）

**依据**：`docs/phase7_profit_plan.md`（Codex Phase 6.1 评审正式任务书）与 Phase 7 独立评审 Phase 7.1 修订任务书。
**纪律**：纯决策层分析，全部输入来自 Phase 6.1 冻结产物；不重训模型、不重新选择客户、不新增排序策略。
**情景假设**：单封邮件边际成本 `c ∈ {$0, $0.01, $0.05, $0.10}`、商品毛利率 `g ∈ {20%, 40%, 60%}`、触达比例 `q ∈ {10%, 20%, 30%, 50%, 100%}` 均为分析假设，**不是 Hillstrom 企业真实成本或毛利率**。
"""),
        code("""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent
res = json.loads((ROOT / 'reports/phase7_results.json').read_text(encoding='utf-8'))
scen = pd.read_csv(ROOT / 'reports/phase7_profit_scenarios.csv')
be = pd.read_csv(ROOT / 'reports/phase7_break_even.csv')
top20 = pd.read_csv(ROOT / 'reports/phase7_top20_vs_full.csv')
inv = pd.read_csv(ROOT / 'reports/phase7_model_investment_value.csv')
marg = pd.read_csv(ROOT / 'reports/phase7_marginal_returns.csv')
print('n_test:', res['n_test'], '| V(P0):', round(res['v_p0'], 6), '| V(P1):', round(res['v_p1'], 6))
print('scenario rows:', len(scen), '| break-even rows:', len(be),
      '| top20 rows:', len(top20), '| investment rows:', len(inv), '| marginal rows:', len(marg))
print('frozen SHA256 files:', list(res['frozen_sha256'].keys()))
"""),
        md("""
## 1. 指标体系与数学性质

- `ΔΠ(A,B) = g[V(A) − V(B)] − c(q_A − q_B)`；`ΔΠ_total = 12,800 × ΔΠ`（预计总增量贡献利润，须注明相对基准）。
- **绝对营销指标（相对 P0）**：`ΔΠ_1000 = 1000(gΔR/q_A − c)`（仅 `q_A>0`）；`marketing_roi_vs_p0 = (gΔR − cq_A)/(cq_A)`（`cq_A=0` 标 N/A）。
- **策略差异指标（Phase 7.1 修正）**：`profit_per_1000_difference = 1000 × ΔΠ(A,B)/q_A`；`incremental_roi = ΔΠ(A,B)/ΔC(A,B)`，同预算下 `ΔC=0` 故增量 ROI 为 `N/A`，策略自身比较的利润差与每千封差均为 0。
- 利润 95% CI = `[gL − cΔq, gU − cΔq]`，其中 `[L,U]` 为收入差 95% CI。
- **同预算成本抵消**：`ΔΠ(A,B) = g[V(A) − V(B)]`，因此单封邮件成本与统一正毛利率不改变同预算策略的利润排序；成本敏感性的决策价值主要体现在不同触达规模之间。
"""),
        code("""
import sys
sys.path.insert(0, str(ROOT / 'src'))
from profit_analysis import (delta_profit, profit_ci, profit_per_1000, roi,
                             breakeven_cost, breakeven_margin, pair_breakeven_cost,
                             incremental_roi, profit_per_1000_difference)
dr_p1 = res['p1_vs_p0_dr']
g, c = 0.40, 0.05
print('P1 vs P0, g=40%, c=$0.05:')
print('  dProfit =', round(delta_profit(g, dr_p1, c, 1.0, 0.0), 6),
      '| total =', round(12800 * delta_profit(g, dr_p1, c, 1.0, 0.0), 2))
print('  profit/1000 =', round(profit_per_1000(g, dr_p1, 1.0, c), 2),
      '| ROI =', round(roi(g, dr_p1, 1.0, c), 4), '| c* =', round(breakeven_cost(g, dr_p1, 1.0), 4))
print('  ROI at c=0:', roi(g, dr_p1, 1.0, 0.0))
assert np.isnan(roi(g, dr_p1, 1.0, 0.0))
print('  same-budget incremental ROI:', incremental_roi(g, 0.0, c, 0.2, 0.2),
      '| per-1000 diff:', profit_per_1000_difference(0.0, 0.2))
assert np.isnan(incremental_roi(g, 0.0, c, 0.2, 0.2))
assert profit_per_1000_difference(0.0, 0.2) == 0.0
"""),
        md("""
## 2. 四个商业问题的直接回答（g=40%, c=$0.05）
"""),
        code("""
print((ROOT / 'reports/phase7_profit_report.md').read_text(encoding='utf-8').split('## 三、')[0].split('## 二、')[1])
"""),
        md("""
## 3. 全量营销经济可行性（任务三；动作等价组去重展示）
"""),
        code("""
a = scen[(scen.scenario == 'A_full_marketing') & np.isclose(scen.g, g) & np.isclose(scen.c, c)]
a = a.drop_duplicates('equivalent_policy_group')
cols = ['strategy', 'q_a', 'delta_revenue', 'delta_cost', 'delta_profit', 'total_profit',
        'profit_per_1000_difference', 'marketing_roi_vs_p0', 'incremental_roi',
        'ci_low_profit', 'ci_high_profit']
display(a[cols].style.format({'q_a':'{:.0%}', 'delta_revenue':'{:+.4f}', 'delta_cost':'{:.4f}',
                              'delta_profit':'{:+.4f}', 'total_profit':'{:+.2f}',
                              'profit_per_1000_difference':'{:+.2f}',
                              'marketing_roi_vs_p0':'{:+.2f}', 'incremental_roi':'{:+.2f}',
                              'ci_low_profit':'{:+.4f}', 'ci_high_profit':'{:+.4f}'}))
display(Image(filename=str(ROOT / 'assets/fig41_strategy_contribution_profit.png'), width=980))
display(Image(filename=str(ROOT / 'assets/fig42_margin_cost_heatmap.png'), width=820))
"""),
        md("""
## 4. 有限预算策略三套基准（任务四）

- `P0`：执行营销是否值得；`B0`：精准筛选相对随机触达的价值；`B1`：个性化建模相对历史消费排序值多少钱。
- `q=100%` 时七种预算策略全部退化为 P1（数学断言已通过）。
"""),
        code("""
b20 = scen[(scen.scenario == 'B_budget') & np.isclose(scen.budget_share, 0.2) &
           np.isclose(scen.g, g) & np.isclose(scen.c, c)]
cols_b = ['strategy', 'baseline', 'comparison_type', 'delta_revenue', 'delta_cost',
          'delta_profit', 'total_profit', 'profit_per_1000_difference',
          'incremental_roi', 'ci_low_profit', 'ci_high_profit']
display(b20[cols_b].style.format({k:'{:+.4f}' for k in
        ['delta_revenue','delta_cost','delta_profit','ci_low_profit','ci_high_profit']} |
        {'total_profit':'{:+.2f}', 'profit_per_1000_difference':'{:+.2f}',
         'incremental_roi':'{:+.2f}'}))
display(Image(filename=str(ROOT / 'assets/fig43_reach_profit_curve.png'), width=900))
"""),
        md("""
## 5. 核心案例：B1 Top20% vs P1 全量发送（任务五）

`ΔR = +$0.02556253`，`Δq = −0.8`，故 `ΔΠ(B1,P1) = 0.02556253g + 0.8c`；12 组情景利润点估计全部为正，但收入差渐近与 Bootstrap 95% CI 均跨零，**未证非劣或等效**。
"""),
        code("""
display(top20[['g','c','send_count_change','send_cost_saving_per_customer','send_cost_saving',
               'delta_profit','total_profit_change','ci_low_profit_bootstrap','ci_high_profit_bootstrap']]
        .style.format({'send_cost_saving_per_customer':'{:.4f}','send_cost_saving':'{:.2f}',
                       'delta_profit':'{:+.4f}','total_profit_change':'{:+.2f}',
                       'ci_low_profit_bootstrap':'{:+.4f}','ci_high_profit_bootstrap':'{:+.4f}'}))
display(Image(filename=str(ROOT / 'assets/fig45_top20_vs_full.png'), width=980))
"""),
        md("""
## 6. 盈亏平衡分析（任务六）
"""),
        code("""
be_a = be[(be.scenario == 'A_full_marketing') & np.isclose(be.g, g)]
display(be_a[['strategy','delta_revenue','q_a','threshold_applicable','breakeven_cost',
              'breakeven_cost_ci_low','breakeven_cost_ci_high','point_estimate_state','reason']]
        .style.format({'delta_revenue':'{:+.4f}','breakeven_cost':'{:.4f}',
                       'breakeven_cost_ci_low':'{:.4f}','breakeven_cost_ci_high':'{:.4f}'}))
display(Image(filename=str(ROOT / 'assets/fig46_breakeven_cost.png'), width=980))
"""),
        md("""
## 7. 预算扩张与边际收益（任务七，探索性）

沿冻结 B1 历史消费排序逐档扩张；沿历史消费排序扩张时，边际收入点估计总体下降，覆盖率超过 20% 后各扩张区间估计不确定性较大，尚不足以确定最优触达比例（非严格单调递减）；不得据此重新学习最优阈值或宣称网格内最高点为总体最优预算。
"""),
        code("""
m = marg[(np.isclose(marg.g, g)) & (np.isclose(marg.c, c))]
display(m[['q_from','q_to','added_sends','new_history_mean','new_recency_mean',
           'marginal_revenue_per_send','ci_low_marginal_revenue','ci_high_marginal_revenue',
           'marginal_profit_per_send','new_purchases_t0','new_purchases_t1']]
        .style.format({'new_history_mean':'{:.2f}','new_recency_mean':'{:.2f}',
                       'marginal_revenue_per_send':'{:+.4f}','ci_low_marginal_revenue':'{:+.4f}',
                       'ci_high_marginal_revenue':'{:+.4f}','marginal_profit_per_send':'{:+.4f}'}))
display(Image(filename=str(ROOT / 'assets/fig44_budget_marginal_returns.png'), width=980))
"""),
        md("""
## 8. 模型建设的经济价值上限（任务八）

`F* = N[g(V_model − V_B1) − c(q_model − q_B1)]`；同预算下 `F* = Ng(V_model − V_B1)`。
三个候选模型相对 B1 的收入差均为负，当前保留样本的收益点估计尚不足以支持新增模型投入。
"""),
        code("""
display(inv[(np.isclose(inv.g, g)) & (np.isclose(inv.c, c))]
        [['strategy','delta_revenue','delta_profit','f_star_total','f_star_ci_low','f_star_ci_high',
          'affordable_fixed_cost_point','verdict']]
        .style.format({'delta_revenue':'{:+.4f}','delta_profit':'{:+.4f}',
                       'f_star_total':'{:+,.2f}','f_star_ci_low':'{:+,.2f}','f_star_ci_high':'{:+,.2f}',
                       'affordable_fixed_cost_point':'{:,.2f}'}))
display(Image(filename=str(ROOT / 'assets/fig47_model_investment_value.png'), width=900))
"""),
        md("""
## 9. Phase 7.1 指标基准自检与三层商业建议

- **指标基准自检**：策略自身比较利润差与每千封差为 0、增量 ROI 为 `N/A`；同预算成本临界点不适用；100% 预算策略全部归入 P1 等价组；可承担非负固定投入下限为 0。
- **三层建议**：①当前可实施：保留统一男士邮件作为全量基准、预算受限优先历史消费排序、暂缓复杂个性化系统；②需进一步验证：B1 Top20% 与全量营销贡献利润差异、扩张边际收益、内容偏好长期价值；③下一轮随机实验见 `docs/next_experiment_proposal.md`（平行组 ITT、实验前分层、事前非劣界值、护栏指标与独立臂样本量规划）。

**停止条件**：Phase 7.1 完成后停在独立评审，不进入 Phase 8，不上传 GitHub，不修改测试集策略。
"""),
        code("""
self_cmp = scen[(scen.scenario == 'B_budget') & (scen.strategy == 'B1__q20') &
                (scen.baseline == 'B1') & np.isclose(scen.g, g) & np.isclose(scen.c, c)].iloc[0]
assert self_cmp.delta_revenue == 0 and self_cmp.delta_profit == 0
assert self_cmp.profit_per_1000_difference == 0 and np.isnan(self_cmp.incremental_roi)
assert set(scen[scen.strategy.str.endswith('__q100')].equivalent_policy_group) == {scen.loc[scen.strategy == 'P1', 'equivalent_policy_group'].iloc[0]}
assert (inv.affordable_fixed_cost_point == 0).all()
print('Phase 7.1 metric baseline assertions: PASS')
print('Frozen hashes unchanged check:')
for k, v in res['frozen_sha256'].items():
    import hashlib
    actual = hashlib.sha256((ROOT / 'reports' / k).read_bytes()).hexdigest()
    assert actual == v, k
    print(' ', k, 'OK')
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
