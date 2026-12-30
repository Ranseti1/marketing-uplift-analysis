"""Generate and execute notebooks/05B_uplift_modeling.ipynb with real outputs."""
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

import nbformat as nbf  # noqa: E402
from nbclient import NotebookClient  # noqa: E402

OUT = ROOT / "notebooks" / "05B_uplift_modeling.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    cells = [
        md("""
# 05B 增量模型比较、开发集策略价值评价与 5B.1 稳定性/策略差异诊断

**数据纪律**：仅锁定开发集 `n=51,200`（463 次购买、$52,702.72 收入）；独立测试集 12,800 行 / 115 次购买封存至 Phase 6，不参与任何训练、选择或效果评价。
**核心研究问题**：在有限购买事件与弱预测信号条件下，部分正则化、非线性模型、独立处理组模型与两阶段收入模型能否改善客户营销增量识别能力？个性化内容选择能否超过「统一发送男士邮件」强基准？这些个性化策略究竟改变了多少人的营销决策？
**模型**：M4-P 部分正则化收入交互、M5 浅层 HGB S-Learner、M6-L/M6-T T-Learner、M7-A/B/C Two-Part 收入模型；统一输出三动作潜在结果与三种增量。
**评价**：事实预测对比 M-1 分组均值基准；二元 Uplift/Qini/AUUC 与 Top20%/Top50%（全局 + 折内百分位敏感性）；IPW/DR 多处理策略价值（P0–P6，配对差值 95% CI）；相对 P1 决策变化与相关购买事件；3 组种子**完整流程重训**稳定性（Phase 5B.1 修复）。
**纪律**：开发集 OOF 属于策略开发期诊断，不作为独立测试结果；禁止实际 ROI 与成本优化，禁止宣布最终最优方案。
"""),
        code("""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / 'src'))
from features import load_dev_frame

dev = load_dev_frame()
oof = pd.read_parquet(ROOT / 'reports/phase5b_oof_predictions.parquet')
fact = pd.read_csv(ROOT / 'reports/phase5b_model_metrics.csv')
uplift = pd.read_csv(ROOT / 'reports/phase5b_uplift_metrics.csv')
policy = pd.read_csv(ROOT / 'reports/phase5b_policy_values.csv')
stab = pd.read_csv(ROOT / 'reports/phase5b_1_stability_summary.csv')
disagree = pd.read_csv(ROOT / 'reports/phase5b_1_policy_disagreement.csv')
fold_rank = pd.read_csv(ROOT / 'reports/phase5b_1_fold_ranking.csv')
grid = pd.read_csv(ROOT / 'reports/phase5a_1_tuning_grid.csv')
m1 = pd.read_csv(ROOT / 'reports/phase5a_1_m1_baseline_metrics.csv')
m1 = m1[m1.fold_id == -1].set_index('target')

print('dev:', len(dev), 'purchases:', int(dev.conversion.sum()),
      '| OOF rows:', len(oof), '| model-target combos:', oof.groupby(['model_name','target']).ngroups)
print('models:', sorted(oof.model_name.unique().tolist()))
"""),
        md("""
## 1. 事实预测 vs M-1 分组均值基准

M-1 仅使用训练折各营销组结果均值（不看任何客户特征）。所有复杂模型必须与它对比，才能回答「机器学习到底带来多少额外预测信息」。
"""),
        code("""
display(pd.read_csv(ROOT / 'reports/phase5a_1_benchmark_comparison.csv')
        .style.format({'m1_arm_mean': '{:.6f}', 'model_value': '{:.6f}',
                       'abs_improvement': '{:+.6f}', 'relative_improvement_pct': '{:+.4f}'}))
cols = ['model_name','target','roc_auc','average_precision','log_loss','brier_score','mae','rmse','mean_pred_bias','negative_pred_fraction']
display(fact[cols].style.format({'roc_auc':'{:.4f}','average_precision':'{:.5f}','log_loss':'{:.5f}',
                                 'brier_score':'{:.6f}','mae':'{:.4f}','rmse':'{:.4f}',
                                 'mean_pred_bias':'{:+.5f}','negative_pred_fraction':'{:.4f}'}))
display(Image(filename=str(ROOT / 'assets/fig24_factual_vs_m1_benchmark.png'), width=980))
"""),
        md("""
## 2. 扩展正则化网格与 M4-P 部分正则化

5A.1 已将 Ridge alpha 网格扩展至 100000 并修正嵌套预处理；M4-P 进一步不惩罚截距与营销主效应，仅对客户特征与处理交互施加 L2 惩罚。
"""),
        code("""
display(Image(filename=str(ROOT / 'assets/fig25_alpha_grid_and_partial_ridge.png'), width=980))
print('M4-P 训练折处理信号（五折均值）：')
sig = pd.read_csv(ROOT / 'reports/phase5b_1_treatment_signal.csv')
display(sig[sig.model_name == 'M5_HGB_spend'][['fold_id','mean_tau_mens','share_tau_mens_nonzero']])
"""),
        md("""
## 3. Uplift / Qini 曲线与 AUUC（二元处理子样本）

对 `T ∈ {0, t_hi}` 子样本按 OOF 预测增量降序排序；`Uplift(k)=(mean_hi(k)-mean_lo(k))*k`，`Qini(k)=Uplift(k)-ATE*k`，`AUUC=mean(Qini)/N`（随机基线为 0）。不把三动作直接塞进二元评价函数。
"""),
        code("""
display(Image(filename=str(ROOT / 'assets/fig26_uplift_and_qini_curves.png'), width=980))
display(Image(filename=str(ROOT / 'assets/fig27_auuc_and_topk_uplift.png'), width=980))
cols_u = ['model_name','comparison','ate','auuc','top20_actual_uplift','top20_ci_low','top20_ci_high','top50_actual_uplift']
display(uplift[uplift.target == 'spend'][cols_u]
        .style.format({'ate':'{:+.4f}','auuc':'{:+.4f}','top20_actual_uplift':'{:+.4f}',
                       'top20_ci_low':'{:+.4f}','top20_ci_high':'{:+.4f}','top50_actual_uplift':'{:+.4f}'}))
"""),
        md("""
## 4. 多处理策略价值：IPW 与 DR（开发集 OOF 诊断）

随机实验分配概率已知为 1/3；DR 统一使用交叉拟合评价模型 `M4-P_A_spend`（另以 `M7-A_TwoPart` 作敏感性）。所有个性化策略必须与 P1（全部发送男士邮件）强基准比较，并使用同一批客户上的配对差值 95% CI。
"""),
        code("""
display(Image(filename=str(ROOT / 'assets/fig28_policy_values_and_vs_p1.png'), width=980))
cols_p = ['model_name','strategy','action_share_T0','action_share_T1','action_share_T2',
          'v_ipw','v_dr','uplift_vs_p0_dr','excess_vs_p1_dr','ci_low_vs_p1','ci_high_vs_p1',
          'n_matched','n_matched_conversions','v_ipw_minus_dr']
display(policy[cols_p].style.format({c:'{:+.4f}' for c in
        ['v_ipw','v_dr','uplift_vs_p0_dr','excess_vs_p1_dr','ci_low_vs_p1','ci_high_vs_p1','v_ipw_minus_dr']}))
"""),
        md("""
## 5. 三组随机种子稳定性诊断（Phase 5B.1 完整流程重训修复）

每个种子（42 / 2024 / 7）独立划分五折、在训练折独立拟合第一阶段购买概率与特征预处理器、独立拟合第二阶段，禁止跨种子复用 5A OOF；固定超参数，不筛选表现最好的种子。修复前旧实现复用第一阶段概率，使 M7-A 的 τ 相关虚高至 0.9994；修复后降至 0.8816。
"""),
        code("""
display(Image(filename=str(ROOT / 'assets/fig30_stability_before_after.png'), width=980))
display(stab[['model_name','tau_pearson_mean','tau_spearman_mean','top20_jaccard_mean',
              'action_agreement_p5_mean','action_agreement_p6_mean',
              'v_dr_p6_mean','v_dr_p6_sd','top_bottom_gap_mean']]
        .style.format({'tau_pearson_mean':'{:.4f}','tau_spearman_mean':'{:.4f}',
                       'top20_jaccard_mean':'{:.4f}','action_agreement_p5_mean':'{:.4f}',
                       'action_agreement_p6_mean':'{:.4f}','v_dr_p6_mean':'{:.4f}',
                       'v_dr_p6_sd':'{:.4f}','top_bottom_gap_mean':'{:+.4f}'}))
"""),
        md("""
## 6. 策略究竟改变了多少决策？等价性与折内排序敏感性（Phase 5B.1）

以 P1（全部发送男士邮件）为基准统计决策变化人数、相关实际购买事件与配对 DR 差值；动作相同的客户配对 DR 差严格为 0。28 行评估策略实际只有 15 种唯一动作向量；M7-A 的 P4 与 P5 因共用统一正消费均值而数学必然等价。
"""),
        code("""
display(Image(filename=str(ROOT / 'assets/fig31_decision_changes_and_purchase_events.png'), width=980))
display(Image(filename=str(ROOT / 'assets/fig32_policy_action_agreement_heatmap.png'), width=900))
cols_d = ['label','n_changed','share_changed','n_mens_to_womens','n_mens_to_none',
          'p1_actual_purchases_changed','candidate_actual_purchases_changed',
          'excess_vs_p1_dr','ci_low_vs_p1','ci_high_vs_p1','mean_dr_diff_changed']
display(disagree[cols_d].head(12).style.format({'share_changed':'{:.4f}','excess_vs_p1_dr':'{:+.4f}',
        'ci_low_vs_p1':'{:+.4f}','ci_high_vs_p1':'{:+.4f}','mean_dr_diff_changed':'{:+.4f}'}))
"""),
        md("""
### 6.1 折内排序敏感性（AUUC 扣除随机排序基准）

`Uplift(k)=(mean_hi(k)-mean_lo(k))*k`；`Qini(k)=Uplift(k)-ATE*k`；`AUUC=mean_{valid k}(Qini(k))/N`。完整保留全局 OOF 排序，同时报告折内百分位排名后合并 AUUC、各折独立 AUUC 按样本量加权、Top20%/Top50% 实际增量与折间方向一致性。
"""),
        code("""
cols_f = ['model_name','comparison','global_auuc','fold_percentile_auuc','fold_weighted_auuc',
          'global_top20_actual_uplift','fold_percentile_top20_actual_uplift','n_folds_positive_auuc','tie_share']
display(fold_rank[fold_rank.comparison == 'Mens-No E-Mail'][cols_f]
        .style.format({'global_auuc':'{:+.5f}','fold_percentile_auuc':'{:+.5f}',
                       'fold_weighted_auuc':'{:+.5f}','global_top20_actual_uplift':'{:+.3f}',
                       'fold_percentile_top20_actual_uplift':'{:+.3f}','tie_share':'{:.4f}'}))
print('Phase 5B.1 discipline: full-pipeline 3-seed stability; test set 12,800 untouched; no ROI / no final winner.')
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
