"""Generate and execute notebooks/05A_baseline_modeling.ipynb with real outputs."""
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

OUT = ROOT / "notebooks" / "05A_baseline_modeling.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    cells = [
        md("""
# 05A 特征工程、交叉验证与基础增量响应建模（Phase 5A / 5A.1 修正版）

**数据纪律**：仅使用锁定的开发集 `n=51,200`（463 次购买、7,521 次访问、$52,702.72 收入）；独立测试集 12,800 行 / 115 次购买封存至 Phase 6，不参与任何特征、阈值、超参数与效果计算。
**处理编码**：`0=No E-Mail / 1=Mens E-Mail / 2=Womens E-Mail`；目标 `visit / conversion / spend`，其中 spend 为最终主要商业目标。
**交叉验证（5A.1 严格嵌套修正）**：开发集内 `StratifiedKFold(5, shuffle=True, random_state=42)`，分层 `segment × conversion`；内层 3 折的每一折仅在**内层训练集**独立拟合标准化、分位点、One-Hot、样条结点；选定超参数后在**完整外层训练集**重拟合预处理器与模型，再预测外层验证折。M1/M2 单臂模型使用普通特征矩阵，无重复处理交互列。
**特征版本（5A.1 去重统一）**：A/B/C 渠道口径统一为完整 channel one-hot；C 移除与样条线性冗余的原始连续项，其余控制变量与 A 一致，全部满秩无重复列。
**模型与基准**：M-1 实验分组均值基准、M0 历史消费排序、M1 自然购买概率、M2 营销响应概率、M3 L2 正则化 Logistic 交互模型、M4 Ridge 收入交互模型（alpha 网格扩展至 100000）；Feature Set A/B/C 对照连续/对数/五分位/样条四种历史消费表示。
**评价分层**：事实预测（对比 M-1 基准）→ 增量估计合理性（OOF 平均增量 vs 实验均值差、折间稳定性、全局+折内分位校准与 Top20−Bottom20 差异及折间方向）→ 因果排序与策略评价（Phase 5B / 6）。
**纪律**：不以事实预测 AUC 直接选增量模型；OOF 为策略开发期证据，非个体已观测因果效应；不提前解锁测试集。
"""),
        code("""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / 'src'))
from features import FEATURE_VERSIONS, FORBIDDEN_FEATURES, FeatureBuilder, load_dev_frame

dev = load_dev_frame()
fold_idx = pd.read_csv(ROOT / 'data/processed/dev_fold_indices.csv')
fold_sum = pd.read_csv(ROOT / 'reports/phase5a_fold_summary.csv')
oof = pd.read_parquet(ROOT / 'reports/phase5a_oof_predictions.parquet')
metrics = pd.read_csv(ROOT / 'reports/phase5a_model_metrics.csv')
diag = pd.read_csv(ROOT / 'reports/phase5a_incrementality_diagnostics.csv')
params = pd.read_csv(ROOT / 'reports/phase5a_selected_parameters.csv')

print('dev:', len(dev), 'purchases:', int(dev.conversion.sum()), 'OOF rows:', len(oof))
print('OOF combinations:', oof.groupby(['model_name', 'feature_version', 'target']).ngroups)
print('Fold indices unique row_id:', fold_idx.row_id.is_unique, '| folds:', sorted(fold_idx.fold_id.unique()))
"""),
        md("""
## 1. 五折分层划分与特征工程红线

分层变量 `segment × conversion` 保证每折三组购买事件相对均衡；所有数据学习变换仅在训练折拟合，特征矩阵禁止包含结果变量与 row_id。
"""),
        code("""
display(fold_sum[['fold_id', 'n_val', 'n_val_T0', 'n_val_T1', 'n_val_T2',
                  'conv_val_T0', 'conv_val_T1', 'conv_val_T2', 'conv_val_total']])
fb = FeatureBuilder('B').fit(dev.iloc[:40000])
X = fb.transform(dev.iloc[40000:40010])
print('Feature Set B columns:', X.columns.tolist())
print('Forbidden columns present:', FORBIDDEN_FEATURES.intersection(X.columns))
display(Image(filename=str(ROOT / 'assets/fig18_dev_folds_distribution.png'), width=980))
"""),
        md("""
## 2. 事实结果预测评价（仅用实际接受处理的对应预测值）

Visit / Conversion 关注 PR-AUC、Log Loss、Brier 与概率校准；Spend 关注 MAE、RMSE、平均预测偏差与负收入预测比例。Ridge 保留未截断原始预测，非负截断仅作敏感性对照。
"""),
        code("""
cols_bin = ['model_name', 'feature_version', 'target', 'actual_rate', 'roc_auc',
            'average_precision', 'log_loss', 'brier_score']
display(metrics[metrics.target != 'spend'][cols_bin].style.format({
    'actual_rate': '{:.5f}', 'roc_auc': '{:.4f}', 'average_precision': '{:.4f}',
    'log_loss': '{:.5f}', 'brier_score': '{:.5f}'}))
cols_sp = ['model_name', 'feature_version', 'target', 'actual_mean', 'pred_mean',
           'mae', 'rmse', 'mean_pred_bias', 'negative_pred_fraction',
           'negative_pred_min', 'clipped_mae', 'clipped_rmse']
display(metrics[metrics.target == 'spend'][cols_sp].style.format({
    'actual_mean': '{:.4f}', 'pred_mean': '{:.4f}', 'mae': '{:.4f}',
    'rmse': '{:.4f}', 'mean_pred_bias': '{:+.4f}', 'negative_pred_fraction': '{:.4f}',
    'negative_pred_min': '{:.2f}', 'clipped_mae': '{:.4f}', 'clipped_rmse': '{:.4f}'}))
display(Image(filename=str(ROOT / 'assets/fig19_pr_and_calibration.png'), width=980))
display(Image(filename=str(ROOT / 'assets/fig20_spend_error_negative_diagnostics.png'), width=980))
"""),
        md("""
## 3. 增量估计诊断：OOF 平均增量 vs 开发集实验均值差

事实预测能力不等于增量识别能力。此处比较 OOF 平均预测增量与开发集实验均值差，并检查各折稳定性与分布。
"""),
        code("""
cal = diag[diag.section == 'ate_calibration']
display(cal[['model_name', 'feature_version', 'target', 'comparison',
             'predicted_mean', 'actual_ate', 'bias', 'fold_mean_sd', 'fold_min', 'fold_max']]
        .style.format({'predicted_mean': '{:+.5f}', 'actual_ate': '{:+.5f}',
                       'bias': '{:+.5f}', 'fold_mean_sd': '{:.5f}',
                       'fold_min': '{:+.5f}', 'fold_max': '{:+.5f}'}))
display(Image(filename=str(ROOT / 'assets/fig22_oof_ate_vs_experimental.png'), width=980))
display(Image(filename=str(ROOT / 'assets/fig21_three_arm_uplift_distribution.png'), width=980))
"""),
        md("""
## 4. 折间与特征版本稳定性、分箱校准

比较 A（对数）/ B（五分位分段 + 业务衍生）/ C（样条）三种历史消费表示下的 OOF 增量一致性与折间波动；Conversion/Spend 分箱同时展示实际事件数与置信区间。
"""),
        code("""
display(Image(filename=str(ROOT / 'assets/fig23_fold_and_version_stability.png'), width=980))
st = diag[diag.section == 'feature_version_stability']
display(st[st.target == 'spend'][['model_family', 'target', 'version_a', 'version_b',
                                  'tau', 'pearson_r', 'mean_diff']].head(12))
bc = diag[diag.section == 'bin_calibration']
display(bc[(bc.model_name == 'M4_RidgeInteract_A_spend') & (bc.comparison == 'Mens-No E-Mail')]
        [['bin', 'n', 'n_hi', 'n_lo', 'events_hi', 'events_lo',
          'predicted_uplift', 'actual_uplift', 'ci_low', 'ci_high']]
        .style.format({'predicted_uplift': '{:+.4f}', 'actual_uplift': '{:+.4f}',
                       'ci_low': '{:+.4f}', 'ci_high': '{:+.4f}'}))
"""),
        md("""
## 5. 排序基准与阶段纪律

M0（历史消费排序）/ M1（自然购买概率）/ M2（营销响应概率）为传统运营与响应排序基准；与增量模型的排序差异为开发集描述性诊断，不构成策略效果评价。
"""),
        code("""
rb = diag[diag.section == 'ranking_benchmark']
display(rb[rb.top_pct == 20][['model_name', 'top_pct', 'n_top', 'top_cvr', 'top_rpu',
                              'top_conversions', 'overall_cvr', 'overall_rpu']]
        .style.format({'top_cvr': '{:.5f}', 'top_rpu': '{:.4f}',
                       'overall_cvr': '{:.5f}', 'overall_rpu': '{:.4f}'}))
print('Selected parameters rows:', len(params), '| C grid:', sorted(params[params.param_name == 'C'].param_value.unique()),
      '| alpha grid:', sorted(params[params.param_name == 'alpha'].param_value.unique()))
print('M-1 分组均值基准（全 OOF）：')
display(pd.read_csv(ROOT / 'reports/phase5a_1_benchmark_comparison.csv'))
print('Top20%−Bottom20% 实际增量差（全局 vs 折内分位）：')
tb = pd.read_csv(ROOT / 'reports/phase5a_1_calibration_extended.csv')
tb = tb[(tb.section == 'top_bottom_gap') & (tb.target == 'spend') & (tb.comparison == 'Mens-No E-Mail')]
display(tb[['model_name', 'mode', 'bottom_actual_uplift', 'top_actual_uplift',
            'gap_top_minus_bottom', 'gap_ci_low', 'gap_ci_high', 'n_folds_positive_gap']])
print('Phase 5A.1 discipline: OOF evidence only; test set 12,800 untouched; no strategy ranking / ROI.')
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
