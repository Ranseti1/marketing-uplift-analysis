"""Phase 5A.1 corrections: M-1 group-mean benchmark, before/after audit, report.

Reads corrected Phase 5A outputs produced by src/baseline_models.py and the
independent snapshot in reports/phase5a_before_corrections/, then writes
reports/phase5a_1_corrections.md and supporting CSV/Parquet tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, mean_absolute_error, mean_squared_error,
                             roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_validation import make_folds  # noqa: E402
from features import ROOT, load_dev_frame  # noqa: E402

REPORTS = ROOT / "reports"
BEFORE = REPORTS / "phase5a_before_corrections"


def m1_group_mean_benchmark(dev: pd.DataFrame, fold_id: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """M-1: predict each arm's mean outcome from the outer training fold only."""
    rows, metric_rows = [], []
    targets = ["visit", "conversion", "spend"]
    for k in range(5):
        tr = dev.loc[fold_id != k]
        va = dev.loc[fold_id == k]
        for target in targets:
            means = {t: float(tr.loc[tr.t == t, target].mean()) for t in (0, 1, 2)}
            pred = va.t.map(means).to_numpy(dtype=float)
            y = va[target].to_numpy(dtype=float)
            rec = {"row_id": va.row_id.to_numpy(), "fold_id": k, "target": target,
                   "actual_treatment": va.t.to_numpy(), "actual_outcome": y,
                   "pred_m1": pred, "train_mean_T0": means[0],
                   "train_mean_T1": means[1], "train_mean_T2": means[2]}
            rows.append(pd.DataFrame(rec))
            m = {"model_name": "M-1_ArmMean", "feature_version": "none", "target": target,
                 "model_family": "M-1", "fold_id": k, "n": int(len(y)),
                 "actual_mean": float(y.mean()), "pred_mean": float(pred.mean())}
            if target != "spend":
                p = np.clip(pred, 1e-12, 1 - 1e-12)
                m.update({"roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
                          "average_precision": float(average_precision_score(y, p)) if y.sum() > 0 else np.nan,
                          "log_loss": float(log_loss(y, p, labels=[0, 1])),
                          "brier_score": float(brier_score_loss(y, p)),
                          "actual_rate": float(y.mean()), "mean_pred_prob": float(pred.mean()),
                          "n_positive": int(y.sum())})
            else:
                m.update({"mae": float(mean_absolute_error(y, pred)),
                          "rmse": float(np.sqrt(mean_squared_error(y, pred))),
                          "mean_pred_bias": float(np.mean(pred - y)),
                          "negative_pred_fraction": 0.0,
                          "negative_pred_min": 0.0, "negative_pred_max": 0.0})
            metric_rows.append(m)
    oof = pd.concat(rows, ignore_index=True)
    # Overall OOF metrics across all 51,200 rows (primary benchmark for comparison)
    overall = []
    for target in targets:
        s = oof[oof.target == target]
        y, pred = s.actual_outcome.to_numpy(dtype=float), s.pred_m1.to_numpy(dtype=float)
        m = {"model_name": "M-1_ArmMean", "feature_version": "none", "target": target,
             "model_family": "M-1", "fold_id": -1, "n": int(len(y)),
             "actual_mean": float(y.mean()), "pred_mean": float(pred.mean())}
        if target != "spend":
            p = np.clip(pred, 1e-12, 1 - 1e-12)
            m.update({"roc_auc": float(roc_auc_score(y, p)),
                      "average_precision": float(average_precision_score(y, p)),
                      "log_loss": float(log_loss(y, p, labels=[0, 1])),
                      "brier_score": float(brier_score_loss(y, p)),
                      "actual_rate": float(y.mean()), "mean_pred_prob": float(pred.mean()),
                      "n_positive": int(y.sum())})
        else:
            m.update({"mae": float(mean_absolute_error(y, pred)),
                      "rmse": float(np.sqrt(mean_squared_error(y, pred))),
                      "mean_pred_bias": float(np.mean(pred - y)),
                      "negative_pred_fraction": 0.0,
                      "negative_pred_min": 0.0, "negative_pred_max": 0.0})
        overall.append(m)
    metrics = pd.DataFrame(metric_rows + overall)
    assert len(oof) == 3 * len(dev)
    assert oof.groupby(["row_id", "target"]).ngroups == 3 * len(dev)
    oof.to_parquet(REPORTS / "phase5a_1_m1_baseline_oof.parquet", index=False)
    metrics.to_csv(REPORTS / "phase5a_1_m1_baseline_metrics.csv", index=False, encoding="utf-8-sig")
    return oof, metrics


def before_after_table() -> pd.DataFrame:
    old = pd.read_csv(BEFORE / "phase5a_model_metrics.csv")
    new = pd.read_csv(REPORTS / "phase5a_model_metrics.csv")
    keys = ["model_name", "feature_version", "target"]
    cols = ["roc_auc", "average_precision", "log_loss", "brier_score",
            "mae", "rmse", "negative_pred_fraction", "mean_pred_bias"]
    m = old.merge(new, on=keys, suffixes=("_before", "_after"), how="outer")
    rows = []
    for r in m.itertuples():
        for c in cols:
            a, b = getattr(r, c + "_before", np.nan), getattr(r, c + "_after", np.nan)
            if pd.isna(a) and pd.isna(b):
                continue
            rows.append({"model_name": r.model_name, "feature_version": r.feature_version,
                         "target": r.target, "metric": c,
                         "before": a, "after": b, "delta_after_minus_before": b - a})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "phase5a_1_before_after.csv", index=False, encoding="utf-8-sig")
    return out


def _fmt(x, nd=5):
    return "—" if pd.isna(x) else f"{x:.{nd}f}"


def main() -> None:
    dev = load_dev_frame()
    fold_id, _ = make_folds(dev, save=False)
    m1_oof, m1_metrics = m1_group_mean_benchmark(dev, fold_id)
    ba = before_after_table()

    metrics = pd.read_csv(REPORTS / "phase5a_model_metrics.csv")
    diag = pd.read_csv(REPORTS / "phase5a_incrementality_diagnostics.csv")
    ext = pd.read_csv(REPORTS / "phase5a_1_calibration_extended.csv")
    grid = pd.read_csv(REPORTS / "phase5a_1_tuning_grid.csv")
    fa = pd.read_csv(REPORTS / "phase5a_1_feature_audit.csv")
    params = pd.read_csv(REPORTS / "phase5a_selected_parameters.csv")
    old_params = pd.read_csv(BEFORE / "phase5a_selected_parameters.csv")

    # M-1 comparison vs representative models
    comp_rows = []
    for target, model in [("visit", "M3_LogitInteract_C_visit"),
                          ("conversion", "M3_LogitInteract_B_conversion"),
                          ("spend", "M4_RidgeInteract_A_spend"),
                          ("spend", "M4_RidgeInteract_B_spend"),
                          ("spend", "M4_RidgeInteract_C_spend")]:
        r1 = m1_metrics[(m1_metrics.target == target) & (m1_metrics.fold_id == -1)].iloc[0]
        r2 = metrics[metrics.model_name == model].iloc[0]
        if target == "spend":
            base = r1["rmse"]
            val = r2["rmse"]
        else:
            base = r1["log_loss"]
            val = r2["log_loss"]
        comp_rows.append({"target": target, "metric": "RMSE" if target == "spend" else "Log Loss",
                          "m1_arm_mean": base, "model_name": model, "model_value": val,
                          "abs_improvement": base - val,
                          "relative_improvement_pct": (base - val) / base * 100})
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(REPORTS / "phase5a_1_benchmark_comparison.csv", index=False, encoding="utf-8-sig")

    # Grid boundary hits
    bound = grid.groupby(["model_name", "param_name"]).agg(
        n_candidates=("param_value", "size"),
        boundary_hits=("is_grid_boundary", "sum"),
        selected=("selected", "sum"),
        selected_values=("param_value", lambda s: ";".join(str(x) for x in s[grid.loc[s.index, "selected"]])),
    ).reset_index()
    bound.to_csv(REPORTS / "phase5a_1_grid_boundary_summary.csv", index=False, encoding="utf-8-sig")

    # Top/Bottom gap summary (spend Mens-No E-Mail, both modes)
    tb = ext[ext.section == "top_bottom_gap"]
    tb_spend = tb[(tb.target == "spend") & (tb.comparison == "Mens-No E-Mail")]

    lines = []
    A = lines.append
    A("# Phase 5A.1 基础框架修正与对照报告")
    A("")
    A("**依据**：Codex「Hillstrom营销增量分析」对话框 2026-12-25 16:29 UTC 对 Phase 5A 的有条件通过评审与 Phase 5A.1 任务书。")
    A("**数据纪律**：仅锁定开发集 `n=51,200`（463 次购买），独立测试集 12,800 行 / 115 次购买保持封存；修正前后结果独立保留，修正前快照位于 `reports/phase5a_before_corrections/`。")
    A("")
    A("## 1. 修正清单与落地位置")
    A("")
    A("| 编号 | 问题 | 修正措施 | 代码/产物 |")
    A("|---|---|---|---|")
    A("| P0-1 | 内层 3 折调参前已在整个外层训练集拟合预处理器，内层验证集参与标准化/分位点/样条结点估计 | 内层每折仅在**内层训练集**独立 `fit(FeatureBuilder)`；参数选定后在**完整外层训练集**重拟合预处理器与模型，再预测外层验证折 | `src/features.py`、`src/baseline_models.py` |")
    A("| P0-2 | Ridge `alpha` 15/15 命中网格上界 1000 | 扩展至 `0.1/1/10/100/1000/3000/10000/30000/100000`；保存全部候选参数的 CV 误差与边界命中 | `reports/phase5a_1_tuning_grid.csv`、`phase5a_1_grid_boundary_summary.csv` |")
    A("| P1-1 | Feature C 同时含 `is_multichannel` 与 `channel_Multichannel`，且保留与样条线性冗余的原始 `recency_z` | 统一 A/B/C 渠道口径为完整 channel one-hot（Web 参考），移除 `is_multichannel`；C 移除原始连续项，其余控制变量与 A 完全一致；增加重复列/常量列/矩阵秩审计 | `src/features.py`、`phase5a_1_feature_audit.csv` |")
    A("| P1-2 | M1/M2 单臂模型构建了常量处理变量与重复处理交互特征 | 单臂模型直接用普通特征矩阵 `X`，无处理交互设计 | `src/baseline_models.py` |")
    A("| P1-3 | M0/M1/M2 OOF 排序分数未持久化 | 保存宽表 `reports/phase5a_baseline_rankings.parquet`（含 `history_score`/`natural_conversion_score`/`mens_response_score`/`womens_response_score`） | `reports/phase5a_baseline_rankings.parquet` |")
    A("| 新增 | 缺少「仅用分组均值」的事实预测基准 | 新增 M-1：按训练折各营销组结果均值预测，比较 Visit/Conversion Log Loss 与 Spend RMSE | `phase5a_1_m1_baseline_oof.parquet`、`phase5a_1_m1_baseline_metrics.csv` |")
    A("| 新增 | 增量排序分组受折间尺度影响，缺少 Top20−Bottom20 区间与折间方向 | 同时保留全局 OOF 分位数与折内独立分位数，增加 Top20%/Bottom20% 实际增量差、95% CI 与折间方向一致性 | `phase5a_1_calibration_extended.csv` |")
    A("")
    A("## 2. 特征矩阵审计（消除重复编码与线性冗余）")
    A("")
    A("| 版本 | 列数 | 完全重复列对 | 常量列 | 数值秩 | 线性依赖数 | 最小归一奇异值 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for r in fa.itertuples():
        A(f"| {r.feature_version} | {r.n_features} | {len(r.duplicate_column_pairs)} | {len(r.constant_columns)} "
          f"| {r.numeric_rank} | {r.linear_dependence_count} | {r.min_singular_ratio:.5f} |")
    A("")
    A("A/B/C 均统一包含 `channel_Phone`、`channel_Multichannel`、`zip_Urban`、`zip_Rural`；A 与 C 的其余客户控制变量完全一致，差异仅在于 A 的连续线性项 vs C 的 B-spline 基函数，因此 A/C 对照可归因于非线性表示。")
    A("")
    A("## 3. M-1 实验分组均值基准：复杂模型到底带来多少事实预测改善？")
    A("")
    A("M-1 完全不看客户特征，仅用每个外层训练折中对应营销组的结果均值作为折外预测。")
    A("")
    A("| 目标 | 指标 | M-1 分组均值 | 代表性模型 | 绝对改善 | 相对改善 |")
    A("|---|---|---:|---|---:|---:|")
    for r in comp.itertuples():
        A(f"| {r.target} | {r.metric} | {r.m1_arm_mean:.6f} | {r.model_name} = {r.model_value:.6f} "
          f"| {r.abs_improvement:+.6f} | {r.relative_improvement_pct:+.4f}% |")
    A("")
    A("**解读**：分类目标仅获得个位数百分比的 Log Loss 改善；收入预测 RMSE 的改善幅度极小（不足 0.01%）。这说明当前实验前客户特征对**事实消费金额**的额外预测能力非常有限，后续必须区分事实预测能力与增量排序能力，并以策略价值评价判断是否值得投入个性化。")
    A("")
    A("## 4. 扩展 Ridge 正则化网格与边界命中")
    A("")
    A("| 模型族 | 候选数/折 | 命中边界的候选参数组合数 | 五折选中值 |")
    A("|---|---:|---:|---|")
    for fam in ["M4_RidgeInteract_A_spend", "M4_RidgeInteract_B_spend", "M4_RidgeInteract_C_spend"]:
        b = bound[bound.model_name == fam].iloc[0]
        p = params[params.model_name == fam].sort_values("fold_id").param_value.tolist()
        A(f"| {fam} | {int(b.n_candidates)} | {int(b.boundary_hits)} | {', '.join(str(int(x)) for x in p)} |")
    A("")
    A("完整候选参数 CV 误差与边界标记见 `phase5a_1_tuning_grid.csv`。")
    A("")
    A("## 5. 修正前后结果对照（严禁为追求旧结果一致而保留错误流程）")
    A("")
    A("修正同时改变了三处影响数值的因素：嵌套预处理、扩展 alpha 网格、统一渠道与去冗余特征。以下列出关键指标变化，完整表格见 `phase5a_1_before_after.csv`。")
    A("")
    key_models = ["M3_LogitInteract_A_visit", "M3_LogitInteract_C_visit",
                  "M3_LogitInteract_B_conversion", "M4_RidgeInteract_A_spend",
                  "M4_RidgeInteract_C_spend"]
    A("| 模型 | 指标 | 修正前 | 修正后 | 差值（后−前） |")
    A("|---|---|---:|---:|---:|")
    for r in ba.itertuples():
        if r.model_name in key_models and r.metric in ("log_loss", "rmse", "average_precision"):
            A(f"| {r.model_name} ({r.feature_version}) | {r.metric} | {_fmt(r.before)} | "
              f"{_fmt(r.after)} | {r.delta_after_minus_before:+.6f} |")
    A("")
    A("参数变化（五折选中值）：")
    A("")
    for name in sorted(set(old_params.model_name) | set(params.model_name)):
        o = old_params[old_params.model_name == name].sort_values("fold_id").param_value.tolist()
        n = params[params.model_name == name].sort_values("fold_id").param_value.tolist()
        A(f"- `{name}`：修正前 `{o}` → 修正后 `{n}`")
    A("")
    A("## 6. OOF 增量校准：全局分位数 vs 折内分位数，Top20%−Bottom20% 差异与折间方向")
    A("")
    A("以主要商业目标 Spend（Mens−No E-Mail）为例，同时保留两种分组口径：")
    A("")
    A("| 模型 | 分组口径 | 预测最低20%实际增量 | 预测最高20%实际增量 | Top−Bottom 差 | 95% CI | 折间正向数 |")
    A("|---|---|---:|---:|---:|---|---:|")
    for r in tb_spend.itertuples():
        A(f"| {r.model_name} | {r.mode} | {r.bottom_actual_uplift:+.4f} | {r.top_actual_uplift:+.4f} "
          f"| {r.gap_top_minus_bottom:+.4f} | [{r.gap_ci_low:+.4f}, {r.gap_ci_high:+.4f}] "
          f"| {r.n_folds_positive_gap}/{r.n_folds_evaluated} |")
    A("")
    visit_tb = tb[(tb.target == "visit") & (tb.comparison == "Mens-No E-Mail")]
    if len(visit_tb):
        A("Visit（Mens−No E-Mail）同样保留两种口径：")
        A("")
        A("| 模型 | 分组口径 | 最低20%实际增量 | 最高20%实际增量 | Top−Bottom 差 | 95% CI | 折间正向数 |")
        A("|---|---|---:|---:|---:|---|---:|")
        for r in visit_tb.itertuples():
            A(f"| {r.model_name} | {r.mode} | {r.bottom_actual_uplift:+.4f} | {r.top_actual_uplift:+.4f} "
              f"| {r.gap_top_minus_bottom:+.4f} | [{r.gap_ci_low:+.4f}, {r.gap_ci_high:+.4f}] "
              f"| {r.n_folds_positive_gap}/{r.n_folds_evaluated} |")
        A("")
    A("**结论纪律**：两种分组口径下最高增量组的实际增量均未稳定高于最低组；这不等于模型具有反向排序能力，也不等于特征完全无增量信息。更准确的结论是：**当前线性基础模型在开发集折外评价中，尚未展现出稳定识别高收入增量客群的能力**。")
    A("")
    A("## 7. 进入 Phase 5B 的口径调整")
    A("")
    A("- Phase 5B 所有模型输出统一三动作 `mu_control / mu_mens / mu_womens` 与 `tau_mens / tau_womens / tau_mens_vs_womens`。")
    A("- 增量排序评价同时报告全局 OOF 分位数与折内分位数，并附 Top20%−Bottom20% 差值、置信区间与折间方向一致性。")
    A("- 事实预测必须对比 M-1 分组均值基准；策略价值必须对比「全部发送男士邮件」这一强基准。")
    A("- 修正后主产物已覆盖 `phase5a_oof_predictions.parquet` 等文件；修正前快照独立保留于 `reports/phase5a_before_corrections/`。")
    A("")
    (REPORTS / "phase5a_1_corrections.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Phase 5A.1 corrections report written:", REPORTS / "phase5a_1_corrections.md")
    print(comp.to_string(index=False))
    print("--- Top/Bottom gap (Spend, Mens-No E-Mail) ---")
    print(tb_spend[["model_name", "mode", "bottom_actual_uplift", "top_actual_uplift",
                    "gap_top_minus_bottom", "gap_ci_low", "gap_ci_high",
                    "n_folds_positive_gap"]].to_string(index=False))


if __name__ == "__main__":
    main()
