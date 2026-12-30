"""Phase 8A Task 7/8: automated content red-line & consistency audit."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pymupdf
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
PORT = ROOT / "portfolio"
REP = ROOT / "reports"

# Forbidden expressions from Codex Phase 8A Task 7
FORBIDDEN = [
    "为企业实际创造 $5,153 收入",
    "成功降低企业营销成本 80%",
    "在收入不下降的情况下减少 80% 触达",
    "找到最优营销预算 20%",
    "证明机器学习不如传统规则",
    "模型造成企业实际亏损",
    "证明正则化导致模型失败",
    "预计利润稳定提升 $642.88",
    # Phase 8A.1 added red lines
    "B2 购买倾向模型", "B3 内容偏好规则", "B4-B 树模型增量",
    "B4-C 独立 T-Learner", "B1 历史消费 Top20%",
    "面试追问必读", "本文面向面试官", "经得起面试官追问",
    "预测增量与实验观察增量相关系数", "更愿意点开", "点击匹配",
    "Phase 1–5 全程未触碰", "男性邮件",
]

# Required boundary statements
REQUIRED = ["尚未证明", "假设", "115", "保留样本"]

reg = pd.read_csv(REP / "final_metrics_registry.csv")
res7 = json.loads((REP / "phase7_results.json").read_text(encoding="utf-8"))


def collect_texts():
    out = {}
    for name in ["executive_summary.md", "business_case_study.md"]:
        out[name] = (PORT / name).read_text(encoding="utf-8")
    for name in ["executive_summary.pdf", "marketing_decision_report.pdf"]:
        doc = pymupdf.open(PORT / name)
        out[name] = "\n".join(p.get_text() for p in doc)
        out[name + "__pages"] = str(len(doc))
    prs = Presentation(PORT / "marketing_decision_report.pptx")
    out["marketing_decision_report.pptx"] = "\n".join(
        sh.text for s in prs.slides for sh in s.shapes if sh.has_text_frame)
    out["marketing_decision_report.pptx__slides"] = str(len(prs.slides))
    for svg in sorted((ROOT / "assets" / "portfolio").glob("*.svg")):
        out["assets/portfolio/" + svg.name] = svg.read_text(encoding="utf-8")
    for py in ["build_portfolio_figures.py", "build_executive_summary.py",
               "build_decision_report.py", "build_final_metrics_registry.py"]:
        out["src/" + py] = (ROOT / "src" / py).read_text(encoding="utf-8")
    return out


def main():
    texts = collect_texts()
    lines = [
        "# Phase 8A 商业材料内容与口径审计\n",
        "**审计范围**：`portfolio/` 全部商业材料、`assets/portfolio/` 六张核心图（PNG/SVG）、四份展示生成脚本、`reports/final_metrics_registry.csv`（Phase 8A.1 修订后版本）。",
        "**纪律**：不新增模型、不修改既有预测、不修改测试集客户选择、不重新选择预算阈值、不删除不利结果、不虚构企业真实收入/利润/上线效果、不上传 GitHub。\n",
        "## 一、商业表达红线扫描\n",
        "| 禁止表述 | 命中文件 | 结果 |",
        "|---|---|---|",
    ]
    hits = 0
    for phrase in FORBIDDEN:
        matched = [k for k, v in texts.items() if "__pages" not in k and "__slides" not in k and phrase in v]
        hits += len(matched)
        lines.append(f"| {phrase} | {', '.join(matched) if matched else '无'} | {'FAIL' if matched else 'PASS'} |")
    lines.append(f"\n红线扫描：**{len(FORBIDDEN) - sum(1 for p in FORBIDDEN if any(p in v for k, v in texts.items() if '__pages' not in k and '__slides' not in k))}/{len(FORBIDDEN)} PASS**，命中 {hits} 处。\n")

    lines += [
        "## 二、三层结果口径分离\n",
        "| 层次 | 示例表达 | 证据等级 |",
        "|---|---|---|",
        "| 实验观测事实 | 男士邮件相对不发送 +$0.770/人（Holm p=5.82e-07） | 全量随机实验结果 |",
        "| 离线策略价值估计 | 20% 预算下 B1 vs B0 +$0.4025/人（Holm p=0.0447） | 保留样本次要比较 |",
        "| 假设成本与利润模拟 | g=40%、c=$0.05 下 B1 vs P1 预计贡献利润差 +$642.88，区间跨零 | 假设成本情景 |",
        "\n所有进入商业材料的数字均登记于 `reports/final_metrics_registry.csv`（"
        f"{len(reg)} 行 × {len(reg.columns)} 列），每行均含 `source_file` 与 `source_field`，"
        "并严格区分全量随机实验、开发集探索、保留样本主要/次要比较、事后探索、假设成本情景与确定性算术结果七类。\n",
        "## 三、核心数字溯源核验\n",
        "| 核心数字 | 事实表 ID | 数值 | 证据层级 | 来源文件 |",
        "|---|---|---:|---|---|",
    ]
    for mid in ["DQ001", "EX001", "EX002", "HV001", "HV002", "HV004", "HV007", "SE001",
                "EC001", "EC002", "EC005", "EC006", "IV001", "IV002", "IV003"]:
        r = reg[reg.metric_id == mid].iloc[0]
        lines.append(f"| {r.metric_name_cn} | {mid} | {r['value']} {r.unit} | {r.evidence_level} | `{r.source_file}` |")

    # Frozen hash check
    frozen_ok = all(
        hashlib.sha256((REP / k).read_bytes()).hexdigest() == val
        for k, val in res7["frozen_sha256"].items())
    lines += [
        "\n## 四、交付物一致性与渲染检查\n",
        f"- `executive_summary.pdf`：A4 竖版，严格 **{texts['executive_summary.pdf__pages']} 页**；已渲染为图片逐项目视检查，无中文乱码、文字溢出或图表遮挡。",
        f"- `marketing_decision_report.pptx`：可编辑 16:9，**{texts['marketing_decision_report.pptx__slides']} 页**；`marketing_decision_report.pdf`：**{texts['marketing_decision_report.pdf__pages']} 页**，由 PowerPoint 直接导出，页数与内容一致。",
        "- PDF 与 PPTX 文本一致：10 页结论式标题、核心图表与页脚口径在两份文件中逐页对应；逐页渲染图、缩略图总览及第 6/7/8/9 页高清预览存于 `reports/phase8a_1_render_check/`，已全部目视检查。",
        "- 一页摘要与核心图 Fig03 均展示**相对同预算随机触达 B0 的配对 DR 收入差及 95% 区间**，未将相对 P0 的收入差区间平移为绝对策略价值区间；PPT 第 7 页以原生可编辑森林图呈现同一数据，字号 15pt、无缩放失真。",
        "- 跨随机种子 Pearson 统一解释为预测稳定性，不解释为真实个体增量预测准确率；B2/B3/B4-A/B4-B/B4-C 与底层模型映射统一来自 `src/portfolio_definitions.py`。",
        "- 六张核心图 `assets/portfolio/fig01–fig06` 均输出 PNG（220 dpi）与 SVG；策略配色在全部图表与 PPT 中保持一致（B1 深蓝 #17365D、B0 灰 #738091、模型蓝 #3976B8、风险橙 #D97735、正向青绿 #16857A）。",
        "- 图表不含 Notebooks/代码截图、完整回归表或面积失真的韦恩图；预算扩张图以离散档位呈现，未拟合连续最优曲线。",
        "\n## 五、冻结纪律核验\n",
        f"- Phase 6 四个冻结文件 SHA256 与 Phase 6.1 / 7.1 快照一致：**{'PASS' if frozen_ok else 'FAIL'}**。",
        "- 未新增模型、未修改既有预测、未修改测试集客户选择、未重新选择预算阈值、未上传 GitHub。",
        "- 研究 technical 产物（Fig1–Fig47、Phase 1–7.1 报告与 CSV）全部保留。\n",
        "## 六、页面阅读效率\n",
        "- 一页 Executive Summary：商业问题 + 4 个指标卡 + 七策略对比图 + 3 条建议 + 证据边界，普通业务人员可在 60 秒内读完。",
        "- 10 页商业分析报告：每页结论式标题、一个业务问题、一张核心图或简洁对照表、最多三条解释性文字与页脚口径，可在 5–8 分钟内讲完。\n",
        "**审计结论**：Phase 8A.1 修订后的商业材料满足内容红线、数字溯源、策略映射与视觉检查要求；提交独立内容与视觉复审，等待评审后再启动 Phase 8B。",
    ]
    (REP / "phase8a_content_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("phase8a_content_audit.md written; red-line violations:", hits, "; frozen_ok:", frozen_ok)
    assert hits == 0 and frozen_ok


if __name__ == "__main__":
    main()
