"""Phase 8A.1 Task 6: one-page A4 Executive Summary (PDF + Markdown).

Layout rebuilt for recruiter readability: larger paired-DR core chart, larger
KPI cards, business-facing copy, no internal hints, reduced bottom whitespace.
All numbers trace to reports/final_metrics_registry.csv and portfolio_definitions.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from portfolio_definitions import COLORS, FOOT, vs_b0_rows
from report_fonts import register_reportlab_fonts

ROOT = Path(__file__).resolve().parents[1]
PORT = ROOT / "portfolio"
PORT.mkdir(parents=True, exist_ok=True)
REG = pd.read_csv(ROOT / "reports" / "final_metrics_registry.csv").set_index("metric_id")

register_reportlab_fonts(pdfmetrics, TTFont)

NAVY = colors.HexColor(COLORS["NAVY"])
BLUE = colors.HexColor(COLORS["BLUE"])
TEAL = colors.HexColor(COLORS["TEAL"])
ORANGE = colors.HexColor(COLORS["ORANGE"])
GRAY = colors.HexColor(COLORS["GRAY"])
LIGHT = colors.HexColor(COLORS["LIGHT"])
BORDER = colors.HexColor("#D8E1EC")
DARK = colors.HexColor(COLORS["DARK"])

W, H = A4
M = 30
CW = W - 2 * M

v = lambda mid: float(REG.loc[mid, "value"])

N_CANDIDATES = int(v("HV001"))                  # 12,800 候选客户
N_REACH = int(N_CANDIDATES * 0.2)               # 2,560 触达（20% 预算）
PER_PERSON_DIFF = v("HV004")                    # +$0.402541/候选客户
TOTAL_DIFF = PER_PERSON_DIFF * N_CANDIDATES     # ≈ +$5,153 总收入差（离线估计）
PER_1000_SENDS = TOTAL_DIFF / N_REACH * 1000    # ≈ +$2,013 / 千次触达


def fit(c, text, x, y, max_w, size, font="MSYH", min_size=7.0):
    """Draw text, shrinking font if needed so nothing overflows the page."""
    s = size
    while s > min_size and pdfmetrics.stringWidth(text, font, s) > max_w:
        s -= 0.25
    c.setFont(font, s)
    c.drawString(x, y, text)
    return s


def build_pdf():
    c = canvas.Canvas(str(PORT / "executive_summary.pdf"), pagesize=A4)
    c.setTitle("营销预算只能覆盖 20% 的客户，应该优先联系谁？")
    c.setAuthor("Marketing Incrementality & Budget Allocation")
    y = H - 24

    # Header: 顶部说明弱化字重，与深蓝主标题保持 28pt 基线间距，标题下方留白 12pt
    c.setFillColor(GRAY)
    fit(c, "基于随机实验的电商营销增量评估与预算分配优化  |  商业决策摘要", M, y, CW, 8.6, "MSYH", 7.8)
    y -= 28
    c.setFillColor(NAVY)
    fit(c, "营销预算只能覆盖 20% 的客户，应该优先联系谁？", M, y, CW, 18, "MSYHB", 15.0)
    y -= 30
    c.setFillColor(DARK)
    fit(c, f"基于 {v('DQ001'):,.0f} 条随机营销实验记录，比较历史消费排序、购买概率预测与个性化收入增量模型的实际决策价值。",
        M, y, CW, 9.4, "MSYH", 8.4)
    y -= 12
    c.setStrokeColor(NAVY)
    c.setLineWidth(1.6)
    c.line(M, y, W - M, y)
    y -= 20

    # Four KPI cards (values from registry)
    cards = [
        (f"{v('DQ001'):,.0f}", "随机实验记录", "三组随机分配；SRM p=0.904", NAVY),
        (f"+${v('EX001'):.3f}", "男士商品邮件人均收入增量", "全量随机实验（美元/人）", TEAL),
        (f"+${v('HV004'):.3f}", "历史消费排序相对随机触达", "20% 预算配对 DR（美元/人）", BLUE),
        ("80%", "相对全量发送减少的邮件量", f"{N_CANDIDATES:,}→{N_REACH:,} 封（确定性）", ORANGE),
    ]
    cw = (CW - 3 * 9) / 4
    for i, (num, label, sub, col) in enumerate(cards):
        x = M + i * (cw + 9)
        c.setFillColor(colors.white)
        c.setStrokeColor(BORDER)
        c.roundRect(x, y - 82, cw, 82, 6, fill=1, stroke=1)
        c.setFillColor(col)
        c.rect(x, y - 82, cw, 3.5, fill=1, stroke=0)
        fit(c, num, x + 9, y - 32, cw - 18, 21, "MSYHB", 16.0)
        c.setFillColor(DARK)
        fit(c, label, x + 9, y - 52, cw - 18, 9.1, "MSYHB", 7.8)
        c.setFillColor(GRAY)
        fit(c, sub, x + 9, y - 70, cw - 18, 7.6, "MSYH", 6.8)
    y -= 98

    # Core figure section (larger, no repeated chart title)
    c.setFillColor(NAVY)
    fit(c, "20% 预算下七种策略对比（相对同预算随机触达，美元/人）", M, y, CW, 11.5, "MSYHB", 10.0)
    c.setFillColor(GRAY)
    y -= 15
    fit(c, f"固定发送 {N_REACH:,} 封；误差线为逐项配对 DR 95% 区间，Holm 校正用于六项次要比较；增量模型显著负收益属另一组主比较",
        M, y, CW, 8.0, "MSYH", 7.2)
    y -= 8
    img_pil = Image.open(ROOT / "assets" / "portfolio" / "fig03_budget_comparison.png")
    iw, ih = img_pil.size
    cropped = img_pil.crop((0, 128, iw, ih - 84))
    buf = BytesIO()
    cropped.save(buf, format="PNG")
    buf.seek(0)
    img = ImageReader(buf)
    cw2, ch2 = cropped.size
    draw_w = CW
    draw_h = draw_w * ch2 / cw2
    c.drawImage(img, M, y - draw_h, width=draw_w, height=draw_h, mask="auto")
    y -= draw_h + 18

    # Recommendations
    c.setFillColor(NAVY)
    fit(c, "业务建议", M, y, CW, 11.5, "MSYHB", 10.0)
    y -= 19
    recs = [
        "1. 预算受限时，优先验证历史消费金额排序，而非直接上线复杂个性化模型。",
        "2. 暂缓新增个性化模型固定投入：当前保留样本收益点估计不足以覆盖额外投入（可承担非负投入为 $0）。",
        "3. 开展低触达与全量营销的贡献利润验证实验，事前设定非劣界值与护栏指标。",
    ]
    for rec in recs:
        c.setFillColor(DARK)
        fit(c, rec, M + 3, y, CW - 6, 9.5, "MSYH", 8.5)
        y -= 18
    y -= 6

    # Data scope & research limits (no internal interview hints)
    box_h = 108
    c.setFillColor(LIGHT)
    c.roundRect(M, y - box_h, CW, box_h, 5, fill=1, stroke=0)
    c.setFillColor(ORANGE)
    fit(c, "+$0.403 的业务含义、数据范围与研究限制", M + 10, y - 17, CW - 20, 10, "MSYHB", 9.0)
    c.setFillColor(DARK)
    lines = [
        f"• +$0.4025/人是每名候选客户的平均收入差估计（分母 {N_CANDIDATES:,} 人，而非仅 {N_REACH:,} 名收件人）；"
        f"对应样本总收入差点约 +${TOTAL_DIFF:,.0f}，按 {N_REACH:,} 次触达折算约 +${PER_1000_SENDS:,.0f}/千次触达。",
        f"• 该结果为相对同预算随机触达的离线估计，不能写成实际创造了 ${TOTAL_DIFF:,.0f} 收入；"
        f"+$0.770 来自全量随机实验，+$0.403 来自保留样本次要策略比较（Holm p={REG.loc['HV013','p_adjusted']:.4f}）。",
        f"• 全量 {v('DQ001'):,.0f} 条用于审计、描述与平均效应；开发集 51,200 条建模；"
        f"保留测试集 {N_CANDIDATES:,} 条（{int(v('HV002'))} 次购买）用于冻结策略评价。",
        f"• 80% 是策略间确定性发送量差异；假设单封成本 $0.05 时样本发送成本可减 ${v('EC002'):,.0f}，非企业实际节约。",
        "• 收入等效、利润显著提升均未证明；成本与毛利率为情景假设，非 Hillstrom 企业真实经营参数。",
    ]
    for k, line in enumerate(lines):
        fit(c, line, M + 10, y - 32 - k * 14.5, CW - 20, 7.7, "MSYH", 6.8)

    c.setStrokeColor(BORDER)
    c.setLineWidth(0.6)
    c.line(M, 32, W - M, 32)
    c.setFillColor(GRAY)
    fit(c, FOOT + "  |  完整指标溯源见 reports/final_metrics_registry.csv", M, 19, CW, 7.4, "MSYH", 6.6)
    c.showPage()
    c.save()
    print("executive_summary.pdf written")


def build_md():
    d = vs_b0_rows()
    rows = "\n".join(
        f"| {r.code} {r.name_cn} | {r.diff_dr:+.3f} | [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.p_holm:.4f} |"
        for r in d.itertuples())
    md = f"""# 营销预算只能覆盖 20% 的客户，应该优先联系谁？

**基于随机实验的电商营销增量评估与预算分配优化 · 商业决策摘要**

> 基于 {v('DQ001'):,.0f} 条随机营销实验记录，比较历史消费排序、购买概率预测与个性化收入增量模型的实际决策价值。

## 核心指标

| 指标 | 数值 | 说明 |
|---|---:|---|
| 随机实验记录 | {v('DQ001'):,.0f} 条 | 三组随机分配；SRM p=0.903693 |
| 男士商品邮件人均收入增量 | +${v('EX001'):.3f}/人 | 全量随机实验（Holm p=5.82e-07） |
| 历史消费排序相对随机触达 | +${v('HV004'):.3f}/人 | 20% 预算配对 DR（保留样本次要比较，Holm p=0.0447） |
| 相对全量发送减少的邮件量 | 80% | {N_CANDIDATES:,}→{N_REACH:,} 封（确定性算术结果） |

## 20% 预算下七种策略对比（相对同预算随机触达，美元/人）

![20% 预算下七种策略对比](../assets/portfolio/fig03_budget_comparison.png)

固定发送 {N_REACH:,} 封；误差线为逐项配对 DR 95% 区间（非绝对收入区间）。Holm 校正用于六项次要比较；分臂线性增量模型相对历史消费排序的显著负收益（−${abs(v('HV007')):.4f}/人，Holm p={REG.loc['HV007','p_adjusted']:.4f}）属于另一组主比较。

> **+$0.403 的业务含义**：该数值是每名候选客户的平均收入差估计，分母为 {N_CANDIDATES:,} 名候选客户，而非仅 {N_REACH:,} 名实际收到邮件的人。按此点估计，{N_CANDIDATES:,} 人对应的总收入差约 +${TOTAL_DIFF:,.0f}，折算到 {N_REACH:,} 次触达约为 +${PER_1000_SENDS:,.0f}/千次触达。三者均为相对同预算随机触达的离线估计，**不能表述为实际创造了 ${TOTAL_DIFF:,.0f} 收入**。

| 策略 | 相对同预算随机触达收入差（美元/人） | 配对 DR 95% CI | Holm p（次要比较） |
|---|---:|---:|---:|
{rows}
| 同预算随机触达 | $0.000 | 参考基准 | — |

## 业务建议

1. 预算受限时，优先验证历史消费金额排序，而非直接上线复杂个性化模型。
2. 暂缓新增个性化模型固定投入：当前保留样本收益点估计不足以覆盖额外投入（可承担非负投入为 $0）。
3. 开展低触达与全量营销的贡献利润验证实验，事前设定非劣界值与护栏指标。

## 数据范围与研究限制

- +${v('EX001'):.3f} 来自全量随机实验；+${v('HV004'):.3f} 来自保留样本次要策略比较（Holm p={REG.loc['HV013','p_adjusted']:.4f}）。
- 全量 {v('DQ001'):,.0f} 条用于审计、描述与平均效应；开发集 51,200 条建模；保留测试集 {N_CANDIDATES:,} 条（{int(v('HV002'))} 次购买）用于冻结策略评价。
- 80% 是策略间确定性发送量差异；假设单封成本 $0.05 时样本发送成本可减 ${v('EC002'):,.0f}，非企业实际节约。
- 收入等效、利润显著提升均未证明；成本与毛利率为情景假设，非 Hillstrom 企业真实经营参数。

{FOOT}；完整指标溯源见 [final_metrics_registry.csv](../reports/final_metrics_registry.csv)；商业分析长文见 [business_case_study.md](business_case_study.md)。
"""
    (PORT / "executive_summary.md").write_text(md, encoding="utf-8")
    print("executive_summary.md written")


if __name__ == "__main__":
    build_pdf()
    build_md()
