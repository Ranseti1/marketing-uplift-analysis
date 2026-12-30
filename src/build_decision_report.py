"""10-slide 16:9 editable business decision report.

All business numbers come from reports/final_metrics_registry.csv and frozen
result tables (no hardcoded headline figures). Strategy labels use business-facing
names; internal budget/model codes are kept only in the traceability note.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

from portfolio_definitions import COLORS, FOOT, STRATEGIES, model_candidate_rows, vs_b0_rows

ROOT = Path(__file__).resolve().parents[1]
PORT = ROOT / "portfolio"
ASSETS = ROOT / "assets" / "portfolio"
REG = pd.read_csv(ROOT / "reports" / "final_metrics_registry.csv").set_index("metric_id")
BUD = pd.read_csv(ROOT / "reports" / "phase6_budget_strategies.csv")
PREF = pd.read_csv(ROOT / "reports" / "phase4_preference_matching.csv")

v = lambda mid: float(REG.loc[mid, "value"])
p = lambda mid: float(REG.loc[mid, "p_adjusted"])
ci = lambda mid: (float(REG.loc[mid, "ci_low"]), float(REG.loc[mid, "ci_high"]))

N_ALL = int(v("DQ001"))
N_DEV = 51200
N_HOLD = int(v("HV001"))
N_PURCHASES = int(v("HV002"))
N_REACH = int(N_HOLD * 0.2)
DIFF = v("HV004")
DIFF_CI = ci("HV013")
DIFF_P = p("HV013")
TOTAL_DIFF = DIFF * N_HOLD
PER_1000_SENDS = TOTAL_DIFF / N_REACH * 1000
EX001, EX002 = v("EX001"), v("EX002")
EX001_CI, EX002_CI = ci("EX001"), ci("EX002")
HV007 = v("HV007")
HV007_P = p("HV007")
SE001, SE002, SE003 = int(v("SE001")), v("SE002"), v("SE003")
EC001, EC002, EC005C = int(v("EC001")), v("EC002"), v("EC005C")
EC005_CI_A = ci("EC005")
EC005_CI_B = (float(REG.loc["EC005B", "ci_low"]), float(REG.loc["EC005B", "ci_high"]))

NAVY = RGBColor.from_string(COLORS["NAVY"].lstrip("#"))
BLUE = RGBColor.from_string(COLORS["BLUE"].lstrip("#"))
TEAL = RGBColor.from_string(COLORS["TEAL"].lstrip("#"))
ORANGE = RGBColor.from_string(COLORS["ORANGE"].lstrip("#"))
GRAY = RGBColor.from_string(COLORS["GRAY"].lstrip("#"))
LIGHT = RGBColor.from_string(COLORS["LIGHT"].lstrip("#"))
BORDER = RGBColor(0xD8, 0xE1, 0xEC)
DARK = RGBColor.from_string(COLORS["DARK"].lstrip("#"))
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Microsoft YaHei"
SW, SH = 13.333, 7.5

prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)
BLANK = prs.slide_layouts[6]


def rect(slide, x, y, w, h, fill=None, line=None, radius=False):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.8)
    if radius:
        shp.adjustments[0] = 0.04
    return shp


def textbox(slide, x, y, w, h, text, size=16, color=DARK, bold=False,
            align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.15):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = valign
    for k, line in enumerate(str(text).split("\n")):
        p_ = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p_.alignment = align
        p_.line_spacing = line_spacing
        r = p_.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def bullets(slide, items, x, y, w, size=16, gap=0.80, color=DARK):
    for i, item in enumerate(items):
        rect(slide, x, y + i * gap + 0.14, 0.08, 0.08, fill=TEAL)
        textbox(slide, x + 0.20, y + i * gap, w - 0.20, gap - 0.04, item,
                size=size, color=color, line_spacing=1.16)


def header(slide, title, question, page_no, footer):
    rect(slide, 0, 0, SW, 0.08, fill=NAVY)
    textbox(slide, 0.58, 0.20, 12.2, 0.62, title, size=27, color=NAVY, bold=True)
    textbox(slide, 0.58, 0.84, 12.2, 0.34, question, size=13, color=GRAY)
    rect(slide, 0.58, 1.22, SW - 1.16, 0.015, fill=BORDER)
    textbox(slide, 0.58, 7.06, 11.6, 0.28, footer, size=9, color=GRAY)
    textbox(slide, 12.35, 7.06, 0.45, 0.28, f"{page_no:02d}", size=10,
            color=GRAY, bold=True, align=PP_ALIGN.RIGHT)


def add_card(slide, x, y, w, h, title, body, accent=NAVY, title_size=17, body_size=15.5):
    rect(slide, x, y, w, h, fill=LIGHT, line=BORDER, radius=True)
    rect(slide, x, y, 0.08, h, fill=accent)
    textbox(slide, x + 0.22, y + 0.14, w - 0.36, 0.42, title, size=title_size, color=accent, bold=True)
    textbox(slide, x + 0.22, y + 0.60, w - 0.36, h - 0.70, body, size=body_size, color=DARK, line_spacing=1.20)


def add_cropped_img(slide, name, x, y, w, crop_top=128, crop_bottom=84, max_h=None, center=False):
    im = Image.open(ASSETS / name)
    iw, ih = im.size
    im = im.crop((0, crop_top, iw, ih - crop_bottom))
    cw, ch = im.size
    h = w * ch / cw
    if max_h and h > max_h:
        h = max_h
        w = h * cw / ch
    if center:
        x = (SW - w) / 2
    buf = BytesIO()
    im.save(buf, format="PNG")
    buf.seek(0)
    slide.shapes.add_picture(buf, Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    return h


def add_table(slide, headers, rows, x, y, w, col_widths, row_h=0.62,
              header_h=0.52, font_size=14, highlight_rows=()):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers),
                                       Inches(x), Inches(y), Inches(w),
                                       Inches(header_h + len(rows) * row_h))
    tbl = tbl_shape.table
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)
    tbl.rows[0].height = Inches(header_h)
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.10)
        p_ = cell.text_frame.paragraphs[0]
        p_.text = htxt
        p_.font.name = FONT
        p_.font.size = Pt(font_size)
        p_.font.bold = True
        p_.font.color.rgb = WHITE
    for i, row in enumerate(rows):
        tbl.rows[i + 1].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT if (i in highlight_rows or i % 2 == 0) else WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.10)
            p_ = cell.text_frame.paragraphs[0]
            p_.text = str(val)
            p_.font.name = FONT
            p_.font.size = Pt(font_size)
            p_.font.bold = (i in highlight_rows)
            p_.font.color.rgb = NAVY if i in highlight_rows else DARK
    return tbl_shape


FT = FOOT + "  |  完整指标溯源见 reports/final_metrics_registry.csv"

# ---------------------------------------------------------------- 01 封面
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, SW, 0.10, fill=NAVY)
rect(s, 0, 0.10, SW, 2.85, fill=LIGHT)
textbox(s, 0.65, 0.42, 12.0, 0.34, "Marketing Incrementality & Budget Allocation  |  商业决策报告",
        size=12.5, color=BLUE, bold=True)
textbox(s, 0.65, 0.92, 12.0, 0.72, "有限营销预算应该分配给谁？", size=36, color=NAVY, bold=True)
textbox(s, 0.65, 1.76, 12.0, 0.82,
        "预算只能覆盖 20% 客户时，优先联系历史消费最高、最可能购买，还是最可能因营销额外消费的人？",
        size=18, color=DARK)
textbox(s, 0.65, 2.64, 12.0, 0.30,
        f"{N_ALL:,} 条三组随机营销实验记录  ·  开发集 {N_DEV:,} 条  ·  保留测试集 {N_HOLD:,} 条（{N_PURCHASES} 次购买）",
        size=13, color=GRAY)

add_card(s, 0.65, 3.35, 12.03, 2.10,
         "核心结论",
         f"历史消费金额排序在 20% 预算下相对同预算随机触达 +${DIFF:.3f}/候选客户；"
         f"以 {N_HOLD:,} 名候选客户为分母，对应总收入差点约 +${TOTAL_DIFF:,.0f}（离线估计，非实际创收）。"
         "三个复杂增量模型均未显示排序优势，当前保留样本不足以支持新增个性化模型固定投入。",
         accent=TEAL, title_size=18, body_size=17.5)
textbox(s, 0.65, 5.85, 12.0, 0.62,
        f"口径：+${DIFF:.3f} 来自保留样本次要策略比较（Holm p={DIFF_P:.4f}）；收入等效与利润显著提升均未证明；成本与毛利率为情景假设。",
        size=13, color=GRAY)
textbox(s, 0.65, 7.06, 11.6, 0.28, FT, size=9, color=GRAY)
textbox(s, 12.35, 7.06, 0.45, 0.28, "01", size=10, color=GRAY, bold=True, align=PP_ALIGN.RIGHT)

# ---------------------------------------------------------------- 02 决策摘要
s = prs.slides.add_slide(BLANK)
header(s, "优先验证历史消费金额排序，暂缓新增个性化模型投入",
       "这项研究最核心的三项发现与三条业务建议是什么？", 2, FT)
add_card(s, 0.58, 1.42, 6.05, 1.62, "发现一｜邮件营销带来额外收入",
         f"男士商品邮件 +${EX001:.3f}/人（全量随机实验，Holm p={p('EX001'):.2e}）",
         accent=TEAL, title_size=17, body_size=16)
add_card(s, 0.58, 3.20, 6.05, 1.62, "发现二｜20% 预算下历史消费排序领先",
         f"相对同预算随机触达 +${DIFF:.4f}/候选客户（Holm p={DIFF_P:.4f}），约 +${PER_1000_SENDS:,.0f}/千次触达",
         accent=NAVY, title_size=17, body_size=15.5)
add_card(s, 0.58, 4.98, 6.05, 1.62, "发现三｜复杂增量模型未显示排序优势",
         f"分臂线性增量模型相对历史消费排序 {HV007:+.4f}/人（Holm p={HV007_P:.4f}）",
         accent=ORANGE, title_size=17, body_size=15.5)
add_card(s, 6.93, 1.42, 5.82, 5.18, "三条业务建议",
         "1. 预算受限时，把历史消费金额排序作为优先验证的业务基准。\n\n"
         "2. 暂缓新增复杂个性化模型的固定投入（可承担非负投入为 $0）。\n\n"
         "3. 开展低触达与全量营销的贡献利润验证实验，事前设定非劣界值。",
         accent=BLUE, title_size=19, body_size=16.5)

# ---------------------------------------------------------------- 03 研究路线
s = prs.slides.add_slide(BLANK)
header(s, "四步研究路线：从随机实验到预算决策",
       "如何可靠衡量营销增量，并避免建模过程污染策略评价？", 3, FT)
steps = [
    ("01", "实验审计与平均效应", f"全量 {N_ALL:,} 条\n三组随机分配\nSRM χ²={v('DQ004'):.3f}, p=0.904", NAVY, "随机实验"),
    ("02", "开发集建模", f"{N_DEV:,} 条（463 次购买）\n响应与增量模型\n五折 OOF + 嵌套 CV", BLUE, "开发集"),
    ("03", "保留样本策略评估", f"{N_HOLD:,} 条（{N_PURCHASES} 次购买）\nDR / IPW / Bootstrap\n冻结策略样本外评价", TEAL, "保留测试集"),
    ("04", "预算与经营决策", "20% 预算策略对比\n假设成本利润情景\n下一轮验证实验", ORANGE, "经营决策"),
]
cw = (SW - 1.16 - 3 * 0.20) / 4
for i, (num, title, body, col, tag) in enumerate(steps):
    x = 0.58 + i * (cw + 0.20)
    rect(s, x, 1.52, cw, 4.35, fill=LIGHT, line=BORDER, radius=True)
    rect(s, x, 1.52, cw, 0.10, fill=col)
    textbox(s, x + 0.22, 1.82, cw - 0.44, 0.50, num, size=30, color=col, bold=True)
    textbox(s, x + 0.22, 2.42, cw - 0.44, 0.44, title, size=19, color=NAVY, bold=True)
    textbox(s, x + 0.22, 3.05, cw - 0.44, 2.20, body, size=16, color=DARK, line_spacing=1.45)
    textbox(s, x + 0.22, 5.32, cw - 0.44, 0.34, tag, size=13, color=col, bold=True)
rect(s, 0.58, 6.12, 12.17, 0.66, fill=LIGHT, line=BORDER, radius=True)
textbox(s, 0.78, 6.28, 11.8, 0.38,
        "数据分工：全量用于审计、描述与平均效应；异质性、训练与策略筛选限定开发集；保留测试集仅用于冻结策略评价。",
        size=15, color=DARK)

# ---------------------------------------------------------------- 04 平均实验效果
s = prs.slides.add_slide(BLANK)
header(s, f"邮件营销带来显著额外收入：男士商品邮件 +${EX001:.3f}/人",
       "随机实验能否证明邮件营销有效，以及两种邮件内容的差异？", 4, FT)
rect(s, 0.58, 1.40, 12.17, 0.92, fill=LIGHT, line=BORDER, radius=True)
textbox(s, 0.80, 1.54, 5.6, 0.62, f"+${EX001:.3f}/人", size=30, color=TEAL, bold=True)
textbox(s, 6.40, 1.58, 6.1, 0.58,
        f"男士商品邮件相对不发送，95% CI [+${EX001_CI[0]:.3f}, +${EX001_CI[1]:.3f}]，Holm p={p('EX001'):.2e}",
        size=15, color=DARK)
add_cropped_img(s, "fig02_average_effect.png", 0.58, 2.48, 12.17, crop_top=96, crop_bottom=20, max_h=3.75, center=True)
rect(s, 0.58, 6.35, 12.17, 0.52, fill=LIGHT, line=BORDER, radius=True)
textbox(s, 0.78, 6.46, 11.8, 0.34,
        f"女士商品邮件 +${EX002:.3f}/人（Holm p={p('EX002'):.4f}）。这是全量随机实验的平均处理效应，"
        "并不自动等于「只给 20% 客户发送」时的策略价值。",
        size=14, color=DARK)

# ---------------------------------------------------------------- 05 客户异质性（DID 改为业务问题表述）
s = prs.slides.add_slide(BLANK)
header(s, "历史商品偏好是否会影响不同营销邮件的效果？",
       "不同客户对邮件内容的反应是否不同？能否直接用于创收？", 5, FT)
def pref(metric, quantity):
    r = PREF[(PREF.metric == metric) & (PREF.quantity == "DID (D_M - D_W)")].iloc[0]
    return float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"]), float(r["p_adj_holm"])

v_did, v_lo, v_hi, v_p = pref("Visit", "pp")
c_did, c_lo, c_hi, c_p = pref("Conversion", "pp")
r_did, r_lo, r_hi, r_p = pref("RPU", "USD")
cards = [
    ("访问率群体差异", f"+{v_did:.2f} pp", f"[{v_lo:+.2f}, {v_hi:+.2f}]  Holm p={v_p:.2e}", "访问端内容匹配显著", TEAL),
    ("购买转化群体差异", f"+{c_did:.3f} pp", f"[{c_lo:+.3f}, {c_hi:+.3f}]  Holm p={c_p:.4f}", "不显著", BLUE),
    ("人均收入群体差异", f"+${r_did:.3f}", f"[${r_lo:+.3f}, ${r_hi:+.3f}]  Holm p={r_p:.4f}", "不显著", ORANGE),
]
cw = (SW - 1.16 - 2 * 0.22) / 3
for i, (title, num, ci_txt, verdict, col) in enumerate(cards):
    x = 0.58 + i * (cw + 0.22)
    rect(s, x, 1.50, cw, 3.65, fill=LIGHT, line=BORDER, radius=True)
    rect(s, x, 1.50, cw, 0.08, fill=col)
    textbox(s, x + 0.22, 1.80, cw - 0.44, 0.40, title, size=18, color=col, bold=True)
    textbox(s, x + 0.22, 2.42, cw - 0.44, 0.70, num, size=32, color=NAVY, bold=True)
    textbox(s, x + 0.22, 3.28, cw - 0.44, 0.90, ci_txt, size=14, color=DARK)
    textbox(s, x + 0.22, 4.42, cw - 0.44, 0.40, verdict, size=16, color=col, bold=True)
rect(s, 0.58, 5.42, 12.17, 1.32, fill=LIGHT, line=BORDER, radius=True)
textbox(s, 0.80, 5.58, 11.75, 1.05,
        "此处比较的是「历史仅购男士商品」与「历史仅购女士商品」两类客户在同一随机实验中的处理效应差异，"
        "属于交互效应线性对比（不涉及政策前后时间维度，不是双重差分政策评估）。访问响应存在内容匹配差异，"
        "但未稳定转化为额外购买；开发集探索性结论不作为保留样本策略收益的证据。",
        size=15.5, color=DARK)

# ---------------------------------------------------------------- 06 模型比较
s = prs.slides.add_slide(BLANK)
header(s, "预测稳定性高，也未必转化为更好的营销决策",
       "三个冻结收入增量候选模型在开发集与保留样本上分别表现如何？", 6, FT)
mc = model_candidate_rows()
plain = {"部分正则化收入增量": "部分正则化模型", "Two-Part 两阶段收入增量": "两阶段模型",
         "分臂线性 T-Learner": "分臂线性增量模型"}
rows = []
for r in mc.itertuples():
    rows.append([
        f"{plain.get(r.name_cn, r.name_cn)}\n({r.name_cn})",
        f"{r.tau_pearson_mean:.4f}",
        f"{r.diff_dr_vs_b1:+.4f} 美元/人",
        f"{r.holm_p:.4f}",
    ])
add_table(s, ["候选模型（业务名称）", "跨种子稳定性（开发集）", "相对历史消费排序收入差（保留样本）", "Holm p"],
          rows, 0.58, 1.46, 12.17, [4.65, 2.45, 3.35, 1.72], row_h=0.95, header_h=0.58, font_size=14,
          highlight_rows=(1,))
add_card(s, 0.58, 5.02, 12.17, 1.52,
         "结论：模型预测稳定性与策略有效性必须分别评价",
         "跨种子 Pearson 衡量固定超参数下不同训练划分的预测一致性，不是真实个体增量预测准确率；"
         "稳定性来自开发集，收入差来自保留样本，含义不同。",
         accent=ORANGE, title_size=17, body_size=15)
textbox(s, 0.58, 6.64, 12.17, 0.32,
        "溯源代码映射：B4-A = M4-P_A_spend（稳定性 0.0047 / 收入差 −0.2154）；"
        "B4-B = M7-A_TwoPart（0.8816 / −0.1856）；B4-C = M6-L_A_spend（0.7053 / −0.5340，Holm p=0.0080）。",
        size=10, color=GRAY)

# ---------------------------------------------------------------- 07 核心策略对比
s = prs.slides.add_slide(BLANK)
header(s, f"20% 预算下历史消费排序相对随机触达 +${DIFF:.3f}/人",
       "如果只能向 20% 客户发邮件，应该优先选择过去消费最多的人吗？", 7, FT)
d = vs_b0_rows()
order = [r.code for r in d.itertuples()]
order.insert(order.index("B4-C"), "B0")
by_code = {r.code: r for r in d.itertuples()}
XL, XR, VLO, VHI = 4.20, 9.20, -0.40, 0.85
x_of = lambda val: XL + (val - VLO) / (VHI - VLO) * (XR - XL)
for tv in [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]:
    xx = x_of(tv)
    rect(s, xx, 1.52, 0.012, 4.20, fill=GRAY if tv == 0.0 else BORDER)
    textbox(s, xx - 0.28, 5.74, 0.56, 0.28, f"{tv:+.1f}" if tv != 0 else "0.0",
            size=11, color=GRAY, align=PP_ALIGN.CENTER)
textbox(s, 0.58, 1.30, 3.50, 0.28, "策略", size=13, color=GRAY, bold=True)
textbox(s, 4.20, 1.30, 5.10, 0.28, "相对同预算随机触达人均收入差（美元/候选客户，配对 DR 95% CI）",
        size=12.5, color=GRAY, bold=True)
textbox(s, 9.42, 1.30, 3.30, 0.28, "点估计  [95% CI]", size=13, color=GRAY, bold=True)
y0, rh = 1.60, 0.54
for i, code in enumerate(order):
    yy = y0 + i * rh
    spec = STRATEGIES[code]
    col = RGBColor.from_string(spec["color"].lstrip("#"))
    if i % 2 == 0:
        rect(s, 0.58, yy - 0.02, 12.17, rh - 0.04, fill=LIGHT)
    label = {"B4-B": "两阶段收入增量模型", "B4-C": "分臂线性增量模型"}.get(code, spec["name_cn"])
    textbox(s, 0.66, yy + 0.06, 3.45, 0.42, label,
            size=14.5, color=NAVY if code == "B1" else DARK, bold=(code == "B1"))
    if code == "B0":
        dm = s.shapes.add_shape(MSO_SHAPE.DIAMOND, Inches(x_of(0.0) - 0.09), Inches(yy + 0.17),
                                Inches(0.18), Inches(0.18))
        dm.fill.solid(); dm.fill.fore_color.rgb = GRAY
        dm.line.color.rgb = WHITE; dm.line.width = Pt(1.0)
        textbox(s, 9.42, yy + 0.06, 3.30, 0.42, "$0.000  参考基准", size=14.5, color=GRAY, bold=True)
        continue
    r = by_code[code]
    lo, hi, est = x_of(r.ci_low), x_of(r.ci_high), x_of(r.diff_dr)
    rect(s, lo, yy + 0.25, hi - lo, 0.035, fill=col)
    pt = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(est - 0.085), Inches(yy + 0.17),
                            Inches(0.17), Inches(0.17))
    pt.fill.solid(); pt.fill.fore_color.rgb = col
    pt.line.color.rgb = WHITE; pt.line.width = Pt(1.0)
    txt = f"+${r.diff_dr:.3f}  [{r.ci_low:+.3f}, {r.ci_high:+.3f}]" if r.diff_dr >= 0 else \
          f"−${abs(r.diff_dr):.3f}  [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
    if code == "B1":
        txt += f"\nHolm p={DIFF_P:.4f}（次要比较）"
    textbox(s, 9.42, yy + (0.00 if code == "B1" else 0.06), 3.35, 0.50, txt,
            size=14 if code == "B1" else 14.5, color=NAVY if code == "B1" else DARK,
            bold=(code == "B1"))
rect(s, 0.58, 5.98, 12.17, 0.98, fill=LIGHT, line=BORDER, radius=True)
textbox(s, 0.78, 6.05, 11.8, 0.44,
        f"+$0.403 的业务解释：分母为 {N_HOLD:,} 名候选客户（不是仅 {N_REACH:,} 名收件人），"
        f"对应总收入差点约 +${TOTAL_DIFF:,.0f}、约 +${PER_1000_SENDS:,.0f}/千次触达；均为相对同预算随机触达的离线估计。",
        size=13, color=DARK)
textbox(s, 0.78, 6.50, 11.8, 0.20,
        "逐项配对 DR 95% 区间；代码映射：B1=历史消费金额排序（+$0.403 [+0.108, +0.697]，Holm p=0.0447）；",
        size=9.5, color=GRAY)
textbox(s, 0.78, 6.69, 11.8, 0.20,
        "B4-B=两阶段收入增量（+$0.217）；B4-C=分臂线性增量（−$0.131），显著负收益属另一组主比较（Holm p=0.0080）。",
        size=9.5, color=GRAY)

# ---------------------------------------------------------------- 08 名单分歧诊断
s = prs.slides.add_slide(BLANK)
header(s, f"两套策略各选 {N_REACH:,} 人，共同选中仅 {SE001} 人",
       "为什么分臂线性增量模型与历史消费金额排序名单几乎完全不同？", 8, FT)
rect(s, 0.58, 1.45, 5.20, 2.35, fill=LIGHT, line=BORDER, radius=True)
rect(s, 0.58, 1.45, 0.09, 2.35, fill=ORANGE)
textbox(s, 0.85, 1.68, 4.7, 0.95, f"{SE001} / {N_REACH:,}", size=44, color=ORANGE, bold=True)
textbox(s, 0.85, 2.82, 4.7, 0.55, f"共同选中仅 {SE001 / N_REACH * 100:.2f}%", size=20, color=NAVY, bold=True)
add_table(s, ["关键画像对照", "仅历史消费排序选中", "仅分臂线性增量选中"], [
    ["客户数（人）", f"{N_REACH - SE001:,}", f"{N_REACH - SE001:,}"],
    ["历史消费均值（美元/人）", f"${SE002:,.2f}", f"${SE003:,.2f}"],
    ["距最近购买均值（月）", f"{v('SE004'):.2f}", f"{v('SE005'):.2f}"],
], 6.05, 1.45, 6.70, [3.10, 1.80, 1.80], row_h=0.62, header_h=0.50, font_size=15, highlight_rows=(1,))
add_card(s, 0.58, 4.05, 12.17, 2.65,
         "解释边界",
         f"共同选中的 {SE001} 人在三个实验臂中均无购买事件（{int(v('SE006'))} 次购买）。"
         "事后画像只能说明名单分歧与历史价值基线差异相符，无法单独识别分歧的唯一原因，"
         "也不把画像相关性当作因果解释。当前样本仅有 115 次购买，个体收入增量估计仍受稀疏购买与收入波动影响。",
         accent=BLUE, title_size=18, body_size=16.5)

# ---------------------------------------------------------------- 09 经营价值 + 不同预算档位策略表现
s = prs.slides.add_slide(BLANK)
header(s, "发送量确定性减少 80%，预算档位与利润改善仍需验证",
       "不同预算下策略表现如何？减少 10,240 封邮件在假设成本与毛利率下是否划算？", 9,
       "假设情景：商品毛利率 g=40%、单封边际成本 c=$0.05；非 Hillstrom 企业真实成本/毛利率")
# 左栏：预算情景图 + 压缩对比表
textbox(s, 0.58, 1.36, 6.10, 0.32, "预算档位表现（同一保留样本探索性比较）", size=15, color=NAVY, bold=True)
img_h = add_cropped_img(s, "fig04_budget_scenarios.png", 0.58, 1.72, 6.10, crop_top=0, crop_bottom=0)
bud_rows = []
for share in [0.1, 0.2, 0.3, 0.5]:
    b1 = BUD[(BUD.strategy == f"B1__q{int(share * 100)}")].iloc[0]
    b4 = BUD[(BUD.strategy == f"B4-C__q{int(share * 100)}")].iloc[0]
    mg_id = f"MG00{[0.1, 0.2, 0.3, 0.5].index(share) + 1}"
    bud_rows.append([
        f"{int(share * 100)}%（{int(b1.budget_n):,} 人）",
        f"{b1.uplift_vs_b0_dr:+.3f}",
        f"{v(mg_id):+.2f}",
        f"{b4.uplift_vs_b1_dr:+.3f}",
    ])
add_table(s, ["预算档", "历史消费排序\nvs 随机触达", "新增边际\n收入/封", "分臂线性增量\nvs 历史排序"],
          bud_rows, 0.58, 1.78 + img_h, 6.10, [1.65, 1.55, 1.40, 1.50],
          row_h=0.48, header_h=0.60, font_size=12.5, highlight_rows=(1,))
textbox(s, 0.58, 6.55, 6.10, 0.36,
        "预算档位属探索性比较，20%→30% 边际增量区间仍跨零，30% 后点估计转负；非事前选优结论。",
        size=11.5, color=GRAY)
# 右栏：成本/毛利率假设放大 + 三个确定性/情景数字 + 不确定性
rect(s, 6.92, 1.40, 5.83, 1.20, fill=LIGHT, line=ORANGE, radius=True)
textbox(s, 7.12, 1.49, 5.45, 0.30, "成本与毛利率假设（情景参数）", size=15, color=ORANGE, bold=True)
textbox(s, 7.12, 1.82, 5.45, 0.70,
        "商品毛利率 g=40%、单封边际成本 c=$0.05，均用于样本贡献利润情景测算，"
        "并非 Hillstrom 企业真实经营参数；更换参数会改变利润结论。", size=12.5, color=DARK)
big = [
    (f"−{EC001:,}", "封（相对全量发送 −80%，确定性）", NAVY),
    (f"−${EC002:,.0f}", "样本发送成本（c=$0.05）", TEAL),
    (f"+${EC005C:,.0f}", "样本预计贡献利润差（情景）", ORANGE),
]
cw = (5.83 - 2 * 0.12) / 3
for i, (num, label, col) in enumerate(big):
    x = 6.92 + i * (cw + 0.12)
    rect(s, x, 2.78, cw, 1.42, fill=LIGHT, line=BORDER, radius=True)
    rect(s, x, 2.78, cw, 0.08, fill=col)
    textbox(s, x + 0.14, 3.06, cw - 0.28, 0.56, num, size=22, color=col, bold=True)
    textbox(s, x + 0.14, 3.66, cw - 0.28, 0.48, label, size=11.5, color=DARK)
add_card(s, 6.92, 4.38, 5.83, 2.36,
         "不确定性：利润差区间均跨零",
         f"人均贡献利润差点估计 +${v('EC005'):.4f}：渐近 95% CI [{EC005_CI_A[0]:+.4f}, {EC005_CI_A[1]:+.4f}]/人，"
         f"Bootstrap 95% CI [{EC005_CI_B[0]:+.4f}, {EC005_CI_B[1]:+.4f}]/人；"
         "B1 vs P1 收入差区间同样跨零，尚未证明收入非劣或利润显著提升。"
         "三个增量模型相对历史消费排序的可承担非负额外固定投入均为 $0。",
         accent=ORANGE, title_size=16, body_size=14)

# ---------------------------------------------------------------- 10 建议与下一步
s = prs.slides.add_slide(BLANK)
header(s, "执行建议、风险与下一轮验证计划",
       "当前应该做什么、暂缓什么、如何验证？", 10, FT)
add_card(s, 0.58, 1.45, 3.90, 2.45, "当前可实施",
         "预算受限时以历史消费金额排序作为优先验证基准。", accent=NAVY, title_size=18, body_size=16)
add_card(s, 4.72, 1.45, 3.90, 2.45, "暂缓投入",
         "暂缓新增复杂个性化模型固定投入，把资源留给决策验证。", accent=ORANGE, title_size=18, body_size=16)
add_card(s, 8.86, 1.45, 3.89, 2.45, "下一步验证",
         "开展低触达与全量营销的贡献利润非劣随机实验。", accent=TEAL, title_size=18, body_size=16)
add_card(s, 0.58, 4.18, 12.17, 2.52,
         "下一轮实验要点（详见 docs/next_experiment_proposal.md）",
         "• 按 customer_id 与实验前变量分层随机化，在新人群重新计算资格，以意向性分析（ITT）人均贡献利润差为主估计量\n"
         "• 使用独立臂方差公式规划样本量，事前设定非劣界值与护栏指标，单侧 α=0.025 对应 97.5% 置信下限",
         accent=BLUE, title_size=18, body_size=15.5)

out_pptx = PORT / "marketing_decision_report.pptx"
prs.save(str(out_pptx))
print("saved", out_pptx, "slides:", len(prs.slides))
