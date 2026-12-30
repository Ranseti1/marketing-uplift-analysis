"""Phase 8A.1 Task 8: guard frozen strategy/model mapping across all portfolio displays."""
from __future__ import annotations

import pytest

import sys
from pathlib import Path

import pymupdf
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_definitions import (MODEL_CANDIDATE_SPECS, SCENARIO_A_P3,
                                   STRATEGIES, model_candidate_rows,
                                   validate_against_frozen, vs_b0_rows)

PORT = ROOT / "portfolio"
ASSETS = ROOT / "assets" / "portfolio"
SRC = ROOT / "src"

STALE = [
    "B2 购买倾向模型", "B3 内容偏好规则", "B4-B 树模型增量",
    "B4-C 独立 T-Learner", "B1 历史消费 Top20%", "男性邮件",
]


def display_texts() -> dict[str, str]:
    out = {}
    for name in ["executive_summary.md", "business_case_study.md"]:
        out[name] = (PORT / name).read_text(encoding="utf-8")
    for name in ["executive_summary.pdf", "marketing_decision_report.pdf"]:
        out[name] = "\n".join(p.get_text() for p in pymupdf.open(PORT / name))
    prs = Presentation(PORT / "marketing_decision_report.pptx")
    out["marketing_decision_report.pptx"] = "\n".join(
        sh.text for s in prs.slides for sh in s.shapes if sh.has_text_frame)
    for name in ["build_portfolio_figures.py", "build_executive_summary.py", "build_decision_report.py"]:
        out[name] = (SRC / name).read_text(encoding="utf-8")
    return out


@pytest.mark.portfolio
def test_definitions_match_frozen_artifacts():
    validate_against_frozen()
    assert STRATEGIES["B2"]["score_field"] == "conv_p0"
    assert STRATEGIES["B3"]["score_field"] == "conv_p1"
    assert STRATEGIES["B4-A"]["model"].startswith("M4-P_A_spend")
    assert STRATEGIES["B4-B"]["model"].startswith("M7-A_TwoPart")
    assert STRATEGIES["B4-C"]["model"].startswith("M6-L_A_spend")
    assert SCENARIO_A_P3["code"] == "P3"
    assert {m for m, _, _ in MODEL_CANDIDATE_SPECS} == {
        "M4-P_A_spend", "M7-A_TwoPart", "M6-L_A_spend"}


@pytest.mark.portfolio
def test_vs_b0_paired_intervals():
    d = vs_b0_rows().set_index("code")
    assert len(d) == 6
    assert abs(d.loc["B1", "diff_dr"] - 0.402541) < 1e-5
    assert abs(d.loc["B1", "ci_low"] - 0.107733) < 1e-5
    assert abs(d.loc["B1", "ci_high"] - 0.697350) < 1e-5
    assert abs(d.loc["B4-C", "diff_dr"] - (-0.131461)) < 1e-5


@pytest.mark.portfolio
def test_no_stale_strategy_names_anywhere():
    texts = display_texts()
    for name, body in texts.items():
        for phrase in STALE:
            assert phrase not in body, (name, phrase)


def _slide_text(slide):
    parts = [sh.text for sh in slide.shapes if sh.has_text_frame]
    for sh in slide.shapes:
        if sh.has_table:
            for row in sh.table.rows:
                parts.extend(c.text for c in row.cells)
    return "\n".join(parts)


@pytest.mark.portfolio
def test_slide6_model_table_accurate():
    slide6 = _slide_text(Presentation(PORT / "marketing_decision_report.pptx").slides[5])
    for token in ["B4-A", "0.0047", "B4-B", "0.8816", "B4-C", "0.7053",
                  "0.2154", "0.1856", "0.5340", "0.0080",
                  "跨种子", "不是真实个体增量预测准确率"]:
        assert token in slide6, token
    for token in ["M7-A", "M4-P_A_spend", "M6-L_A_spend"]:
        assert token in slide6, token


@pytest.mark.portfolio
def test_slide7_uses_paired_dr_not_shifted_absolute_ci():
    prs = Presentation(PORT / "marketing_decision_report.pptx")
    slide7 = "\n".join(sh.text for sh in prs.slides[6].shapes if sh.has_text_frame)
    for token in ["+$0.403", "[+0.108, +0.697]", "Holm p=0.0447",
                  "+$0.217", "−$0.131", "逐项配对 DR 95% 区间"]:
        assert token in slide7, token
    assert "$1.3439" not in slide7
    assert "Holm p=0.0080" in slide7  # clearly separated main comparison


@pytest.mark.portfolio
def test_core_figure_svg_and_png_exist():
    for ext in ["png", "svg"]:
        p = ASSETS / f"fig03_budget_comparison.{ext}"
        assert p.exists() and p.stat().st_size > 1000
    svg = (ASSETS / "fig03_budget_comparison.svg").read_text(encoding="utf-8")
    assert "历史消费金额排序" in svg
    assert "相对同预算随机触达 B0" in svg
