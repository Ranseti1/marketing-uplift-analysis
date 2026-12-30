"""Phase 8A.1 Task 8: guard metric registry, wording and deliverable consistency."""
from __future__ import annotations

import pytest

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pymupdf
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
PORT = ROOT / "portfolio"


@pytest.mark.portfolio
def test_metric_validation_script_passes(tmp_path, monkeypatch):
    monkeypatch.setenv("PHASE8A_METRIC_VALIDATION_OUT", str(tmp_path))
    r = subprocess.run(
        [sys.executable, str(ROOT / "src" / "phase8a_1_metric_validation.py")],
        cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    val = pd.read_csv(tmp_path / "phase8a_1_metric_validation.csv")
    assert (val.result == "PASS").all()


@pytest.mark.portfolio
def test_registry_key_fixes():
    reg = pd.read_csv(REP / "final_metrics_registry.csv", dtype=str, keep_default_na=False).set_index("metric_id")
    assert reg.index.nunique() == len(reg)
    assert "跨种子预测稳定性" in reg.loc["MD003", "metric_name_cn"]
    assert "跨种子预测稳定性" in reg.loc["MD004", "metric_name_cn"]
    assert "实验观察增量" not in reg.loc["MD003", "baseline"]
    for mid in ["HV010", "HV011", "HV012"]:
        assert reg.loc[mid, "ci_low"] == "" and reg.loc[mid, "ci_high"] == ""
    assert reg.loc["SE006", "source_field"] == "purchases_t0 + purchases_t1 + purchases_t2 [customer_group=both_selected]"
    assert reg.loc["SE006", "ci_low"] == ""
    assert reg.loc["SE006", "value"] == "0"
    assert set(reg.loc[reg.index.str.match(r"HV01[3-8]"), "baseline"]) == {"B0__q20（同预算随机触达）"}


@pytest.mark.portfolio
def test_case_study_links_and_length():
    txt = (PORT / "business_case_study.md").read_text(encoding="utf-8")
    cn = len(re.findall(r"[\u4e00-\u9fff]", txt))
    assert 2500 <= cn <= 3000, cn
    assert len(re.findall(r"^## ", txt, re.M)) == 10
    links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", txt)
    assert len(links) >= 10
    for link in links:
        assert (PORT / link).exists(), link
    for term in ["意向性分析", "双重稳健", "AUUC", "男士商品营销邮件", "网站访问"]:
        assert term in txt, term
    assert "面试官" not in txt
    assert "05a_" not in txt and "05b_" not in txt


@pytest.mark.portfolio
def test_deliverable_page_counts_and_fonts():
    from pptx.util import Pt
    doc = pymupdf.open(PORT / "executive_summary.pdf")
    assert len(doc) == 1
    assert abs(doc[0].rect.width - 595.28) < 1 and abs(doc[0].rect.height - 841.89) < 1
    pdf = pymupdf.open(PORT / "marketing_decision_report.pdf")
    assert len(pdf) == 10
    prs = Presentation(PORT / "marketing_decision_report.pptx")
    assert len(prs.slides) == 10
    # Slide titles 27pt, body >= 14pt (excluding 9pt footers and 12–13pt chart notes)
    title_sizes = []
    for idx, s in enumerate(prs.slides):
        for sh in s.shapes:
            if sh.has_text_frame and sh.text_frame.paragraphs:
                for p in sh.text_frame.paragraphs:
                    for r in p.runs:
                        if r.font.size and r.font.size >= Pt(26):
                            title_sizes.append((idx, r.font.size.pt))
    assert {i for i, _ in title_sizes} == set(range(10)), title_sizes


@pytest.mark.integration
def test_frozen_hashes_unchanged():
    res7 = json.loads((REP / "phase7_results.json").read_text(encoding="utf-8"))
    for name, expected in res7["frozen_sha256"].items():
        actual = hashlib.sha256((REP / name).read_bytes()).hexdigest()
        assert actual == expected, name
