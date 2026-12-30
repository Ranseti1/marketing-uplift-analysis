"""Cross-platform CJK font discovery for report/PDF building.

Priority: explicit environment overrides (HILLSTROM_FONT_REGULAR / HILLSTROM_FONT_BOLD),
then common Windows / macOS / Linux CJK fonts. Raises a clear error when none is found.
"""
from __future__ import annotations

import os
from pathlib import Path

REGULAR_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",                                   # Windows Microsoft YaHei
    "C:/Windows/Fonts/simhei.ttf",                                 # Windows SimHei
    "C:/Windows/Fonts/simsun.ttc",                                 # Windows SimSun
    "/System/Library/Fonts/PingFang.ttc",                          # macOS PingFang SC
    "/System/Library/Fonts/STHeiti Light.ttc",                     # macOS STHeiti
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",      # Linux Noto Sans CJK
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",                # Linux WenQuanYi
    "/usr/share/fonts/truetype/arphic/uming.ttc",                  # Linux AR PL UMing
]
BOLD_CANDIDATES = [
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/arphic/umkai.ttc",
]


def _first_existing(candidates: list[str], override: str | None) -> Path | None:
    paths = ([override] if override else []) + candidates
    for p in paths:
        path = Path(p).expanduser()
        if path.is_file():
            return path
    return None


def resolve_cjk_fonts() -> tuple[Path, Path]:
    """Return (regular, bold) font paths, or raise with actionable guidance."""
    reg = _first_existing(REGULAR_CANDIDATES, os.environ.get("HILLSTROM_FONT_REGULAR"))
    bold = _first_existing(BOLD_CANDIDATES, os.environ.get("HILLSTROM_FONT_BOLD"))
    if reg is None or bold is None:
        raise RuntimeError(
            "未找到可用的中文字体，无法构建 PDF 报告。请安装 Noto Sans CJK / 微软雅黑 / PingFang SC，"
            "或通过环境变量 HILLSTROM_FONT_REGULAR 与 HILLSTROM_FONT_BOLD 指定 .ttf/.ttc 路径。"
            "核心分析与指标复核不依赖本脚本的字体环境。"
        )
    return reg, bold


def register_reportlab_fonts(pdfmetrics, TTFont) -> tuple[str, str]:
    """Register resolved fonts into ReportLab and return (regular_name, bold_name)."""
    reg, bold = resolve_cjk_fonts()
    pdfmetrics.registerFont(TTFont("MSYH", str(reg), subfontIndex=0))
    pdfmetrics.registerFont(TTFont("MSYHB", str(bold), subfontIndex=0))
    return "MSYH", "MSYHB"
