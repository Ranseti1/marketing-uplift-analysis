"""Optional Windows-only helper: convert portfolio PPTX to PDF via local PowerPoint COM.

This script is NOT part of the core research or test pipeline. It requires Windows,
pywin32 (`pywin32; sys_platform == "win32"`) and a local PowerPoint installation.
The converted PDF is already committed in portfolio/, so Linux/macOS users do not
need to run this file.
"""
from __future__ import annotations

from pathlib import Path
import win32com.client

ROOT = Path(__file__).resolve().parents[1]
PPTX = ROOT / "portfolio" / "marketing_decision_report.pptx"
PDF = ROOT / "portfolio" / "marketing_decision_report.pdf"

app = win32com.client.Dispatch("PowerPoint.Application")
# Visible must be true for some Office versions; keep window off-screen
try:
    app.Visible = 1
except Exception:
    pass
pres = app.Presentations.Open(str(PPTX), WithWindow=False)
pres.SaveAs(str(PDF), 32)  # ppSaveAsPDF
pres.Close()
app.Quit()
print("saved", PDF, "bytes:", PDF.stat().st_size)
