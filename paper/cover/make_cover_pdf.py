"""Populate the course's original Word template and export one A4 cover.

The repository copy omits the student number. A submission cover must live
outside the repository. On Windows the PDF export uses Microsoft Word.
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.text import WD_TAB_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Pt
from pypdf import PdfReader


COVER = Path(__file__).resolve().parent
TITLE = ("PA-SAMIS for Multi-Objective", "Stress Testing of Road Object Detectors")


def fill_cover(target: Path, student_id: str | None) -> None:
    doc = Document(COVER / "CoverPage.docx")
    fields = {
        "论文名称": TITLE,
        "姓名": ("安锦杰",),
        "学号": (student_id or "（公开版隐去）",),
        "指导教师": ("祁宏生",),
    }
    for p in doc.paragraphs:
        label = "".join(p.text.split())
        if label not in fields:
            continue
        values = fields.pop(label)
        # Keep the original paragraph spacing, emblem and 16 pt label runs.
        runs = p.runs
        first = next(i for i, r in enumerate(runs) if r.underline)
        for r in reversed(runs[:first]):
            if r.text.strip():
                break
            r.text = ""
        p.paragraph_format.tab_stops.clear_all()
        for x, align in [(185, WD_TAB_ALIGNMENT.LEFT), (296, WD_TAB_ALIGNMENT.CENTER),
                         (407, WD_TAB_ALIGNMENT.LEFT)]:
            p.paragraph_format.tab_stops.add_tab_stop(Pt(x), align)
        runs[first - 1].text = "\t"
        for r in runs[first:]:
            r.text = ""
        # The second line of the English title starts at the same tab stop.
        for line, value in enumerate(values):
            if line:
                p.add_run("\n\t")
            r = runs[first] if not line else p.add_run()
            r.text = "\t" + value + "\t"
            r.underline = True
            r.font.size = Pt(12 if label == "论文名称" else 16)
            r.font.name = "Times New Roman"
            r._r.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "楷体")
            p.add_run("\u00a0").font.size = Pt(1)
    if fields:
        raise ValueError("Missing cover fields: " + ", ".join(fields))
    doc.save(target)


def export_pdf(docx_path: Path, pdf_path: Path) -> None:
    command = r"""
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($env:COVER_INPUT, $false, $true, $false)
    try {
        if ($doc.ComputeStatistics(2) -ne 1) { throw 'Cover must occupy one page.' }
        $doc.ExportAsFixedFormat($env:COVER_OUTPUT, 17)
    } finally { $doc.Close(0) }
} finally { $word.Quit() }
"""
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                   env={**os.environ, "COVER_INPUT": str(docx_path),
                        "COVER_OUTPUT": str(pdf_path)}, check=True, timeout=90)
    if len(PdfReader(str(pdf_path)).pages) != 1:
        raise ValueError("Expected one cover page.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-dir", type=Path, help="Private folder outside the repository")
    parser.add_argument("--docx-only", action="store_true")
    args = parser.parse_args()
    dest = COVER
    student_id = None
    if args.submission_dir:
        dest = args.submission_dir.resolve()
        if dest == COVER.parents[1] or COVER.parents[1] in dest.parents:
            parser.error("Choose a folder outside the repository for a private copy.")
        student_id = os.environ.get("PA_SAMIS_STUDENT_ID", "").strip()
        if not student_id.isdecimal():
            parser.error("Set PA_SAMIS_STUDENT_ID to the student number.")
        dest.mkdir(parents=True, exist_ok=True)
    target = dest / "CoverPage_filled.docx"
    fill_cover(target, student_id)
    if not args.docx_only:
        export_pdf(target, dest / "cover.pdf")


if __name__ == "__main__":
    main()
