"""A4: turn annotation_items.csv and A4_guidelines.md into one .xlsx workbook for upload to Google Sheets.

Output: reports/round2/errors/annotation/annotation_sheet.xlsx with two tabs, Guidelines and Labels.
The Labels tab has a dropdown on the category column. Run a4_build_annotation_sheet.py first.
"""

import re
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "reports" / "round2" / "errors" / "annotation"
CODES = ["GOLD", "TARGET", "MIXED", "OVERREAD", "TRADING", "FIGURES", "EXPLICIT", "EVENT", "OTHER"]

FONT = Font(name="Arial", size=10)
BOLD = Font(name="Arial", size=10, bold=True)
TITLE = Font(name="Arial", size=14, bold=True)
HEAD_FONT = Font(name="Arial", size=10, bold=True, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
WRAP = Alignment(wrap_text=True, vertical="top")


def plain(s: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", s).strip()


def guidelines(ws) -> None:
    path = ANN / "A4_guidelines.md"
    if not path.exists():
        path = ROOT / "docs" / "A4_guidelines.md"
    lines = path.read_text(encoding="utf-8").splitlines()
    r = 1
    for line in lines:
        if line.startswith("## Columns in the Labels tab"):
            break  # the column legend is not needed inside the sheet itself
        if line.startswith("# "):
            ws.cell(r, 1, plain(line[2:])).font = TITLE
        elif line.startswith("## "):
            r += 1
            ws.cell(r, 1, plain(line[3:])).font = BOLD
        elif line.startswith("|"):
            cells = [plain(c) for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("- "):
                continue
            header = cells[0] == "Code"
            for j, c in enumerate(cells, start=1):
                cell = ws.cell(r, j, c)
                cell.alignment = WRAP
                cell.font = HEAD_FONT if header else (BOLD if j == 1 else FONT)
                if header:
                    cell.fill = HEAD_FILL
        elif line.strip().startswith(("- ", "1.", "2.", "3.", "4.", "5.")):
            text = plain(line.strip()[2:] if line.strip().startswith("- ") else line.strip())
            ws.cell(r, 2, text).font = FONT
            ws.cell(r, 2).alignment = WRAP
        elif line.strip():
            ws.cell(r, 2, plain(line)).font = FONT
            ws.cell(r, 2).alignment = WRAP
        else:
            continue
        r += 1
    for col, w in zip("ABCD", [12, 70, 40, 70]):
        ws.column_dimensions[col].width = w


def labels(ws) -> None:
    items = pd.read_csv(ANN / "annotation_items.csv", keep_default_na=False)
    head = ["item", "dataset", "text type", "text", "FiQA target", "FiQA score", "gold label",
            "model prediction", "category", "note"]
    for j, h in enumerate(head, start=1):
        c = ws.cell(1, j, h)
        c.font, c.fill, c.alignment = HEAD_FONT, HEAD_FILL, WRAP
    for i, row in enumerate(items.itertuples(index=False), start=2):
        vals = [row.item_id, row.dataset, row.text_type, row.text, row.fiqa_target,
                float(row.fiqa_score) if row.fiqa_score != "" else None, row.gold, row.prediction, None, None]
        for j, v in enumerate(vals, start=1):
            c = ws.cell(i, j)
            if v is not None:
                c.value = v
                if isinstance(v, str):
                    c.data_type = "s"  # store as text, never as a formula or number
            c.font, c.alignment = FONT, WRAP
        ws.cell(i, 6).number_format = "0.00"
        ws.cell(i, 9).fill = INPUT_FILL
        ws.cell(i, 10).fill = INPUT_FILL
    last = len(items) + 1
    dv = DataValidation(type="list", formula1='"' + ",".join(CODES) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Invalid category",
                        error="Choose one of the category codes from the Guidelines tab.")
    ws.add_data_validation(dv)
    dv.add(f"I2:I{last}")
    ws.freeze_panes = "B2"
    for col, w in zip("ABCDEFGHIJ", [7, 11, 9, 70, 16, 9, 10, 11, 13, 40]):
        ws.column_dimensions[col].width = w


def main() -> None:
    wb = Workbook()
    g = wb.active
    g.title = "Guidelines"
    guidelines(g)
    labels(wb.create_sheet("Labels"))
    out = ANN / "annotation_sheet.xlsx"
    wb.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
