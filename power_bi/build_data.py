"""Build data.xlsx, the workbook behind the Power BI report.

Run it from the repo folder with `uv run python power_bi/build_data.py`. The control tests and the
issue log come from this repo. The default counts come from BMO's public reports, read by the
pillar3-pd-backtest project.
"""

import csv
import io
import urllib.request
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table

ROOT = Path(__file__).resolve().parents[1]
BMO = (
    "https://raw.githubusercontent.com/Iliya-Valizadeh/pillar3-pd-backtest/main/"
    "reports/bmo_bands.csv"
)
CONTROL_NAMES = {
    "D1": "One score per applicant",
    "D2": "No fake job lengths in the data",
    "M1": "Ranks risky applicants well",
    "M2": "Predicted risk matches real risk",
    "M3": "Risk is right for every tenth",
    "M4": "Risk is right for every group",
    "F1": "No age or family status inputs",
    "F2": "Approvals are fair by gender",
    "F3": "Approvals are fair by age",
    "R1": "Every decline has a reason",
    "R2": "Reasons are in plain words",
    "R3": "No reason uses age or family",
    "G1": "Choice saved before the test",
    "G2": "Independent review is signed",
    "S1": "Tested on later applicants",
}
PORTFOLIO_NAMES = {
    "Corporate": "Corporate",
    "Sovereign": "Governments",
    "Bank": "Banks",
    "Purchased receivables": "Purchased receivables",
    "Residential mortgages and HELOCs": "Mortgages and home equity",
    "Other retail": "Other personal loans",
    "Qualifying revolving retail": "Cards and lines of credit",
    "Retail small-and-medium-sized entities": "Small business",
}
# The lowest PD of a band decides its grade, from the first limit it is under.
GRADES = (
    (0.0015, "1 Lowest"),
    (0.005, "2 Low"),
    (0.025, "3 Medium"),
    (0.10, "4 High"),
    (1.0, "5 Highest"),
)


def controls() -> list[list[object]]:
    """One row per control and round, with 1 for a pass."""
    with open(ROOT / "reports/control_tests.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        [
            r["id"],
            r["area"],
            CONTROL_NAMES[r["id"]],
            r["question"],
            r["source"],
            "Before fixes" if r["round"] == "first" else "After fixes",
            1 if r["round"] == "first" else 2,
            r["result"],
            int(r["result"] == "Pass"),
        ]
        for r in rows
    ]


def issues() -> list[list[object]]:
    """The issue log from the control pack."""
    sheet = load_workbook(ROOT / "reports/control_pack.xlsx")["Issues"]
    rows = [r for r in sheet.iter_rows(values_only=True) if any(r)]
    first = next(i for i, r in enumerate(rows) if r[0] == "Control") + 1
    order = {"High": 1, "Medium": 2, "Low": 3}
    return [
        [r[0], r[1], r[2], order[str(r[2])], r[3], r[4], r[5], r[6], r[8]] for r in rows[first:]
    ]


def defaults() -> list[list[object]]:
    """Predicted and real defaults for every PD band BMO published, 2021 to 2025."""
    with urllib.request.urlopen(BMO, timeout=60) as answer:
        text = answer.read().decode("utf-8")
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        borrowers = int(r["e_obligors_start"])
        low = float(r["pd_low"])
        rows.append(
            [
                "Business loans" if r["segment"] == "wholesale" else "Personal and small business",
                PORTFOLIO_NAMES[r["portfolio"]],
                int(r["year"]),
                r["pd_range"],
                next(name for limit, name in GRADES if low < limit),
                borrowers,
                round(borrowers * float(r["d_arith_pd"]), 4),
                # Borrowers who joined during the year were not part of the prediction.
                int(r["g_defaulted"]) - int(r["h_new_defaulted"]),
            ]
        )
    return rows


def main() -> None:
    """Write the three tables to one workbook."""
    tables: dict[str, tuple[list[str], list[list[object]]]] = {
        "Controls": (
            "ID,Area,Control,Question,Rule,Round,Round order,Result,Passed".split(","),
            controls(),
        ),
        "Issues": (
            "ID,Issue,Severity,Severity order,Root cause,Fix,Before,After,Status".split(","),
            issues(),
        ),
        "Defaults": (
            "Segment,Portfolio,Year,PD range,Risk grade,Borrowers,Predicted,Actual".split(","),
            defaults(),
        ),
    }
    book = Workbook()
    book.remove(book.active)
    for name, (head, rows) in tables.items():
        sheet = book.create_sheet(name)
        sheet.append(head)
        for row in rows:
            sheet.append(row)
        end = f"{get_column_letter(len(head))}{len(rows) + 1}"
        sheet.add_table(Table(displayName=f"{name}Table", ref=f"A1:{end}"))
        print(name, len(rows), "rows")
    book.save(ROOT / "power_bi/data.xlsx")


if __name__ == "__main__":
    main()
