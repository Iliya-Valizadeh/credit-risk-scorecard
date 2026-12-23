"""Turn the control tests into an Excel workbook for the team and slides for management.

Reads the committed results only, so it needs no data. Every pass or fail in the workbook is
a live formula against the limit in the same row. Run it with `make pack`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ROOT
from .control_tests import CONTROLS, Control

REPORTS = ROOT / "reports"
RED, AMBER, GREEN = "DC3C3D", "FBB315", "00B894"
NAVY, BLUE, GREY = "1F3A5F", "257DE0", "A6ADB5"
RESULTS = {"Pass": GREEN, "Fail": RED, "Can't test": AMBER}
LATER = "Before any real use"
FIXED = "without_age_and_family"


@dataclass(frozen=True)
class Issue:
    """What a failed control means, why it happened and what was done about it."""

    title: str
    severity: str
    cause: str
    fix: str


ISSUES = {
    "F1": Issue(
        "The model could see age and family status",
        "High",
        "Only gender was left out at the start. A helper model that guesses missing credit "
        "scores then brought age back in.",
        "Took out every input that holds age, marital or family status and trained again.",
    ),
    "F3": Issue(
        "Young applicants were approved far less often",
        "High",
        "Young people miss payments more often in this data. Other inputs still follow age, so "
        "the gap stayed after age was taken out.",
        "Lowered the decline rate to the first one that passes.",
    ),
    "R3": Issue(
        "Some people were declined for their age or family status",
        "High",
        "The inputs that hold age and family status could be picked as reasons.",
        "Those inputs are gone, so they can't be reasons any more.",
    ),
    "R2": Issue(
        "Most decline reasons had words only a programmer could read",
        "Medium",
        "The plain words were written for an older and smaller model. New inputs fell back "
        "to their column names.",
        "Wrote plain words for every reason given. The program now stops if one is missing.",
    ),
    "M3": Issue(
        "The predicted risk was too high for one tenth of applicants",
        "Low",
        "Partly chance. Each tenth has about 6,150 people, so gaps near one point show up "
        "even when the model is right.",
        "Set the risk level again for the new model and ran the test again.",
    ),
    "G2": Issue(
        "Nobody independent has reviewed or approved the model",
        "Medium",
        "One person built it and tested it.",
        "Needs a reviewer who had no part in building it.",
    ),
    "S1": Issue(
        "The model was never tested on later applicants",
        "Medium",
        "The data has no application dates.",
        "Needs newer applicants with dates.",
    ),
}
ORDER = {"High": 0, "Medium": 1, "Low": 2}


def shown(control: Control, value: float | None) -> str:
    """A value the way a person would write it."""
    if value is None:
        return "No data"
    digits = 3 if control.id == "M1" else 0 if control.unit in ("people", "inputs", "lines") else 1
    text = f"{value:,.{digits}f}"
    if value == 1 and control.unit.endswith("s"):
        return f"1 {control.unit.removesuffix('s')}"
    return text + ("%" if control.unit == "%" else f" {control.unit}" if control.unit else "")


def issue_log(tests: dict[str, Any]) -> list[dict[str, str]]:
    """One row per control that did not pass at first, worst first."""
    rows = []
    for c, first, second in zip(CONTROLS, tests["first"], tests["second"], strict=True):
        if first["result"] == "Pass":
            continue
        issue = ISSUES[c.id]
        closed = second["result"] == "Pass"
        rows.append(
            {
                "Control": c.id,
                "Issue": issue.title,
                "Severity": issue.severity,
                "Root cause": issue.cause,
                "Fix": issue.fix,
                "Before": shown(c, first["value"]),
                "After": shown(c, second["value"]),
                "Limit": ("at most " if c.at_most else "at least ") + shown(c, c.limit),
                "Status": "Closed" if closed else "Open",
                "Owner": "Iliya Valizadeh",
                "Due": "Done" if closed else LATER,
            }
        )
    return sorted(rows, key=lambda r: ORDER[r["Severity"]])


def new_failures(tests: dict[str, Any]) -> list[str]:
    """Controls that passed at first and stopped passing after the fixes."""
    pairs = zip(tests["first"], tests["second"], strict=True)
    return [b["id"] for a, b in pairs if a["result"] == "Pass" and b["result"] != "Pass"]


def counts(tests: dict[str, Any]) -> dict[str, int]:
    """The numbers the README quotes."""

    def number(round_: str, result: str) -> int:
        return sum(row["result"] == result for row in tests[round_])

    return {
        "controls": len(CONTROLS),
        "passed_before": number("first", "Pass"),
        "failed_before": number("first", "Fail"),
        "fixed": sum(row["Status"] == "Closed" for row in issue_log(tests)),
        "passed_after": number("second", "Pass"),
    }


def approvals(fix: dict[str, Any]) -> list[tuple[str, float, float]]:
    """Age group, share approved before and share approved after the fixes."""
    rules = fix["rules"]
    after = rules.get(f"{FIXED}_fewer_declines", rules[FIXED])
    pairs = zip(rules["before"]["by_age"], after["by_age"], strict=True)
    return [(a["group"], a["approval_rate"], b["approval_rate"]) for a, b in pairs]


def gap_steps(fix: dict[str, Any]) -> list[tuple[str, float]]:
    """How the lowest approval ratio moved: as published, without the inputs, fewer declines."""
    rules = fix["rules"]
    steps = [("Before", rules["before"]), ("Age and family status taken out", rules[FIXED])]
    last = rules.get(f"{FIXED}_fewer_declines")
    if last is not None:
        steps.append((f"And {last['rate']:.0%} declined, not {rules['before']['rate']:.0%}", last))
    return [(name, rule["lowest_ratio"]) for name, rule in steps]


def gap_title(steps: list[tuple[str, float]]) -> str:
    if steps[1][1] < 0.8 <= steps[-1][1]:
        return "Taking age out did not close the gap. Declining fewer people did"
    return f"The lowest approval ratio goes from {steps[0][1]:.0%} to {steps[-1][1]:.0%}"


def build_workbook(
    tests: dict[str, Any], fix: dict[str, Any], record: dict[str, str], path: Path
) -> None:
    from openpyxl import Workbook
    from openpyxl.chart import BarChart, Reference
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.worksheet import Worksheet

    wrap = Alignment(wrap_text=True, vertical="top")

    def header(sheet: Worksheet, row: int, names: dict[str, int]) -> None:
        for i, (name, width) in enumerate(names.items(), start=1):
            cell = sheet.cell(row, i, name)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor=NAVY)
            cell.alignment = wrap
            sheet.column_dimensions[cell.column_letter].width = width
        sheet.freeze_panes = sheet.cell(row + 1, 1)

    def colour(sheet: Worksheet, area: str, words: dict[str, str]) -> None:
        for word, shade in words.items():
            fill = PatternFill("solid", bgColor=shade)
            rule = CellIsRule(operator="equal", formula=[f'"{word}"'], fill=fill)
            sheet.conditional_formatting.add(area, rule)

    book = Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = "Tests"
    sheet["A1"] = "Control tests on the credit risk model"
    sheet["A1"].font = Font(bold=True, size=14)
    sheet["A2"] = "Change a limit in column D and the results update."
    header(sheet, 7, {"Control": 9, "Area": 12, "Question": 52, "Limit": 9, "Pass if": 10,
                      "Before": 11, "Result before": 15, "After": 11, "Result after": 15,
                      "Unit": 9, "Source": 48})  # fmt: skip
    for r, (c, a, b) in enumerate(
        zip(CONTROLS, tests["first"], tests["second"], strict=True), start=8
    ):
        values = (c.id, c.area, c.question, c.limit, "at most" if c.at_most else "at least",
                  a["value"], None, b["value"], None, c.unit, c.source)  # fmt: skip
        for i, value in enumerate(values, start=1):
            sheet.cell(r, i, value).alignment = wrap
        for value_at, result_at in (("F", "G"), ("H", "I")):
            v = f"{value_at}{r}"
            sheet[v].number_format = "0.000" if c.id == "M1" else "#,##0.0" if c.unit in (
                "points", "%", "hours") else "#,##0"  # fmt: skip
            sheet[f"{result_at}{r}"] = (
                f'=IF({v}="","Can\'t test",IF(IF(E{r}="at most",{v}<=D{r},{v}>=D{r}),'
                '"Pass","Fail"))'
            )
    end = 7 + len(CONTROLS)
    for i, word in enumerate(RESULTS, start=3):
        sheet.cell(i, 5, word).font = Font(bold=True)
        sheet.cell(i, 7, f'=COUNTIF(G8:G{end},"{word}")')
        sheet.cell(i, 9, f'=COUNTIF(I8:I{end},"{word}")')
    colour(sheet, f"G8:G{end}", RESULTS)
    colour(sheet, f"I8:I{end}", RESULTS)

    issues = book.create_sheet("Issues")
    rows = issue_log(tests)
    header(issues, 1, dict(zip(rows[0], (9, 34, 10, 44, 44, 13, 13, 18, 9, 16, 18), strict=True)))
    for r, row in enumerate(rows, start=2):
        for i, text in enumerate(row.values(), start=1):
            issues.cell(r, i, text).alignment = wrap
    colour(issues, f"I2:I{len(rows) + 1}", {"Open": AMBER, "Closed": GREEN})
    colour(issues, f"C2:C{len(rows) + 1}", {"High": RED})

    ages = book.create_sheet("Approval by age")
    header(ages, 1, {"Age": 10, "Before": 12, "After": 12, "Before, against the best": 16,
                     "After, against the best": 16})  # fmt: skip
    groups = approvals(fix)
    last = len(groups) + 1
    for r, (group, before, after) in enumerate(groups, start=2):
        ages.cell(r, 1, group)
        for i, value in enumerate((before, after, f"=B{r}/MAX(B$2:B${last})",
                                   f"=C{r}/MAX(C$2:C${last})"), start=2):  # fmt: skip
            ages.cell(r, i, value).number_format = "0.0%"
    bars = BarChart()
    bars.title, bars.height, bars.width = "Share of applicants approved", 8, 16
    bars.add_data(
        Reference(ages, min_col=2, max_col=3, min_row=1, max_row=last), titles_from_data=True
    )
    bars.set_categories(Reference(ages, min_col=1, min_row=2, max_row=last))
    for series, shade in zip(bars.series, (GREY, BLUE), strict=True):
        series.graphicalProperties.solidFill = shade
    bars.y_axis.scaling.min, bars.y_axis.scaling.max = 0, 1
    bars.y_axis.number_format = "0%"
    bars.x_axis.delete = bars.y_axis.delete = False
    assert bars.title is not None and bars.legend is not None
    bars.title.overlay = bars.legend.overlay = False
    bars.legend.position = "b"
    ages.add_chart(bars, f"A{last + 3}")

    page = book.create_sheet("Model record")
    header(page, 1, {"Field": 22, "Answer": 90})
    for r, (name, text) in enumerate(record.items(), start=2):
        page.cell(r, 1, name).font = Font(bold=True)
        page.cell(r, 2, text).alignment = wrap
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


def cost_line(fix: dict[str, Any]) -> str:
    """What the fix costs, in plain words for people who approve budgets."""
    rules, auc = fix["rules"], fix["roc_auc"]
    after = rules.get(f"{FIXED}_fewer_declines", rules[FIXED])
    before = rules["before"]
    return (
        f"The cost: {after['bad_rate_among_approved']:.2%} of approved loans go bad instead of "
        f"{before['bad_rate_among_approved']:.2%}. The model itself ranks almost as well "
        f"(ROC-AUC {auc[FIXED]:.3f}, was {auc['before']:.3f})."
    )


def build_deck(tests: dict[str, Any], fix: dict[str, Any], path: Path) -> None:
    """Four slides. Each title says what the slide shows."""
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.dml.color import RGBColor
    from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)

    def slide(title: str, note: str) -> Any:
        page = deck.slides.add_slide(deck.slide_layouts[5])
        head = page.shapes.title
        head.left, head.top, head.width, head.height = (
            Inches(0.6), Inches(0.35), Inches(12.1), Inches(1.0))  # fmt: skip
        head.text = title
        line = head.text_frame.paragraphs[0]
        line.runs[0].font.size, line.runs[0].font.bold = Pt(28), True
        line.alignment = PP_ALIGN.LEFT
        box = page.shapes.add_textbox(Inches(0.6), Inches(6.65), Inches(12.1), Inches(0.6))
        box.text_frame.word_wrap = True
        box.text_frame.text = note
        box.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
        return page

    def table(page: Any, rows: list[list[str]], widths: list[float], size: int = 16) -> Any:
        shape = page.shapes.add_table(len(rows), len(rows[0]), Inches(0.6), Inches(1.5),
                                      Inches(sum(widths)), Inches(0.5 * len(rows)))  # fmt: skip
        for c, width in enumerate(widths):
            shape.table.columns[c].width = Inches(width)
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                cell = shape.table.cell(r, c)
                cell.text = text
                cell.text_frame.paragraphs[0].runs[0].font.size = Pt(size)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                if r == 0:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = RGBColor.from_string(NAVY)
        return shape.table

    log = issue_log(tests)
    closed = [row for row in log if row["Status"] == "Closed"]
    still = [row for row in log if row["Status"] == "Open"]
    passed = [sum(row["result"] == "Pass" for row in tests[k]) for k in ("first", "second")]

    page = slide(
        f"{passed[1]} of {len(CONTROLS)} controls pass now, up from {passed[0]}",
        "The limits were saved in git before the new model gave a result. It has never been "
        "used for real loans.",
    )
    body = [["What was wrong", "Before", "After", "Limit", "Status"]]
    body += [[r["Issue"], r["Before"], r["After"], r["Limit"], r["Status"]] for r in log]
    grid = table(page, body, [5.6, 1.7, 1.7, 1.9, 1.2])
    for r, row in enumerate(log, start=1):
        cell = grid.cell(r, 4)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor.from_string(
            GREEN if row["Status"] == "Closed" else AMBER
        )

    page = slide(
        f"{len(closed)} problems are fixed and tested again",
        "Full list with owners and dates in control_pack.xlsx.",
    )
    body = [["Problem", "Why it happened", "What I did"]]
    body += [[r["Issue"], r["Root cause"], r["Fix"]] for r in closed]
    table(page, body, [3.3, 4.6, 4.2], 14)

    steps = gap_steps(fix)
    page = slide(gap_title(steps), cost_line(fix))
    data = CategoryChartData()
    data.categories = [name for name, _ in steps]
    data.add_series("Approval of the lowest age group against the best", [v for _, v in steps])
    chart = page.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.9), Inches(12.1), Inches(4.6), data
    ).chart
    chart.has_title = chart.has_legend = False
    chart.category_axis.tick_labels.font.size = Pt(16)
    chart.value_axis.visible = chart.value_axis.has_major_gridlines = False
    chart.value_axis.minimum_scale, chart.value_axis.maximum_scale = 0, 1
    plot = chart.plots[0]
    plot.gap_width = 80
    for i, (_, value) in enumerate(steps):
        fill = plot.series[0].points[i].format.fill
        fill.solid()
        fill.fore_color.rgb = RGBColor.from_string(BLUE if value >= 0.8 else GREY)
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.font.size, labels.position = Pt(18), XL_LABEL_POSITION.OUTSIDE_END
    labels.number_format, labels.number_format_is_linked = "0.0%", False
    box = page.shapes.add_textbox(Inches(0.6), Inches(1.3), Inches(12.1), Inches(0.5))
    box.text_frame.text = (
        "Approval of people aged 20 to 29 against the best age group. 80% passes. All three bars "
        "are the single LightGBM."
    )
    box.text_frame.paragraphs[0].runs[0].font.size = Pt(16)

    page = slide(
        f"{len(still)} issues stay open, so the model must stay out of real use",
        "A bank would close these before the model could decide on a single loan.",
    )
    body = [["Open issue", "Why it is still open", "What it needs"]]
    body += [[r["Issue"], r["Root cause"], r["Fix"]] for r in still]
    table(page, body, [3.6, 4.2, 4.3])
    path.parent.mkdir(parents=True, exist_ok=True)
    deck.save(str(path))


def main(reports: Path = REPORTS) -> None:
    tests, fix, record = (
        json.loads((reports / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("control_tests", "age_fix", "model_record")
    )
    worse = new_failures(tests)
    if worse:
        print(f"these passed before and don't now: {', '.join(worse)}")
    build_workbook(tests, fix, record, reports / "control_pack.xlsx")
    build_deck(tests, fix, reports / "control_pack.pptx")
    summary = json.dumps(counts(tests), indent=1) + "\n"
    (reports / "control_summary.json").write_text(summary, encoding="utf-8", newline="\n")
    for row in issue_log(tests):
        print(f"{row['Status']:<7}{row['Severity']:<7}{row['Issue']}: {row['Before']} to "
              f"{row['After']}")  # fmt: skip


if __name__ == "__main__":
    main()
