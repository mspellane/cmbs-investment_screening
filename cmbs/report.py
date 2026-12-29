"""Page layout, tables and charts for the investment review, and the HTML-to-PDF step."""
from __future__ import annotations

import base64
import html
import subprocess
from pathlib import Path

import pandas as pd

BLUE, ORANGE, INK, SECONDARY, GRID, AXIS, GREY = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b0b0b0"

CSS = """
@page { size: Letter; }
* { box-sizing: border-box; }
html { font-family: "Inter", "Helvetica Neue", Arial, sans-serif; font-size: 9.1pt; line-height: 1.43; color: #191919;
       -webkit-print-color-adjust: exact; }
td.r, th.r, .facts { font-feature-settings: "tnum" 1, "lnum" 1; }
body { margin: 0; }
.kicker { font-size: 7.4pt; letter-spacing: 0.13em; text-transform: uppercase; color: #1f3a5f; font-weight: 650; }
h1 { font-size: 21pt; font-weight: 650; letter-spacing: -0.012em; margin: 3pt 0 2pt; line-height: 1.15; }
.subtitle { font-size: 10.8pt; color: #444; margin: 0 0 9pt; }
.meta { display: flex; gap: 22pt; border-top: 1.6pt solid #1f3a5f; border-bottom: 0.5pt solid #c2c2c2; padding: 5pt 0 6pt; margin-bottom: 11pt; font-size: 8pt; }
.meta div span { display: block; font-size: 6.6pt; letter-spacing: 0.08em; text-transform: uppercase; color: #666; font-weight: 600; }
h2 { font-size: 12.4pt; font-weight: 650; color: #1f3a5f; margin: 17pt 0 6pt; padding-bottom: 3pt; border-bottom: 1pt solid #1f3a5f; break-after: avoid; }
h2 .num { color: #7d8ea3; font-weight: 500; margin-right: 5pt; }
h3 { font-size: 9.5pt; font-weight: 650; margin: 10pt 0 3pt; break-after: avoid; }
p { margin: 0 0 6pt; }
.lead { font-size: 10pt; line-height: 1.45; }
ul { margin: 0 0 6pt; padding-left: 12pt; }
li { margin-bottom: 3.5pt; }
table { border-collapse: collapse; width: 100%; margin: 3pt 0 9pt; font-size: 8.2pt; break-inside: avoid; }
th { text-align: left; font-weight: 600; color: #444; font-size: 7.4pt; line-height: 1.25; border-bottom: 0.9pt solid #191919; padding: 3pt 6pt; vertical-align: bottom; }
td { border-bottom: 0.4pt solid #d9d9d9; padding: 3.2pt 6pt; vertical-align: top; }
th:first-child, td:first-child { padding-left: 0; }
th:last-child, td:last-child { padding-right: 0; }
th.r, td.r { text-align: right; }
th.c, td.c { text-align: center; }
table.tight td, table.tight th { white-space: nowrap; }
tr.muted td { color: #666; }
.chip { display: inline-block; padding: 1.2pt 6pt; border-radius: 2pt; font-size: 7.3pt; font-weight: 650; letter-spacing: 0.02em; white-space: nowrap; line-height: 1.35; }
.chip.buy { background: #1f3a5f; color: #fff; border: 0.8pt solid #1f3a5f; }
.chip.no { background: #fff; color: #b4480f; border: 0.8pt solid #b4480f; }
.chip.avoid { background: #b4480f; color: #fff; border: 0.8pt solid #b4480f; }
.chip.neutral { background: #fff; color: #555; border: 0.8pt solid #999; }
figure { margin: 5pt 0 9pt; break-inside: avoid; }
figure img { width: 100%; display: block; }
.exhibit { font-size: 7.4pt; letter-spacing: 0.08em; text-transform: uppercase; color: #666; font-weight: 600; margin-bottom: 3pt; }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 16pt; }
.review { border-top: 1.2pt solid #1f3a5f; padding-top: 6pt; margin-top: 11pt; break-inside: avoid; }
.review-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4pt; }
.review-head .title { font-size: 11.5pt; font-weight: 650; }
.review-head .title small { font-size: 8.2pt; font-weight: 400; color: #555; margin-left: 8pt; }
.facts { display: grid; grid-template-columns: repeat(6, 1fr); gap: 6pt 12pt; border-top: 0.4pt solid #d9d9d9; border-bottom: 0.4pt solid #d9d9d9;
         padding: 5pt 0; margin-bottom: 6pt; font-size: 8.4pt; font-weight: 600; }
.facts span { display: block; font-size: 6.5pt; font-weight: 500; color: #666; letter-spacing: 0.04em; text-transform: uppercase; margin-bottom: 0.5pt; white-space: nowrap; }
.facts div { white-space: nowrap; }
.review-text { columns: 2; column-gap: 20pt; font-size: 8.7pt; line-height: 1.42; }
.review-text p { break-inside: avoid; margin-bottom: 5pt; }
.label { font-weight: 650; }
.note { font-size: 7.5pt; color: #666; line-height: 1.4; }
.notice { font-size: 7.4pt; color: #555; border-top: 0.5pt solid #c2c2c2; padding-top: 6pt; margin-top: 12pt; line-height: 1.4; }
.pagebreak { break-before: page; }
.keep { break-inside: avoid; }
"""

CHIP = {"Buy": "buy", "Neutral": "neutral", "Not recommended": "no", "Avoid": "avoid", "Review only": "neutral"}


def rounded(frame: pd.DataFrame, places: int) -> pd.DataFrame:
    """The frame with its numeric columns rounded; dates and text are left as they are."""
    out = frame.copy()
    numeric = out.select_dtypes("number").columns
    out[numeric] = out[numeric].round(places)
    return out


def esc(value) -> str:
    return html.escape(str(value))


def chip(recommendation: str) -> str:
    return f'<span class="chip {CHIP[recommendation]}">{esc(recommendation)}</span>'


def facts_strip(items: list) -> str:
    return '<div class="facts">' + "".join(f"<div><span>{esc(label)}</span>{value}</div>" for label, value in items) + "</div>"


def table(headers: list, rows: list, align: str, row_classes: list | None = None, tight: bool = False) -> str:
    """`align` has one letter per column: l, r or c. Cells are already HTML."""
    cls = lambda k: "" if align[k] == "l" else f' class="{align[k]}"'
    head = "".join(f"<th{cls(k)}>{h}</th>" for k, h in enumerate(headers))
    body = ""
    for n, row in enumerate(rows):
        tag = f' class="{row_classes[n]}"' if row_classes and row_classes[n] else ""
        body += f"<tr{tag}>" + "".join(f"<td{cls(k)}>{cell}</td>" for k, cell in enumerate(row)) + "</tr>"
    opening = '<table class="tight">' if tight else "<table>"
    return f"{opening}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def image(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def day(when) -> str:
    return pd.Timestamp(when).strftime("%-d %B %Y")


def month(when) -> str:
    return pd.Timestamp(when).strftime("%b %Y")


def money(amount: float) -> str:
    return f"${amount / 1e6:,.1f}m"


def join(items: list) -> str:
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def render(page: Path, pdf: Path, footer: str) -> None:
    done = subprocess.run(["node", str(Path(__file__).resolve().parent / "render_pdf.js"), str(page), str(pdf), footer], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr)


# ---------------------------------------------------------------------------------------------------------------
# charts

def _axes(width: float, height: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width, height), dpi=200)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="both", labelsize=7, colors=SECONDARY, length=0)
    ax.set_axisbelow(True)
    return plt, fig, ax


def chart_income(loans: pd.DataFrame, path: Path, weak: float = 0.85) -> None:
    """Change in each property's net cash flow since underwriting, largest loans first."""
    shown = loans[loans["income_ratio"].notna() & ((loans["share_pct"] >= 2.0) | (loans["income_ratio"] < weak))].sort_values("balance")
    change = 100.0 * (shown["income_ratio"] - 1.0)
    plt, fig, ax = _axes(7.2, 0.142 * len(shown) + 0.42)
    ax.barh(range(len(shown)), change, color=[ORANGE if r < weak else BLUE for r in shown["income_ratio"]], height=0.62)
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([f"{name[:34]}  ${balance / 1e6:,.0f}m" for name, balance in zip(shown["name"], shown["balance"])], fontsize=6.6, color=INK)
    ax.axvline(0, color=AXIS, linewidth=0.8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    span = max(abs(change.min()), abs(change.max()))
    ax.set_xlim(-span - 12, span + 12)
    for y, value in enumerate(change):
        ax.text(value + (1.2 if value >= 0 else -1.2), y, f"{value:+.0f}%", va="center", ha="left" if value >= 0 else "right", fontsize=6.4, color=INK)
    ax.set_xlabel("Net cash flow, latest reported and annualised, against underwriting", fontsize=7, color=SECONDARY)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0")
    ax.set_ylim(-0.6, len(shown) - 0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def chart_protection(support: pd.Series, scenario_loss: dict, path: Path) -> None:
    """Credit support of each class today, against the pool loss in each scenario."""
    support = support[::-1]
    plt, fig, ax = _axes(7.2, 0.24 * len(support) + 0.9)
    ax.barh(range(len(support)), support, color=BLUE, height=0.6)
    ax.set_yticks(range(len(support)))
    ax.set_yticklabels(support.index, fontsize=7, color=INK)
    for y, value in enumerate(support):
        ax.text(value + 0.25, y, f"{value:.1f}%", va="center", ha="left", fontsize=6.6, color=INK)
    top = len(support) - 0.35
    ranked = sorted(scenario_loss.items(), key=lambda item: item[1])
    for n, (label, loss) in enumerate(ranked):           # labels step down to the right so that close lines do not collide
        height = top + 0.25 + 0.62 * (len(ranked) - 1 - n)
        ax.plot([loss, loss], [-0.6, height + 0.25], color=ORANGE, linewidth=1.0, linestyle=(0, (4, 2)))
        ax.text(loss + 0.2, height, f"{label}: {loss:.1f}% lost", ha="left", va="bottom", fontsize=6.4, color=INK)
    ax.set_ylim(-0.6, top + 0.62 * len(ranked) + 0.45)
    ax.set_xlim(0, max(support.max(), max(scenario_loss.values())) + 3)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel("Credit support: share of the pool that must be lost before the class loses principal", fontsize=7, color=SECONDARY)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def chart_record(table: pd.DataFrame, path: Path, width: float = 7.2, row_height: float = 0.3, compact: bool = False, years: str = "ten") -> None:
    """Share of classes of each rating that defaulted within ten years: the range across start years and the average,
    with the average for companies of the same rating beside it. `table` has columns mean, low, high, corporate."""
    table = table[::-1]
    plt, fig, ax = _axes(width, row_height * len(table) + 0.75)
    rows = range(len(table))
    ax.hlines(rows, table["low"], table["high"], color=BLUE, linewidth=5, alpha=0.3)
    ax.scatter(table["mean"], rows, color=BLUE, s=30, zorder=3)
    ax.scatter(table["corporate"], rows, color=ORANGE, s=30, zorder=3, marker="D")
    for y, (mean, high, corporate) in enumerate(zip(table["mean"], table["high"], table["corporate"])):
        ax.text(high + 1.0, y, f"{mean:.1f}%, up to {high:.0f}%" if compact else f"{mean:.1f}% on average, up to {high:.0f}%", va="center", ha="left", fontsize=6.6, color=INK)
    top = len(table) - 1
    ax.annotate("CMBS classes: average and range" if compact else "CMBS classes: average and range across start years", (table["mean"].iloc[-1], top), xytext=(0, 11),
                textcoords="offset points", ha="left", fontsize=6.8, color=INK, fontweight="bold")
    ax.annotate("Companies: average", (table["corporate"].iloc[0], 0), xytext=(0, -13), textcoords="offset points", ha="left", fontsize=6.8, color=INK, fontweight="bold")
    ax.set_yticks(list(rows))
    ax.set_yticklabels(table.index, fontsize=7.2, color=INK)
    ax.set_ylim(-0.95, top + 0.9)
    ax.set_xlim(-1, table["high"].max() + (30 if compact else 24))
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel(f"Share that defaulted within {years} years", fontsize=7, color=SECONDARY)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=200)
    plt.close(fig)
