"""One-page research summary: what the record and the market say about conduit CMBS classes, and what follows for two deals.

    python run_cmbs_memo.py

Every figure is read from the saved results of the other scripts, except the two marked below, which are the
results of the review before appraisal reductions were modelled.
"""
from __future__ import annotations

import json

import pandas as pd

from cmbs import library, record as rec
from cmbs.report import CSS, chart_record, chip, esc, image, render, table

OUT = library.ROOT / "outputs" / "cmbs_memo"
REVIEW = library.ROOT / "outputs" / "cmbs_review"
MARKET = library.ROOT / "outputs" / "cmbs_market"
PDF = library.ROOT / "reports" / "CMBS research summary.pdf"
STEP_B, STEP_AS = "AA over junior AAA", "Junior AAA over the last senior class"
A_S_LOSS_BEFORE = (0.9, 2.9)        # % of Class A-S written off in the two worst-vintage scenarios before appraisal reductions were modelled

EXTRA_CSS = """
html { font-size: 8.5pt; line-height: 1.37; }
h1 { font-size: 16pt; margin: 2pt 0 3pt; }
.subtitle { font-size: 9.5pt; margin: 0 0 5pt; }
h2 { font-size: 10.4pt; margin: 8pt 0 4pt; padding-bottom: 2pt; }
p { margin: 0 0 4pt; }
ul { margin: 2pt 0 3pt; padding-left: 12pt; }
li { margin-bottom: 2.4pt; }
table { margin: 2pt 0 4pt; font-size: 8pt; }
.cols { gap: 14pt; grid-template-columns: 1.28fr 1fr; }
figure { margin: 0; }
.small { font-size: 7.6pt; color: #555; border-top: 0.5pt solid #c2c2c2; padding-top: 4pt; margin-top: 6pt; }
"""


def build() -> str:
    record = rec.load()
    cmbs, companies = rec.by_start(record, "cmbs"), rec.by_start(record, "corporate")
    mean = lambda rating, table=cmbs: float(table.loc[rating].mean())
    after_crisis = [y for y in cmbs.columns if y >= 2009]
    three = rec.by_start(record, "cmbs", years=3)
    market = json.loads((MARKET / "summary.json").read_text())
    by_year = pd.read_csv(MARKET / "class_gaps_by_year.csv")
    year = int(by_year["year"].max())
    now = by_year[by_year["year"] == year].set_index("step")["median_gap_bp"]
    deals_now = by_year[by_year["year"] == year].set_index("step")["deals"]
    gaps = pd.DataFrame(market["gaps"]).set_index("step")
    c = pd.read_csv(REVIEW / "bnk47_classes.csv").set_index("class")
    losses = pd.read_csv(REVIEW / "bnk47_class_losses.csv", index_col=0)
    checks = json.loads((REVIEW / "bnk47_summary.json").read_text())
    older = json.loads((REVIEW / "bnk9_summary.json").read_text())
    d = pd.read_csv(REVIEW / "bnk9_classes.csv").set_index("class")

    extra = mean("AA-") - mean("AAA")                                            # points more defaults over ten years
    extra_later = float(cmbs.loc["AA-", after_crisis].mean() - cmbs.loc["AAA", after_crisis].mean())   # the same on the start years after 2008
    keeps = lambda paid: 100.0 * paid * 10.0 / (100.0 * extra)                   # loss on default at which ten years of the extra spread are used up
    twin_later = str((companies.loc[rec.ORDER[:16], after_crisis].mean(axis=1) - cmbs.loc["AA-", after_crisis].mean()).abs().idxmin())
    twin = {r: rec.corporate_twin(record, mean(r)) for r in ("AA-", "A")}
    corporate_at_7 = market["corporate_spread_7y_bp"]
    levels = pd.read_csv(MARKET / "spread_levels_by_year.csv").set_index("year").loc[year]
    share = 100.0 * levels["B"] / corporate_at_7["BB"]
    assert twin["AA-"] == "BB" and 40 < share < 65 and three.loc["A"].idxmax() == three.columns.max()
    assert keeps(now[STEP_B]) < 100.0 < 10.0 * now[STEP_B] / extra_later and twin_later == "BB+"
    later = checks["later_windows"]
    assert not later["B"]["passes"] and not later["C"]["passes"] and later["A-S"]["passes"]
    assert list(c.loc[["A-5", "A-S", "B", "C"], "recommendation"]) == ["Neutral", "Buy", "Not recommended", "Not recommended"]
    as_now = float(losses.loc["A-S", ["Worst vintage", "Worst vintage, early"]].max())
    both = (checks["checks"], older["checks"])
    cells = sum(k["decrement_cells"] for k in both)
    months = sum(k["history_months"] for k in both)
    month_gap = max(max(k["history_gap"].values()) for k in both)
    assert all(k["decrement_matched"] == k["decrement_cells"] for k in both) and month_gap < 1.0
    assert list(d.loc[["A-4", "A-S", "D"], "recommendation"]) == ["Buy", "Buy", "Avoid"]
    park, orland = older["liquidations"]["7"], older["liquidations"]["25"]
    office = older["office"]
    mm = lambda amount: f"${amount / 1e6:,.1f}m"

    OUT.mkdir(parents=True, exist_ok=True)
    shown = ["AAA", "AA-", "A", "BBB", "BBB-"]
    chart = pd.DataFrame({"mean": cmbs.loc[shown].mean(axis=1), "low": cmbs.loc[shown].min(axis=1), "high": cmbs.loc[shown].max(axis=1), "corporate": companies.loc[shown].mean(axis=1)})
    chart_record(chart, OUT / "default_record.png", width=3.3, row_height=0.33, compact=True)
    chart.round(2).to_csv(OUT / "default_record.csv")

    h: list[str] = []
    add = h.append
    add(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}{EXTRA_CSS}</style></head><body>")
    add('<div class="kicker">Research summary &nbsp;·&nbsp; Conduit CMBS</div>')
    add("<h1>CMBS ratings have carried far more risk than the same ratings on companies. Whether the middle of the stack is paid for it depends on a repeat of "
        "2005 to 2008.</h1>")
    add(f"<p class='subtitle'>What eleven years of SEC-filed rating records and {market['class_months']:,} fund valuations of {market['deals']} conduit deals say, and what "
        f"follows for two deals.</p>")

    add("<div class='cols'><div>")
    add("<h2>What was found</h2><ul>"
        f"<li><b>The record.</b> Over ten-year windows starting 2005 to 2015, {mean('AA-'):.0f}% of AA- CMBS classes and {mean('A'):.0f}% of single-A classes defaulted. For "
        f"companies with those ratings the figures are {mean('AA-', companies):.1f}% and {mean('A', companies):.1f}%. The CMBS classes have the record of companies rated "
        f"{twin['AA-']} and {twin['A']}.</li>"
        f"<li><b>It is not only 2008.</b> In the seven start years after it, {cmbs.loc['AA-', after_crisis].mean():.1f}% and {cmbs.loc['A', after_crisis].mean():.1f}% defaulted: "
        f"lower, and still far above companies.</li>"
        f"<li><b>With the crisis years in the record, the first step down is not paid for.</b> The AA class pays a median {now[STEP_B]:.0f} basis points more than the junior "
        f"AAA class in {year} ({deals_now[STEP_B]:.0f} deals; {gaps.loc[STEP_B, 'median']:.0f} across {gaps.loc[STEP_B, 'deals']:.0f} deals since 2019), for {extra:.1f} points "
        f"more defaults. That covers the extra losses only if a default costs less than {keeps(now[STEP_B]):.0f}% of the class, and these classes are thin. Its record is that "
        f"of BB companies, whose bonds pay about {corporate_at_7['BB']:.0f} over Treasuries against its {levels['B']:.0f}.</li>"
        f"<li><b>Without them, it is.</b> On the seven later start years the AA class defaulted {extra_later:.1f} points more often than AAA, which {now[STEP_B]:.0f} basis points "
        f"a year covers even if every default takes the whole class, and its record is that of companies rated {twin_later}.</li>"
        f"<li><b>The junior AAA class is the better-paid step.</b> It pays {now[STEP_AS]:.0f} basis points more than the last senior class, and in the record AAA classes "
        f"defaulted {mean('AAA'):.1f}% of the time.</li></ul>")
    add("</div><div>")
    add('<figure><div class="exhibit">Share that defaulted within ten years, by rating</div>'
        f'<img src="{image(OUT / "default_record.png")}"></figure>')
    add("<p class='note'>S&amp;P-rated classes and companies, by rating at the start of ten-year windows starting 2005 to 2015. Diamonds: companies. "
        "Source: S&amp;P Global Ratings, Form NRSRO, Exhibit 1, filings of 2016 to 2026.</p>")
    add("</div></div>")

    add("<h2>What it means for a desk</h2>")
    add(f"<p>Two transactions are reviewed in full on one model: BANK 2024-BNK47, two years old, and BANK 2017-BNK9, a year from its loans' maturity. The model reproduces all "
        f"{cells} cells of their prospectus decrement tables and each of their {months} monthly trustee statements on file to within ${month_gap:.2f} on any class. A class "
        f"is a Buy only if it earns more than it would lose in a bad case, pays more than corporate bonds with the same expected loss, and yields more than it costs to "
        f"finance. The table is the newer deal.</p>")
    labels = ["Ratings at issue", "Spread over Treasuries (bp)", "Classes so rated that defaulted in ten years", "Loss if it defaults, from the model", "Expected loss a year (bp)",
              "Corporate bonds with that expected loss, and their spread (bp)", "Margin over those bonds (bp)", "Recommendation"]
    cell = lambda v: "none" if v < 0.05 else f"{v:.0f}%" if v >= 9.95 else f"{v:.1f}%"
    columns = []
    for n in ("A-5", "A-S", "B", "C"):
        row = c.loc[n]
        el = row["expected_loss_bp"]
        columns.append([esc(" / ".join(p.replace("(sf)", "").replace("sf", "") for p in row["ratings"].split("/"))), f"{row['spread_bp']:.0f}", f"{row['chance_pct']:.1f}%",
                        cell(row["loss_if_default_pct"]), "none" if el < 0.05 else f"{el:.0f}" if el >= 1 else "under 1", f"{esc(row['same_loss_as'])}, {row['hurdle_bp']:.0f}",
                        f"{row['margin_over_hurdle_bp']:+.0f}", chip(row["recommendation"])])
    rows = [[f"<b>{label}</b>"] + [col[k] for col in columns] for k, label in enumerate(labels)]
    add(table(["", "Class A-5<br>senior AAA", "Class A-S<br>junior AAA", "Class B", "Class C"], rows, "lrrrr", tight=True))
    add(f"<ul><li><b>Buy the junior AAA class.</b> It yields {100 * (c.loc['A-S', 'yield_pct'] - c.loc['A-5', 'yield_pct']):.0f} basis points more than the senior class and keeps its margin "
        f"unless a default costs more than {c.loc['A-S', 'spare_loss_pct']:.0f}% of its principal. In a repeat of the worst vintage it loses {as_now:.1f}%.</li>"
        f"<li><b>Leave the two classes below it.</b> Each is under 5% of the pool, so a loss that reaches it takes all of it. Class B would be paid for its risk only if a default "
        f"cost less than {c.loc['B', 'spare_loss_pct']:.0f}% of its principal, and Class C less than {c.loc['C', 'spare_loss_pct']:.0f}%. Leaving out the crisis years they "
        f"still fall {-later['B']['margin_bp']:.0f} and {-later['C']['margin_bp']:.0f} basis points short.</li>"
        f"<li><b>The older deal shows where that ends.</b> It has written {mm(older['written_off'])} off its lowest class. Its senior and junior AAA classes still lose nothing "
        f"in any scenario and are Buys at {d.loc['A-4', 'spread_bp']:.0f} and {d.loc['A-S', 'spread_bp']:.0f} basis points over Treasuries. Its BBB- class, valued at "
        f"{older['class_d_mark']:.0f} cents on the dollar, is whole only if one office building fetches {100 * office['floor']['D'] / office['appraisal']:.0f}% of its appraisal.</li></ul>")

    add("<h2>What was tested and changed</h2><ul>"
        "<li><b>The headline.</b> An earlier version said the middle of the stack is paid about half as much for its risk. That holds only with 2005 to 2008 in the "
        "record, and the summary now says so.</li>"
        f"<li><b>Appraisal reductions.</b> Modelling the cut-back in advances that the servicing agreement requires raised Class A-S's loss in a repeat of the worst vintage "
        f"from at most {A_S_LOSS_BEFORE[1]:.1f}% of principal to {as_now:.1f}%.</li>"
        f"<li><b>Real losses.</b> The newer deal has had none, so the engine was run against the older deal's. Given only the dates and sale proceeds of its two "
        f"liquidations, it puts the principal lost at {mm(park['loss_engine'])} and {mm(orland['loss_engine'])}; the trustee reported {mm(park['loss_reported'])} and "
        f"{mm(orland['loss_reported'])}.</li></ul>")
    add("<p class='small'><b>Limits.</b> The record covers every CMBS class S&amp;P rated, of every type and age, in overlapping windows, and gives how often classes defaulted, "
        "not how much they lost. Prices are fund valuations, mostly from pricing services, not trades. Two "
        "transactions on one shelf are modelled, and the engine has been run against two real liquidations. Analysis of public data, not investment advice.</p>")
    add("</body></html>")
    return "\n".join(h)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    page = OUT / "research_summary.html"
    page.write_text(build())
    render(page, PDF, "Conduit CMBS · Research summary · Not investment advice")
    print(f"Wrote {PDF}")


if __name__ == "__main__":
    main()
