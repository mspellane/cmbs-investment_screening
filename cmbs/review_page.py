"""The parts of an investment review that are the same for every deal: the tables, exhibits and standing notes.

A Page builds the review (cmbs.review) and the checks (cmbs.library), saves the tables behind it, and offers one
method for each standard part. What is particular to a deal, its opening, its conclusions and the paragraph on each
class, is written by the deal's narrative module (cmbs/narrative_<deal>.py), which calls these in order.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from . import library, record as rec, review as rv
from .report import CSS, chart_income, chart_protection, chart_record, chip, day, esc, facts_strip, image, join, money, month, rounded, table

OUT = library.ROOT / "outputs" / "cmbs_review"
MARKET = library.ROOT / "outputs" / "cmbs_market"
SHORT = {rv.BASE: "No further<br>defaults", rv.TODAY: "Today's<br>income", "Income 15% lower": "Income<br>15% lower", "Income 30% lower": "Income<br>30% lower",
         "Historical average": "Historical<br>average", "Worst vintage": "Worst<br>vintage", "Worst vintage, early": "Worst vintage,<br>early"}
STEPS = {"A-S": "Junior AAA over the last senior class", "B": "AA over junior AAA", "C": "Single-A over junior AAA"}
WORDS = {3: "three", 10: "ten"}
NOTICE = ("This review is an analytical exercise based on public filings and a quantitative model. It is not investment advice, an offer or a solicitation, "
          "and it does not take account of any investor's objectives, constraints or funding.")


def ratings(text: str) -> str:
    return " / ".join(part.replace("(sf)", "").replace("sf", "") for part in text.split("/")) if text else "Not rated"


def loss_cell(value: float) -> str:
    return "none" if value < rv.NO_LOSS else f"{value:.0f}%" if value >= 9.95 else f"{value:.1f}%"


def when(window: str, last: bool = True) -> str:
    """One end of a repayment window such as "08/27 to 12/27", as "August 2027"."""
    text = window.split(" to ")[-1 if last else 0]
    return pd.to_datetime(text, format="%m/%y").strftime("%B %Y")


def pct(value: float) -> str:
    return "n/a" if value != value else f"{100 * value:.0f}%"


class Page:
    def __init__(self, key: str, as_of: date):
        self.key, self.as_of = key, as_of
        r = self.r = rv.build(key, as_of)
        self.pos, self.deal, self.c = r.position, r.position.deal, r.classes
        self.checks = library.tie_out_summary(key)
        loans = self.loans = r.position.loans.copy()
        loans["flag"] = rv.flags(loans)
        self.base = r.runs[rv.BASE]
        self.order = list(self.c.index)
        self.seniors = [n for n in self.deal.senior_principal if n in self.c.index]
        named = [n for n in self.order if n in self.seniors]                 # in the order the prospectus lists them
        self.senior_label = join(named) if len(named) <= 2 else f"{named[0]} to {named[-1]}"
        self.subordinate = [n for n in self.deal.subordinate if n in self.c.index]
        self.priced = [n for n in self.order if self.c.loc[n, "price"] == self.c.loc[n, "price"]]
        self.valued = [n for n in self.order if self.c.loc[n, "price_basis"] == self.c.loc[n, "price_basis"]]
        self.unread = [n for n in self.valued if self.c.loc[n, "price_basis"] == "unread"]
        self.tested = [n for n in self.priced if self.c.loc[n, "hurdle_bp"] == self.c.loc[n, "hurdle_bp"]]
        self.need = r.hurdles.points["margin_needed_bp"]
        self.years, self.years_word = r.record_years, WORDS[r.record_years]
        self.report = month(date(self.pos.report_month[0], self.pos.report_month[1], 1))
        self.worst_loss = float(r.pools.loc[list(rv.WORST), "pool_loss_pct"].max())
        self.h: list[str] = []
        self.sections = 0

        market = self.market = json.loads((MARKET / "summary.json").read_text())
        gaps = pd.read_csv(MARKET / "class_gaps_by_year.csv")
        self.market_year = int(gaps["year"].max())
        self.market_now = gaps[gaps["year"] == self.market_year].set_index("step")
        self.market_all = pd.DataFrame(market["gaps"]).set_index("step")
        c, ref = self.c, r.reference
        above = {"A-S": ref, "B": "A-S", "C": "A-S"}
        self.own_steps = {n: float(c.loc[n, "spread_bp"] - c.loc[above[n], "spread_bp"]) for n in STEPS if n in self.priced and above[n] in self.priced
                          and not c.loc[n, "price_carried"]}

        rated = sorted({x for x in c["rating"].dropna() if x in rec.ORDER}, key=rec.ORDER.index)
        cmbs, corporate = rec.by_start(r.record, "cmbs", self.years), rec.by_start(r.record, "corporate", self.years)
        self.record_all = cmbs
        self.record_table = pd.DataFrame({"mean": cmbs.loc[rated].mean(axis=1), "low": cmbs.loc[rated].min(axis=1), "high": cmbs.loc[rated].max(axis=1),
                                          "worst_start": cmbs.loc[rated].idxmax(axis=1), "corporate": corporate.reindex(rated).mean(axis=1)})
        self.record_table["twin"] = [rec.corporate_twin(r.record, m, self.years) for m in self.record_table["mean"]]
        self.starts = (int(cmbs.columns.min()), int(cmbs.columns.max()))
        self._save()

    # -----------------------------------------------------------------------------------------------------------
    def path(self, name: str) -> Path:
        return OUT / f"{self.key}_{name}"

    def _save(self) -> None:
        r, c, loans, pos = self.r, self.c, self.loans, self.pos
        OUT.mkdir(parents=True, exist_ok=True)
        chart_income(loans, self.path("income_against_underwriting.png"))
        support = pd.concat([pd.Series({self.senior_label: c.loc[self.seniors[-1], "support_pct"]}), c.loc[self.subordinate, "support_pct"]])
        lines = {label: r.pools.loc[label, "pool_loss_pct"] for label in (rv.TODAY, "Historical average", "Income 30% lower", "Worst vintage")}
        chart_protection(support, lines, self.path("credit_support_against_scenarios.png"))
        chart_record(self.record_table, self.path("default_record_by_rating.png"), years=self.years_word)
        rounded(c, 4).to_csv(self.path("classes.csv"))
        r.losses.round(3).to_csv(self.path("class_losses.csv"))
        r.yields.round(4).to_csv(self.path("class_yields.csv"))
        r.lives.round(3).to_csv(self.path("class_lives.csv"))
        r.pools.round(3).to_csv(self.path("scenarios.csv"))
        (100 * r.breakeven).round(2).to_csv(self.path("breakeven_chance.csv"))
        self.record_table.round(3).to_csv(self.path("record_by_rating.csv"))
        rounded(loans.drop(columns=["report_end"]), 4).to_csv(self.path("loans_today.csv"))
        self.checks["history"].round(4).to_csv(self.path("statement_replay.csv"))
        plain = {k: v for k, v in self.checks.items() if k not in ("runs", "replay", "history", "carried")}
        summary = {"deal": self.deal.name, "as_of": self.as_of.isoformat(), "settlement": r.settlement.isoformat(), "latest_report": f"{pos.report_month[0]}-{pos.report_month[1]:02d}",
                   "treasury_curve_date": r.curve_date.isoformat(), "pool_balance": pos.pool_balance, "loans": len(loans), "loans_current": int((loans["status_code"] == "0").sum()),
                   "record_years": self.years, "reference_class": r.reference, "recommendations": c["recommendation"].to_dict(), "credit_views": c["view"].to_dict(),
                   "own_steps_bp": self.own_steps, "market_steps_bp": {k: float(self.market_now.loc[v, "median_gap_bp"]) for k, v in STEPS.items()}, "checks": plain}
        self.path("summary.json").write_text(json.dumps(summary, indent=1, default=float))

    def remember(self, **items) -> None:
        """Add figures particular to the deal to its saved summary, for the scripts that read it."""
        summary = json.loads(self.path("summary.json").read_text())
        self.path("summary.json").write_text(json.dumps(summary | items, indent=1, default=float))

    def add(self, text: str) -> None:
        self.h.append(text)

    def html(self) -> str:
        return "\n".join(self.h + ["</body></html>"])

    # ----------------------------------------------------------------------------------------------------------- front page
    def open(self, kicker: str = "Conduit CMBS, seasoned") -> None:
        r, c = self.r, self.c
        marks = pd.to_datetime(c["mark_date"].dropna())
        self.add(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>")
        self.add(f'<div class="kicker">Investment review &nbsp;·&nbsp; {esc(kicker)}</div>')
        self.add(f"<h1>{esc(self.deal.name)}</h1>")
        self.add("<p class='subtitle'>Credit view, valuation and recommendation for each class of certificates</p>")
        self.add("<div class='meta'>" + "".join(f"<div><span>{label}</span>{value}</div>" for label, value in (
            ("Prepared", day(self.as_of)), ("Latest trustee report", self.report), ("Indicative prices for settlement", day(r.settlement)),
            ("Treasury yields of", day(r.curve_date)), ("Fund valuations of", f"{month(marks.min())} to {month(marks.max())}"))) + "</div>")

    def lead(self, text: str) -> None:
        self.add(f"<p class='lead'>{text}</p>")

    def recommendations(self, extra: str = "") -> None:
        r, c = self.r, self.c
        rows, tags = [], []
        for n in self.order:
            row = c.loc[n]
            has, unread = n in self.priced, n in self.unread
            worst = "n/a" if row["kind"] != "principal" else loss_cell(float(r.losses.loc[n, list(rv.WORST)].max()))
            mark = "" if not has else "*" if row["price_basis"] == "neighbours" else "†" if row["price_carried"] else ""
            rows.append([f"<b>{n}</b>", esc(ratings(row["ratings"])), f"{row['balance'] / 1e6:,.1f}", f"{row['life_years']:.1f}" if row["life_years"] == row["life_years"] else "n/a",
                         f"{row['price']:.2f}{mark}" if has else f"{row['mark_price']:.2f}‡" if unread else "n/a", f"{row['yield_pct']:.2f}%" if has else "n/m" if unread else "n/a",
                         f"{row['spread_bp']:,.0f}" if has else "n/m" if unread else "n/a",
                         "n/a" if row["chance_pct"] != row["chance_pct"] or not row["rating_stands"] else f"{row['chance_pct']:.1f}%", worst, esc(row["view"]),
                         chip(row["recommendation"])])
            tags.append("" if row["offered"] else "muted")
        self.add("<h3>Recommendations</h3>")
        self.add(table(["Class", "Ratings at issue", "Balance<br>($m)", "Average life<br>(years)", "Indicative<br>price", "Yield", "Spread<br>(bp)",
                        f"Classes so rated that<br>defaulted in {self.years_word} years", "Loss in a worst-<br>vintage repeat", "Credit view", "Recommendation"],
                       rows, "llrrrrrrrll", tags, tight=True))
        notional = [n for n in self.order if c.loc[n, "kind"] != "principal"]
        marks = []
        if (c["price_basis"] == "neighbours").any():
            marks.append("*No fund reports the class: priced at the spread of the senior classes around it.")
        if c["price_carried"].fillna(False).astype(bool).any():
            marks.append("†Valued by its fund for a loss: the last valuation is carried at an unchanged price.")
        if self.unread:
            marks.append("‡The funds' valuation, which cannot be read as a yield (n/m: not meaningful): see the class.")
        self.add(f"<p class='note'>Balances are after the {self.report} distribution; {join(notional)} {'are' if len(notional) > 1 else 'is'} notional. Yield and spread over "
                 f"Treasuries are with no further defaults. Prices carry each class's latest fund valuation to today at an unchanged spread. {' '.join(marks)} "
                 f"Defaulted in {self.years_word} years: S&amp;P-rated CMBS classes with the class's lowest rating at issue, averaged over windows starting {self.starts[0]} to "
                 f"{self.starts[1]}. {extra} Rules are in the appendix.</p>")

    def conclusions(self, items: list[tuple[str, str]]) -> None:
        self.add("<h3>Key conclusions</h3><ul>" + "".join(f"<li><span class='label'>{label}</span> {text}</li>" for label, text in items) + "</ul>")

    def notice(self) -> None:
        self.add(f"<p class='notice'>{NOTICE} The last appendix sets out the basis of preparation and its limits.</p>")

    def section(self, title: str, keep: bool = False) -> None:
        self.sections += 1
        tag = ' class="pagebreak"' if self.sections == 1 else ""
        self.add(("<div class='keep'>" if keep else "") + f'<h2{tag}><span class="num">{self.sections}</span>{esc(title)}</h2>')

    def appendix(self, letter: str, title: str) -> None:
        self.add(f'<h2><span class="num">{letter}</span>{esc(title)}</h2>')

    def paragraph(self, text: str, css: str = "") -> None:
        self.add(f"<p class='{css}'>{text}</p>" if css else f"<p>{text}</p>")

    # ----------------------------------------------------------------------------------------------------------- the transaction
    def class_table(self, note: str) -> None:
        c = self.c
        rows, tags = [], []
        for n in self.order:
            row = c.loc[n]
            notional = row["kind"] != "principal"
            owed = row["interest_owed"]
            rows.append([f"<b>{n}</b>", esc(ratings(row["ratings"])), f"{row['original_balance'] / 1e6:,.1f}", f"{row['balance'] / 1e6:,.1f}", f"{row['coupon_pct']:.2f}%",
                         "n/a" if notional else f"{row['support_original_pct']:.2f}%", "n/a" if notional else f"{row['support_pct']:.2f}%",
                         "none" if owed < 1.0 else f"{owed / 1e6:,.2f}", esc(row["window"]) or "n/a"])
            tags.append("" if row["offered"] else "muted")
        self.add(table(["Class", "Ratings at issue", "At issue<br>($m)", "Now<br>($m)", "Rate, next<br>distribution", "Credit support<br>at issue", "Credit support<br>now",
                        "Interest owed<br>to it ($m)", "Expected repayment<br>of principal"], rows, "llrrrrrrl", tags, tight=True))
        self.add(f"<p class='note'>{note}</p>")

    # ----------------------------------------------------------------------------------------------------------- the loans
    def income(self) -> None:
        loans = self.loans
        reporting = loans[loans["income_ratio"].notna()]
        change = 100.0 * (reporting["income_ratio"].median() - 1.0)
        below = reporting[reporting["income_ratio"] < 0.85]
        text = (f"The servicer's loan file gives each property's latest income. For the {len(reporting)} loans that report it, {reporting['share_pct'].sum():.0f}% of the pool, the "
                f"typical property earns {abs(change):.0f}% {'less' if change < 0 else 'more'} than at underwriting. {len(below)} loans, {below['share_pct'].sum():.1f}% of the pool, "
                f"earn at least 15% less.")
        if loans["cooperative"].any():
            text += (f" The cooperative housing loans, {loans.loc[loans['cooperative'], 'share_pct'].sum():.1f}% of the pool with very low leverage, do not report comparable "
                     f"income and are taken as unchanged.")
        if loans["defeased"].any():
            text += (f" {int(loans['defeased'].sum())} loans, {loans.loc[loans['defeased'], 'share_pct'].sum():.1f}% of the pool, have been defeased: their borrowers swapped the "
                     f"property for Treasury securities that make the payments, so no scenario touches them.")
        self.paragraph(text)
        self.add('<figure><div class="exhibit">Exhibit 1 &nbsp;·&nbsp; Net cash flow of each property against underwriting, largest loans first</div>'
                 f'<img src="{image(self.path("income_against_underwriting.png"))}"></figure>')
        self.add("<p class='note'>Loans of 2% of the pool or more, and smaller loans earning at least 15% less than underwritten. Orange: at least 15% less. Income reported for "
                 "part of a year is annualised, which misstates seasonal properties.</p>")

    def standouts(self, extra: str = "", values: bool = False) -> None:
        flagged = self.loans[self.loans["flag"] != ""].sort_values("balance", ascending=False)
        rows = []
        for _, row in flagged.iterrows():
            cells = [f"<b>{esc(row['name'])}</b>", esc(row["property_type"]), f"{row['balance'] / 1e6:,.1f}", f"{row['share_pct']:.1f}%", month(row["maturity"]),
                     f"{row['dscr_underwritten']:.2f} → {row['dscr_now']:.2f}" if row["dscr_now"] == row["dscr_now"] else "n/a",
                     f"{100 * (row['income_ratio'] - 1):+.0f}%" if row["income_ratio"] == row["income_ratio"] else "n/a",
                     f"{pct(row['occupancy_underwritten'])} → {pct(row['occupancy_now'])}"]
            if values:
                cells.append(f"{row['value_underwritten'] / 1e6:,.0f} → {row['value_now'] / 1e6:,.0f}" if row["value_now"] == row["value_now"] else "no new appraisal")
            rows.append(cells + [esc(row["status"])])
        heads = ["Loan", "Property", "Balance<br>($m)", "Share<br>of pool", "Matures", "Debt service cover,<br>underwriting → now", "Income against<br>underwriting",
                 "Occupancy,<br>underwriting → now"] + (["Appraised value ($m),<br>at issue → latest"] if values else []) + ["Payment status"]
        self.add("<h3>Loans that stand out</h3>")
        self.add(table(heads, rows, "llrrlrrr" + ("r" if values else "") + "l", tight=True))
        self.add(f"<p class='note'>Stands out: with the special servicer, income below 1.2 times debt service, income 15% or more below underwriting, or occupancy down ten "
                 f"points. The loan file does not say why income has moved. {extra}</p>")

    def maturities(self) -> None:
        loans, c = self.loans, self.c
        flows = self.base.classes[self.base.classes["principal_paid"] > 0]
        by_year = flows.groupby(["year", "class"])["principal_paid"].sum().unstack(fill_value=0.0)
        rows = []
        for year in sorted(set(loans["maturity"].dt.year)):
            due = loans[loans["maturity"].dt.year == year].sort_values("balance", ascending=False)
            paid = by_year.loc[year] if year in by_year.index else pd.Series(dtype=float)
            repaid = [f"{n} ({100 * paid[n] / c.loc[n, 'balance']:.0f}%)" for n in self.deal.principal_classes
                      if n in paid.index and n in c.index and paid[n] >= 0.02 * c.loc[n, "balance"]]
            names = join([esc(x) for x in due["name"].head(2)]) + (f" and {len(due) - 2} more" if len(due) > 2 else "")
            rows.append([f"<b>{year}</b>", f"{len(due)}", f"{due['balance'].sum() / 1e6:,.1f}", f"{due['share_pct'].sum():.1f}%", names, ", ".join(repaid) or "none"])
        self.add("<h3>When the loans mature, and which classes they repay</h3>")
        self.add(table(["Year", "Loans<br>maturing", "Balance<br>today ($m)", "Share<br>of pool", "Largest", "Classes repaid that year, with the share of each"], rows, "lrrrll"))

    # ----------------------------------------------------------------------------------------------------------- stress
    def scenarios(self) -> None:
        r = self.r
        self.paragraph("Seven scenarios run forward from today's balances. Three ask each loan to refinance at maturity on its property's income. Three apply the record of "
                       "past conduit loans to every loan alike. All run through the same loan engine and waterfall. A loan in default is advanced on, charged special servicing "
                       "fees and liquidated. Once its property is appraised below what is owed, part of its interest is no longer advanced, so the junior classes go short of "
                       "interest during the workout.")
        rows = [[f"<b>{esc(label)}</b>", esc(text), f"{r.pools.loc[label, 'loans_defaulted']}" if "every loan" not in text and "same defaults" not in text else "part of each",
                 f"{r.pools.loc[label, 'defaulted_pct']:.1f}%", f"{r.pools.loc[label, 'pool_loss_pct']:.1f}%"] for label, text in r.scenarios.items()]
        self.add(table(["Scenario", "What it assumes", "Loans<br>defaulting", "Share of pool<br>defaulting", "Pool<br>loss"], rows, "llrrr"))
        self.add(f"<p class='note'>Pool loss is of principal, from today, as a share of today's balance. Historical figures are from {esc(rv.HISTORY['source'])}: all conduit loans "
                 f"from 1995 to the first quarter of 2025, and the {rv.HISTORY['worst_vintage']} vintage, the worst on record; here they are applied to the loans still "
                 f"outstanding. Defaults at maturity are liquidated 18 to 24 months later.</p>")
        self.add('<figure><div class="exhibit">Exhibit 2 &nbsp;·&nbsp; Credit support of each class today, and the pool loss in four scenarios</div>'
                 f'<img src="{image(self.path("credit_support_against_scenarios.png"))}"></figure>')

    def class_losses(self, extra: str = "") -> None:
        r, c = self.r, self.c
        groups = [(self.senior_label, r.reference)] + [(n, n) for n in self.subordinate]
        rows, tags = [], []
        for label, n in groups:
            fall = c.loc[n, "income_fall_before_loss_pct"]
            rows.append([f"<b>{label}</b>"] + [loss_cell(float(r.losses.loc[n, s])) for s in r.scenarios]
                        + ["none tested" if fall is None or fall != fall else "already" if fall < 0.5 else f"{fall:.0f}%"])
            tags.append("" if c.loc[n, "offered"] else "muted")
        self.add("<h3>Principal written off, by class and scenario</h3>")
        self.add(table(["Class"] + [SHORT[s] for s in r.scenarios] + ["Fall in income from<br>today before a loss"], rows, "l" + "r" * (len(r.scenarios) + 1), tags, tight=True))
        self.add(f"<p class='note'>Share of the principal outstanding today. A class can lose more than its share of the pool's loss: interest it went short of during a workout "
                 f"is repaid ahead of principal, which the classes then run short of. The last column is how far every property's income must fall, on the refinancing test, "
                 f"before the class loses its first dollar. {extra}</p>")

    # ----------------------------------------------------------------------------------------------------------- the record
    def record(self, source_extra: str = "") -> None:
        c, t = self.c, self.record_table
        self.add("<div class='keep'>")
        self.paragraph(f"The scenarios say what would hurt each class. They do not say how likely it is. For that the review uses the record. Each year S&amp;P files with the "
                       f"SEC the share of its ratings that defaulted over the following one, three and ten years. The filings of 2016 to 2026 give {self.years_word}-year windows "
                       f"starting at the end of each year from {self.starts[0]} to {self.starts[1]}, for CMBS classes and for companies.")
        self.add(f'<figure><div class="exhibit">Exhibit 3 &nbsp;·&nbsp; Share of ratings that defaulted within {self.years_word} years, by rating at the start</div>'
                 f'<img src="{image(self.path("default_record_by_rating.png"))}"></figure></div>')
        rows = []
        for rating, row in t.iterrows():
            names = [n for n in self.order if c.loc[n, "rating"] == rating and c.loc[n, "kind"] == "principal"] or [n for n in self.order if c.loc[n, "rating"] == rating]
            rows.append([f"<b>{rating}</b>", join(names), f"{row['mean']:.1f}%", f"{row['low']:.1f}%", f"{row['high']:.1f}% ({int(row['worst_start'])})",
                         f"{row['corporate']:.1f}%" if row["corporate"] == row["corporate"] else "n/a", esc(row["twin"])])
        self.add(table(["Rating", "Classes of this deal", "CMBS classes that defaulted:<br>average across start years", "Lowest<br>start year", "Highest<br>(start year)",
                        "Companies that<br>defaulted: average", "Company rating<br>with that record"], rows, "llrrrrl", tight=True))
        self.add(f"<p class='note'>Source: S&amp;P Global Ratings, Form NRSRO, Exhibit 1, eleven annual filings. A class is counted under its rating at the start of the window, "
                 f"whatever its age, and a default is a failure to pay interest or principal in full. The windows overlap. The record does not separate senior from junior AAA "
                 f"classes. Each class of the deal is matched on the lowest of its ratings at issue. {source_extra}</p>")

    # ----------------------------------------------------------------------------------------------------------- valuation
    def valuation(self, intro: str, note_extra: str = "") -> None:
        c = self.c
        self.paragraph(intro)
        rows = []
        for n in self.valued:
            row = c.loc[n]
            funds, unread = row["price_basis"] in ("funds", "unread"), row["price_basis"] == "unread"
            mark = "*" if not funds else "†" if row["price_carried"] == True else ""                      # noqa: E712 (the column holds NaN where no price is read)
            rows.append([f"<b>{n}</b>", f"{row['mark_price']:.2f}" if funds else "none", month(row["mark_date"]) if funds else "", f"{row['funds']:.0f}" if funds else "0",
                         f"{row['distinct_prices']:.0f}" if funds else "", "n/m" if unread else f"{row['mark_spread_bp']:,.0f}", f"{row['life_years']:.1f}", f"{row['treasury_pct']:.2f}%",
                         "n/m" if unread else f"<b>{row['price']:.2f}</b>{mark}", "n/m" if unread else f"<b>{row['yield_pct']:.2f}%</b>", "n/m" if unread else f"{row['spread_bp']:,.0f}"])
        self.add(table(["Class", "Fund<br>valuation", "As of", "Funds", "Distinct<br>prices", "Spread at the<br>valuation (bp)", "Average life<br>today (years)", "Treasury<br>yield",
                        "Indicative<br>price", "Yield with no<br>further defaults", "Spread<br>(bp)"], rows, "lrlrrrrrrrr", tight=True))
        self.add(f"<p class='note'>Fund valuation: the median price across the funds reporting the class in its latest month. Distinct prices: funds that share a pricing service "
                 f"report the same price, so this, not the number of funds, is how many valuations there are. Spread at the valuation: read from that price on the cash flows "
                 f"prices are quoted on, every loan paying as scheduled, and applied on the same footing to today's Treasury curve. Yield and spread: what the indicative price "
                 f"then earns in the scenario with no further defaults. Interest-only classes are quoted at 100% CPY. n/m: not meaningful. {note_extra}</p>")

    def yields(self, note: str) -> None:
        r = self.r
        cell = lambda v: "below -50%" if v < -50.0 else f"{v:.2f}%"
        rows = [[f"<b>{n}</b>"] + [cell(float(r.yields.loc[n, s])) for s in r.scenarios] for n in self.priced]
        self.add("<h3>Yield at the indicative price, by scenario</h3>")
        self.add(table(["Class"] + [SHORT[s] for s in r.scenarios], rows, "l" + "r" * len(r.scenarios), tight=True))
        self.add(f"<p class='note'>Bond-equivalent yield on the cash each class receives. Below -50%: most of the money paid is lost. {note}</p>")

    def market_steps(self, note: str) -> None:
        market, now, every = self.market, self.market_now, self.market_all
        self.add("<h3>What the market pays to move down the stack</h3>")
        self.paragraph(f"The same fund reports cover {market['classes']:,} classes of {market['deals']} conduit deals since {market['first'][:4]}. For each deal and month, the "
                       f"table takes the gap in spread between two of its classes.")
        rows = [[f"<b>{esc(step)}</b>", f"{self.own_steps[n]:.0f}" if n in self.own_steps else "not valued", f"{now.loc[step, 'median_gap_bp']:.0f}", f"{now.loc[step, 'deals']:.0f}",
                 f"{every.loc[step, 'median']:.0f}", f"{every.loc[step, 'low']:.0f} to {every.loc[step, 'high']:.0f}", f"{every.loc[step, 'deals']:.0f}"] for n, step in STEPS.items()]
        span = f"{market['first'][:4]} to {market['last'][:4]}"
        self.add(table(["Step", "This deal<br>(bp)", f"All deals, {self.market_year}<br>median (bp)", f"Deals<br>in {self.market_year}", f"All deals, {span}<br>median (bp)",
                        "Middle half<br>(bp)", f"Deals,<br>{span}"], rows, "lrrrrrr", tight=True))
        self.add(f"<p class='note'>From {market['class_months']:,} monthly valuations. A step is measured only where funds value both classes of a deal in the same month. {note}</p>")

    def capital(self) -> None:
        r, c = self.r, self.c
        points = r.hurdles.points
        self.add('<div class="keep"><h3>Is it a good use of capital?</h3>')
        self.paragraph("A class is recommended only if it passes three tests. It must earn more over its life, after expected losses, than it would lose in a bad case. It must "
                       "pay more than corporate bonds with the same expected loss pay. And it must yield more than it costs to finance.")
        rows = []
        for n in self.tested:
            row = c.loc[n]
            el, spare = row["expected_loss_bp"], row["spare_loss_pct"]
            rows.append([f"<b>{n}</b>", f"{row['spread_bp']:,.0f}", f"{row['chance_pct']:.1f}%", loss_cell(row["loss_if_default_pct"]),
                         "none" if el < 0.05 else f"{el:.0f}" if el >= 1 else "under 1", f"{esc(row['same_loss_as'])}, {row['hurdle_bp']:.0f}", f"{row['margin_over_hurdle_bp']:+,.0f}",
                         "any" if spare >= 99.9 else "none" if spare <= 0.05 else f"under {spare:.0f}%", f"{row['earned_pct']:.1f}%",
                         "none" if row["bad_case_pct"] <= 0.005 else f"{row['bad_case_pct']:.1f}%" if row["bad_case_pct"] < 9.95 else f"{row['bad_case_pct']:.0f}%",
                         f"{row['carry_bp']:+,.0f}", f"<b>{'Yes' if row['good_use'] else 'No'}</b>"])
        self.add(table(["Class", "Spread<br>(bp)", f"Defaulted in<br>{self.years_word} years", "Loss if it<br>defaults", "Expected loss<br>a year (bp)",
                        "Corporate bonds with that<br>expected loss, and their spread", "Margin<br>(bp)", "Loss on default that<br>keeps the margin", "Earned over<br>its life",
                        "Lost in a<br>bad case", "Yield less cost<br>of financing (bp)", "Good use<br>of capital"], rows, "lrrrrlrrrrrl", tight=True))
        self.add("</div>")
        self.add(f"<p class='note'><b>Defaulted in {self.years_word} years:</b> the record for the class's rating. <b>Loss if it defaults:</b> what the class loses in the model when "
                 f"the pool loses what the worst vintage lost; the record gives how often classes defaulted, not how much they lost. <b>Expected loss a year:</b> the two "
                 f"multiplied, over {self.years_word} years. <b>Corporate bonds:</b> matched on expected loss, from the same record for companies and a loss of "
                 f"{points['corporate_loss_given_default_pct']:.0f}% on default. Single-A or better corporates paid {r.hurdle_points[2.0]:.0f} basis points at two years and "
                 f"{r.hurdle_points[10.0]:.0f} at ten in {month(r.hurdle_month + '-01')} (Treasury high-quality market curve); the BBB, BB and single-B indices stood at "
                 f"{points['corporate_spread_bp']['BBB']['value']:.0f}, {points['corporate_spread_bp']['BB']['value']:.0f} and {points['corporate_spread_bp']['B']['value']:.0f} "
                 f"(ICE BofA, late 2026). A margin of {self.need:.0f} is needed. <b>Loss on default that keeps the margin:</b> how much the class could lose when it defaults and "
                 f"still clear the bar. <b>Bad case:</b> the average loss in the worst one outcome in twenty. <b>Financing:</b> SOFR of {points['sofr_pct']['value']:.2f}% plus an "
                 f"assumed {points['repo_spread_over_sofr_bp']['investment grade']:.0f} basis points. {rv.STANDING} A class whose credit view is Weak is not put through the "
                 f"tests: it is an Avoid whatever it pays.</p>")

    def against_reference(self) -> None:
        r, c, ref = self.r, self.c, self.r.reference
        if r.breakeven.empty:
            return
        cell = lambda p: "never" if p >= 1.0 else f"{100 * p:.0f}%"
        rows = []
        for n in r.breakeven.index:
            chances = r.breakeven.loc[n]
            seen = c.loc[n, "chance_pct"] / 100.0
            verdict = "Yes, in both" if (chances >= seen).all() else "In one of two" if (chances >= seen).any() else "No"
            rows.append([f"<b>{n}</b>", f"{c.loc[n, 'yield_pct']:.2f}%", f"{100 * (c.loc[n, 'yield_pct'] - c.loc[ref, 'yield_pct']):+.0f}", loss_cell(float(r.losses.loc[n, 'Worst vintage'])),
                         cell(chances["Worst vintage"]), cell(chances["Worst vintage, early"]), f"{100 * seen:.1f}%", f"<b>{verdict}</b>"])
        self.add(f"<h3>The junior classes against Class {ref}</h3>")
        self.add(table(["Class", "Yield", f"Over {ref}<br>(bp)", "Loss in a worst-<br>vintage repeat", f"Chance of a repeat at which<br>it earns no more than {ref}",
                        "The same, with<br>early defaults", f"Defaulted in {self.years_word}<br>years in the record", "Break-even above<br>the record?"], rows, "lrrrrrrl", tight=True))
        self.add(f"<p class='note'>A second way to ask the question, with no corporate benchmark: how likely must a repeat of the worst vintage be before the class earns no more "
                 f"than Class {ref}? \"Never\": it earns at least as much even if the repeat is certain.</p>")

    # ----------------------------------------------------------------------------------------------------------- class by class
    def block(self, names: list, title: str, paragraphs: list, about: str | None = None) -> None:
        c = self.c
        first = c.loc[names[0]]
        about = about or f"{esc(ratings(first['ratings']))} at issue &nbsp;·&nbsp; Credit view: {esc(first['view'])}"
        head = (f'<div class="review"><div class="review-head"><div class="title">{title}<small>{about}</small></div>'
                f'<div>{chip(first["recommendation"])}</div></div>')
        if len(names) == 1:
            has, unread = names[0] in self.priced, names[0] in self.unread
            head += facts_strip([("Balance", money(first["balance"])), ("Rate", f"{first['coupon_pct']:.2f}%"),
                                 ("Average life", f"{first['life_years']:.1f} years" if first["life_years"] == first["life_years"] else "n/a"),
                                 ("Fund valuation", f"{first['mark_price']:.2f}") if unread else ("Indicative price", f"{first['price']:.2f}" if has else "n/a"),
                                 ("Yield", f"{first['yield_pct']:.2f}%" if has else "not meaningful" if unread else "n/a"),
                                 ("Spread to Treasuries", f"{first['spread_bp']:,.0f} bp" if has else "not meaningful" if unread else "n/a")])
        self.add(head + '<div class="review-text">' + "".join(f"<p>{p}</p>" for p in paragraphs) + "</div></div>")

    # ----------------------------------------------------------------------------------------------------------- appendices
    def check_rows(self) -> list[list[str]]:
        k = self.checks
        gap, carried = k["history_gap"], k["carried_gap"]
        worst_month = max(gap["interest"], gap["principal"], gap["loss"], gap["shortfall"], gap["end_balance"])
        worst_carried = max(carried.values())
        first, last = month(k["history_first"] + "-01"), month(k["history_last"] + "-01")
        rows = [
            ["Decrement tables, five prepayment speeds", f"{k['decrement_cells']} cells: percent of each class outstanding each year", f"{k['decrement_matched']} of {k['decrement_cells']} match"],
            ["Price and yield tables, five prepayment speeds", f"{k['yield_values']} yields", f"Largest gap {k['yield_gap_points']:.4f} points of yield"],
            ["Weighted average lives, five prepayment speeds", f"{k['life_values']} values", f"Largest gap {k['life_gap_years']:.3f} years"],
            [f"Trustee statements, {first} to {last}", f"Each of {k['history_months']} months re-run from the statement's opening position: every class's rate, interest, "
                                                        f"principal, loss and unpaid interest", f"Largest gap ${worst_month:.2f} in any month"],
            ["The same statements, carried forward", f"One run through all {k['history_months']} months on the trust's actual collections, the engine keeping its own books",
             f"Ends within ${worst_carried:.2f} of every class"],
            [f"Servicer's loan file, {last}", f"Balance of the {k['loans_on_schedule']} loans still on their original schedule, {k['months_since_cutoff']} months after the cut-off date",
             f"Largest gap ${k['loan_balance_gap_largest']:.2f}"],
        ]
        if k["history_loss_months"]:
            rows.insert(4, ["Months with a loss or a later recovery", f"{k['history_loss_months']} months, {money(k['history_losses'])} written off the certificates in all",
                            f"Each within ${gap['loss']:.2f}"])
        return rows

    def rules(self, avoid_note: str = "") -> None:
        self.add("<h3>Credit view</h3>")
        self.add(table(["View", "Rule"], [[f"<b>{name}</b>", esc(text)] for name, text in rv.RULES], "ll"))
        self.add("<h3>Recommendation</h3>")
        self.add(table(["", "Rule"], [[chip(name), esc(text)] for name, text in rv.RECOMMENDATIONS] + [[chip("Avoid"), f"Weak, valued by a fund and offered for sale. {avoid_note}"]], "ll"))
        self.add(f"<p class='note'>The credit view comes from the scenarios, which are the model's own. The chance of default comes from the record, which is not specific to this "
                 f"deal. {rv.STANDING} The three tests of use of capital bring the two together.</p>")
