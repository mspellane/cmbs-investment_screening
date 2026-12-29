"""What is particular to the review of BANK 2017-BNK9: a deal nine years old, a year from its loans' maturity, that has
taken real losses. Its opening, its conclusions, the account of the losses so far, and the paragraph on each class.

Every statement of fact in the text is asserted first, so the script stops if the numbers no longer support it.
"""
from __future__ import annotations

import pandas as pd

from . import library, review as rv, today
from .credit import LoanOutcome
from .report import esc, join, money, month, table
from .review_page import STEPS, Page, loss_cell, when

FOOTER = "BANK 2017-BNK9 · Investment review · Not investment advice"
PDF = "CMBS investment review of BANK 2017-BNK9.pdf"
OFFICE, HOTEL = 1, 8          # Duane Morris Plaza and the BWI Airport Marriott, by loan number


def write(p: Page) -> None:
    r, c, loans, pos, deal, checks = p.r, p.c, p.loans, p.pos, p.deal, p.checks
    seniors, need, t = p.seniors, p.need, p.record_table
    key = p.key
    m = lambda amount: f"${amount / 1e6:,.1f}m"

    # ---- facts the text relies on
    w = library.workouts(key)
    cuts = library.appraisal_reductions(key)
    by_loan = cuts.groupby("pros_id")[["withheld", "rule"]].sum()
    cut_gap = float((by_loan["rule"] / by_loan["withheld"] - 1.0).abs().max())
    park, orland = w.loc[7], w.loc[25]
    office, hotel = loans.loc[OFFICE], loans.loc[HOTEL]
    assert seniors == ["A-4", "A-SB"] and r.reference == "A-4" and p.years == 3
    assert list(c.loc[["A-SB", "A-4", "A-S", "D"], "recommendation"]) == ["Buy", "Buy", "Buy", "Avoid"]
    assert list(c.loc[["B", "C", "E", "F", "G"], "recommendation"]) == ["Review only"] * 5
    assert c.loc["X-A", "recommendation"] == "Review only" and c.loc["X-A", "price_basis"] == "unread" and p.unread == ["X-A"]
    assert list(c.loc[["A-SB", "A-4", "A-S", "B"], "view"]) == ["Very strong"] * 4 and list(c.loc[["C", "D", "E", "F", "G"], "view"]) == ["Weak"] * 5
    assert not c.loc[["E", "F", "G"], "rating_stands"].any() and c.loc[["A-SB", "A-4", "A-S", "B", "C", "D"], "rating_stands"].all()
    assert [o.loan_id for o in pos.known] == [HOTEL] and office["status_code"] == "0" and office["modified"] and office["value_now"] < office["balance"]
    assert checks["history_loss_months"] == 6 and max(checks["history_gap"].values()) < 1.0 and cut_gap < 0.005
    assert abs(park["loss_engine"] / park["loss_reported"] - 1.0) < 0.05 and abs(orland["loss_engine"] / orland["loss_reported"] - 1.0) < 0.20
    assert park["loss_rule"] > park["loss_reported"] and orland["loss_rule"] < orland["loss_reported"]
    events_today = r.events[rv.TODAY].set_index("loan_id")
    assert events_today.loc[OFFICE, "outcome"] == "Defaults"

    original_pool = sum(spec.balance for spec in deal.classes.values() if spec.kind == "principal") / (1.0 - deal.retained_share)
    _, at_cutoff = library.load(key)
    gone = len(at_cutoff) - len(loans)
    sold = int(len(w))
    written_off = checks["history_losses"]                       # off the certificates in the statements on file
    trust_loss = written_off / (1.0 - deal.retained_share)
    # most of it on the two liquidations; the rest is an advance the servicer declared unrecoverable and took out of principal
    liquidation_loss = float(w["loss_after_adjustments"].sum())
    _, funds_history, _ = library.history(key)
    advance_loss = float(funds_history["Non-Recoverable Advances"].sum())
    assert abs(liquidation_loss + advance_loss - trust_loss) < 5.0 and advance_loss > 500_000.0
    advance_month = funds_history.index[funds_history["Non-Recoverable Advances"] > 0][0]
    owed = {n: float(c.loc[n, "interest_owed"]) for n in ("E", "F", "G")}
    wall = loans[loans["maturity"] <= "2027-12-31"]
    y = lambda n: c.loc[n, "yield_pct"]
    gap = lambda a, b: 100.0 * (y(a) - y(b))
    usual_as = float(p.market_now.loc[STEPS["A-S"], "median_gap_bp"])
    own_as = p.own_steps["A-S"]
    assert own_as > usual_as and (c.loc[["A-SB", "A-S", "D"], "funds"] == 1).all() and c.loc["A-4", "distinct_prices"] < c.loc["A-4", "funds"]
    # Class B at the market's usual step over A-S: would it pass the three tests?
    usual_b = float(p.market_now.loc[STEPS["B"], "median_gap_bp"])
    b_spread = c.loc["A-S", "spread_bp"] + usual_b
    b_usual = r.hurdles.use(b_spread, c.loc["B", "treasury_pct"] + b_spread / 100.0, c.loc["B", "life_years"], c.loc["B", "chance_pct"],
                            float(r.losses.loc["B", list(rv.WORST)].mean()), True)
    assert r.hurdles.passes(b_usual)

    # what each class needs the office building to fetch, and what three values of it would do
    floor = {n: rv.proceeds_before_loss(pos, OFFICE, n) for n in ("C", "D", "E", "F")}
    assert floor["D"] < office["value_now"] < floor["E"] < floor["F"]
    cases = [("Today's income capitalised at 7.5%", float(office["ncf_now"]) / rv.CAP_RATE), ("Latest appraisal less 10%", 0.9 * float(office["value_now"])),
             ("Latest appraisal", float(office["value_now"])), ("The loan's balance", float(office["balance"]))]
    case_rows = []
    for label, value in cases:
        outcome = LoanOutcome(loan_id=OFFICE, default_at_maturity=True, lag_months=18, severity_basis="gross", proceeds=value)
        _, result = today.project(pos, [outcome])
        lost = {n: 100.0 * result.class_series(n, "realized_loss").sum() / pos.state[n].balance for n in ("C", "D", "E", "F", "G")}
        case_rows.append((label, value, lost))
    d_at_haircut = case_rows[1][2]["D"]

    p.remember(liquidations={str(k): {f: float(v[f]) for f in ("proceeds", "loss_reported", "loss_after_adjustments", "loss_engine", "loss_rule", "withheld_reported",
                                                               "withheld_engine", "costs_reported", "costs_engine")} | {"name": v["name"]} for k, v in w.iterrows()},
               written_off=written_off, appraisal_reduction_gap=cut_gap, appraisal_reduction_months=int(len(cuts)),
               office={"name": office["name"], "balance": float(office["balance"]), "appraisal": float(office["value_now"]), "share_pct": float(office["share_pct"]),
                       "floor": {n: float(v) for n, v in floor.items()}}, class_d_mark=float(c.loc["D", "mark_price"]))

    # the interest-only class at its valuation: at the speed such classes are quoted at, and if no loan repays before its maturity
    xa_fast, xa_slow = float(c.loc["X-A", "mark_yield_quoted_pct"]), float(c.loc["X-A", "mark_yield_no_prepayment_pct"])
    assert xa_fast < 0.0 < xa_slow

    # ---- front page
    p.open("Conduit CMBS, a year from its loans' maturity")
    p.lead(f"Three classes are recommended. Classes A-SB and A-4, the senior classes still outstanding, are repaid within a year, lose nothing in any scenario and pay "
           f"{c.loc['A-SB', 'margin_over_hurdle_bp']:.0f} and {c.loc['A-4', 'margin_over_hurdle_bp']:.0f} basis points more than high-grade corporate bonds. Class A-S yields {y('A-S'):.2f}%, {gap('A-S', 'A-4'):.0f} basis "
           f"points more than A-4, and also loses nothing in any scenario; its risk is being repaid late. Class D should be avoided. A fund values it at "
           f"{c.loc['D', 'mark_price']:.0f} cents on the dollar, and it loses principal unless one office building, {esc(office['name'])}, fetches at least "
           f"{100 * floor['D'] / office['value_now']:.0f}% of its last appraisal. The trust has already written {m(written_off)} off Class G, almost all of it in two "
           f"liquidations, and the model reproduces every month of it.")
    p.recommendations("The sponsors hold 5% of every class as one retained interest, which is not shown.")
    p.conclusions([
        ("The model is checked against real losses.",
         f"Fed the trust's actual collections, it reproduces each of the {checks['history_months']} monthly trustee statements from {month(checks['history_first'] + '-01')} to "
         f"{p.report} to within ${max(checks['history_gap'].values()):.2f} on any class, including the {checks['history_loss_months']} months in which principal was written off "
         f"or written back. Given only the dates and the sale proceeds of the two liquidations, it puts the principal lost at {m(park['loss_engine'])} and "
         f"{m(orland['loss_engine'])}; the trustee reported {m(park['loss_reported'])} and {m(orland['loss_reported'])}."),
        ("The pool.",
         f"{money(pos.pool_balance)} of the original {money(original_pool)} is outstanding in {len(loans)} loans. {len(wall)} of them, {wall['share_pct'].sum():.0f}% of the pool, "
         f"fall due by December 2027. One hotel, {esc(hotel['name'])} ({m(hotel['balance'])}), has been taken by the trust and is appraised at {m(hotel['value_now'])}. The largest "
         f"loan, {esc(office['name'])} ({m(office['balance'])}, {office['share_pct']:.0f}% of the pool), is paying, but its building earns "
         f"{100 * (1 - office['income_ratio']):.0f}% less than underwritten and was last appraised at {m(office['value_now'])}; its maturity has been extended to "
         f"{month(office['maturity'])}."),
        ("One building decides the junior classes.",
         f"If {esc(office['name'])} fetches its appraisal less 10%, Classes E, F and G are lost and Class D loses {loss_cell(d_at_haircut)}. Class D is whole only above "
         f"{m(floor['D'])}, Class E only above {m(floor['E'])}. On today's income at a 7.5% yield the building is worth {m(cases[0][1])}."),
        ("Appraisals are a weak guide.",
         f"Of the trust's two liquidations, one fetched {100 * park['proceeds'] / (park['appraisal'] * park['trust_share']):.0f}% of the last appraisal and the other "
         f"{100 * orland['proceeds'] / orland['appraisal']:.0f}%, and advances and costs took {100 * park['costs_reported'] / park['proceeds']:.0f}% and "
         f"{100 * orland['costs_reported'] / orland['proceeds']:.0f}% of the proceeds before any principal was repaid."),
        ("Value.",
         f"Class A-S's spread is {own_as:.0f} basis points wider than A-4's, where the market's median step from the last senior class to junior AAA is {usual_as:.0f} in "
         f"{p.market_year}. "
         f"With {c.loc['A-S', 'support_pct']:.0f}% of the pool beneath it the extra is pay for a late repayment, not for a loss: if loans extend, its yield falls to "
         f"{r.yields.loc['A-S'].min():.2f}%."),
        ("Prices.",
         f"They are fund valuations, not trades, five to seven months old. A-4 is valued by {c.loc['A-4', 'funds']:.0f} funds reporting "
         f"{c.loc['A-4', 'distinct_prices']:.0f} distinct prices; A-SB, A-S and D by one fund each, A-S on a holding of ${c.loc['A-S', 'face_held']:,.0f}. Class X-A's valuation "
         f"cannot be read as a yield. Classes B, C, E, F and G are valued by none. A dealer's quote should replace them before any trade."),
    ])
    p.notice()

    # ---- 1. the transaction today
    p.section("The transaction today")
    paid_off = [n for n in deal.senior_principal if n not in c.index]
    p.paragraph(f"The trust issued {money(original_pool)} of certificates in December 2017 against {len(at_cutoff)} fixed-rate commercial mortgage loans; the sponsors kept 5% of "
                f"every class. After {checks['months_since_cutoff']} distributions the pool stands at {money(pos.pool_balance)}. {gone} loans are gone: {gone - sold} repaid and "
                f"{sold} were liquidated at a loss. Classes {join(paid_off)} have been repaid in full. The trust has lost {m(trust_loss)} of principal, {m(liquidation_loss)} on the two "
                f"liquidations and {m(advance_loss)} on an advance the servicer wrote off in {month(advance_month + '-01')}, all of it borne by "
                f"Class G and the sponsors' share, and Classes E, F and G are owed ${sum(owed.values()) / 1e6:,.1f}m of interest that special servicing fees, appraisal "
                f"reductions and interest on advances have kept from them.")
    p.class_table(f"Ratings are Fitch, KBRA and Moody's as expected at issue. Classes {p.senior_label} share losses equally once the classes below them are exhausted, so they "
                  f"have the same credit support. Expected repayment is from the scenario with no further defaults. Class C pays the pool's weighted average net rate. Classes D "
                  f"to G and the interest-only classes that reference them were sold privately. Balances exclude the sponsors' 5%.")

    # ---- 2. the loans
    p.section("The loans")
    p.income()
    p.standouts(f"{esc(office['name'])} returned from the special servicer in {month(office['returned_from_special_servicing'])} with its maturity extended two years; it "
                f"reports {100 * office['occupancy_now']:.0f}% occupancy on income {100 * (1 - office['income_ratio']):.0f}% below underwriting.", values=True)
    p.maturities()

    # ---- 3. the losses so far
    p.section("What the trust has lost, and the model against it")
    p.paragraph(f"A model of a deal that has lost nothing can only be checked against arithmetic. This trust has liquidated two loans, cut back its advances on three, written "
                f"principal off and later written some of it back. Each of those is in the monthly statements, and the engine is run against all of them.")
    rows = []
    for row in (park, orland):
        appraised = row["appraisal"] * row["trust_share"]
        rows.append([f"<b>{esc(row['name'])}</b>", month(row["sold"]), f"{row['months']:.0f}", m(row["balance"]), m(row["proceeds"]), f"{100 * row['proceeds'] / appraised:.0f}%",
                     m(row["costs_reported"]), m(row["costs_engine"]), m(row["withheld_reported"]), m(row["withheld_engine"]),
                     f"<b>{m(row['loss_reported'])}</b>", f"<b>{m(row['loss_engine'])}</b>", m(row["loss_rule"])])
    p.add("<h3>The two liquidations: the trustee's figures and the engine's</h3>")
    p.add(table(["Loan", "Sold", "Months in<br>default", "Balance", "Property<br>fetched", "Share of last<br>appraisal", "Costs repaid<br>from it: trustee", "<br>Engine",
                 "Interest<br>withheld: trustee", "<br>Engine", "Principal<br>lost: trustee", "<br>Engine", "Loss by the<br>appraisal rule"], rows, "llrrrrrrrrrrr", tight=True))
    p.add(f"<p class='note'>Costs are the advances, interest on them and fees repaid out of the sale before principal. The engine is told three things: the month the loan first missed a payment, the month it was "
          f"sold, and what the sale fetched. The advances, the appraisal reduction, the fees and the loss are its own. Park Square is the trust's {100 * park['trust_share']:.1f}% "
          f"share of a $160 million loan. Orland Square's loss was later reduced to {m(orland['loss_after_adjustments'])} by further recoveries. Last column: the loss if the "
          f"property had fetched its last appraisal less 10%, the rule the review applies to a loan already in default.</p>")
    total = lambda row, which: row[f"loss_{which}"] + row[f"withheld_{which}"]
    p.paragraph(f"The engine is within {100 * abs(park['loss_engine'] / park['loss_reported'] - 1):.0f}% of the principal lost on the larger loan and "
                f"{100 * abs(orland['loss_engine'] / orland['loss_reported'] - 1):.0f}% low on the smaller. Most of the second gap is timing. The engine cuts back its advances four "
                f"months after a default; on Orland Square the servicer advanced in full for almost two years, so more had to be repaid out of the sale and less interest was "
                f"withheld on the way. Principal lost and interest withheld together, the engine is {100 * (total(park, 'engine') / total(park, 'reported') - 1):+.0f}% and "
                f"{100 * (total(orland, 'engine') / total(orland, 'reported') - 1):+.0f}% from the trustee. It also leaves out advances for property taxes and insurance, which "
                f"were {m(orland['tax_and_insurance_advances_reported'])} on Orland Square.")
    p.paragraph(f"The appraisal rule did worse than the engine. It would have overstated Park Square's loss by {m(park['loss_rule'] - park['loss_reported'])} and understated "
                f"Orland Square's by {m(orland['loss_reported'] - orland['loss_rule'])}. That is why the review does not rest the junior classes on one appraisal: Section "
                f"{p.sections + 1} shows what each class needs the largest troubled property to fetch.")
    k = checks
    rows = [
        ["Monthly statements re-run from their opening position", f"{k['history_months']}", "Every class's rate, interest, principal, loss, unpaid interest and balance",
         f"Largest gap ${max(k['history_gap'].values()):.2f}"],
        ["Months with principal written off or written back", f"{k['history_loss_months']}", f"{m(written_off)} off the certificates, on Class G", f"Each within ${k['history_gap']['loss']:.2f}"],
        ["All months carried forward in one run", f"{k['history_months']}", "The engine keeps its own balances and unpaid interest from the first month to the last",
         f"Ends within ${max(k['carried_gap'].values()):.2f} of every class"],
        ["Months in which a loan's interest advance was cut back", f"{len(cuts)}", f"Interest withheld on {cuts['pros_id'].nunique()} loans against the engine's rule: net interest "
                                                                                    f"times the appraisal reduction as a share of the balance",
         f"Within {100 * cut_gap:.1f}% on each loan"],
        ["Special servicing fees repaid at a sale", "1", f"Fees the trust had borne on Park Square, summed from the statements, against the amount returned to it in "
                                                        f"{month(park['sold'])}", "Equal to the cent"],
    ]
    p.add("<h3>The statements</h3>")
    p.add(table(["Check", "Months", "What is compared", "Result"], rows, "lrll"))
    p.add("<p class='note'>The statements before September 2021 are in an older layout the reader does not take. The checks led to three changes in the engine, each now the "
          "rule for every deal: fees the trust has paid on a loan are repaid to it from the sale ahead of principal; a later recovery restores balances that were written down; "
          "and interest already withheld counts in the appraisal reduction.</p>")

    # ---- 4. stress
    p.section("What it would take to lose principal")
    p.scenarios()
    p.class_losses("Class G loses all its principal even with no further defaults: the sale of the hotel leaves it short, and the interest owed to Classes E, F and G is paid "
                   "ahead of its principal.")
    p.paragraph(f"With no further defaults the only loss is on {esc(hotel['name'])}, sold at its appraisal less 10% after the {m(hotel['advances_outstanding'])} of advances "
                f"outstanding on it are repaid. On today's income {int(r.pools.loc[rv.TODAY, 'loans_defaulted']) - 1} more loans fail to refinance, and one of them is the "
                f"largest in the pool. {esc(office['name'])} earns {m(office['ncf_now'])} a year against {m(office['ncf_underwritten'])} at underwriting, which at a 7.5% yield "
                f"values the building at {m(cases[0][1])} against a loan of {m(office['balance'])}. That one loan is why Classes D, E and F fail the test on today's income.")
    p.add(f"<h3>The junior classes against the value of {esc(office['name'])}</h3>")
    rows = [[f"<b>{esc(label)}</b>", m(value), f"{100 * value / office['balance']:.0f}%"] + [loss_cell(lost[n]) for n in ("C", "D", "E", "F", "G")] for label, value, lost in case_rows]
    p.add(table(["If the building fetches", "Amount", "Share of<br>the loan", "Class C<br>loses", "Class D<br>loses", "Class E<br>loses", "Class F<br>loses", "Class G<br>loses"],
                rows, "lrrrrrrr", tight=True))
    p.add(f"<p class='note'>The loan defaults at its extended maturity in {month(office['maturity'])} and the building is sold 18 months later; every other loan repays, and the hotel "
          f"is sold as above. A class loses nothing only if the building fetches at least: Class D {m(floor['D'])} ({100 * floor['D'] / office['value_now']:.0f}% of the "
          f"{month(office['value_now_date'])} appraisal), Class E {m(floor['E'])} ({100 * floor['E'] / office['value_now']:.0f}%), Class F {m(floor['F'])} "
          f"({100 * floor['F'] / office['value_now']:.0f}%, more than the loan). Class C is safe down to {m(floor['C'])}.</p>")

    # ---- 5. the record
    p.section("How often classes like these have defaulted", keep=True)
    p.record("The window is three years, not ten, because the loans fall due within it: what happens to these classes will be settled by then.")
    p.paragraph(f"Over three-year windows {t.loc['AAA', 'mean']:.1f}% of AAA classes and {t.loc['BBB-', 'mean']:.1f}% of BBB- classes defaulted. The windows start between "
                f"{p.starts[0]} and {p.starts[1]}, so none of them holds an episode like 2008: these are the default rates of years without a crisis. They also describe classes "
                f"that still hold the rating. Classes E, F and G are owed interest, and E and F have less credit support than at issue, so the review gives them no figure from "
                f"the record. Class D keeps its rating at issue on both counts, which shows the limit of the rule: its fund values it at {c.loc['D', 'mark_price']:.0f}, and the "
                f"scenarios, not the record, are what mark it Weak. Current ratings are not in the public filings the review draws on.")

    # ---- 6. valuation
    p.section("Valuation")
    p.valuation(f"Registered funds report the value of each holding to the SEC. Each class's latest valuation is turned into a spread over Treasuries on its own date, using the "
                f"model's cash flows as the deal then stood, and that spread is applied to the Treasury curve of {r.curve_date.day} {r.curve_date:%B %Y}.",
                f"†Class D is valued for a loss, at a spread of {c.loc['D', 'mark_spread_bp']:,.0f} basis points; a spread carried forward would lift its price by the mere "
                f"passing of time, so the valuation itself is carried. Class X-A is valued at {c.loc['X-A', 'mark_price']:.2f}% of its notional amount, more than it would "
                f"be paid at 100% CPY: read that way the valuation is a yield of {xa_fast:.0f}%, and if no loan repays before maturity, {xa_slow:.0f}%. Neither is a price to "
                f"trade on, so none is shown.")
    p.yields(f"Classes bought below par lose yield when they are repaid later: A-S falls from {r.yields.loc['A-S', rv.BASE]:.2f}% to {r.yields.loc['A-S'].min():.2f}% when its "
             f"life stretches from {r.lives.loc['A-S', rv.BASE]:.1f} to {r.lives.loc['A-S'].max():.1f} years.")
    p.market_steps(f"Class A-S of this deal is valued {own_as:.0f} basis points over A-4, against {usual_as:.0f} across the market this year: the market asks more than usual to "
                   f"hold junior AAA paper behind this pool.")
    p.capital()

    # ---- 7. review by class
    p.section("Review by class")
    senior_credit = (f"<span class='label'>Credit.</span> {c.loc['A-4', 'support_pct']:.1f}% of the pool stands beneath the class, up from "
                     f"{c.loc['A-4', 'support_original_pct']:.0f}% at issue, and it loses no principal in any scenario; the harshest loses "
                     f"{float(r.pools['pool_loss_pct'].max()):.1f}% of the pool.")
    life = lambda n, s: float(r.lives.loc[n, s])
    p.block(["A-SB"], "Class A-SB", [
        senior_credit,
        f"<span class='label'>Recommendation.</span> Buy, as a cash alternative. {money(c.loc['A-SB', 'balance'])} is left, paid down to a schedule and gone by "
        f"{when(c.loc['A-SB', 'window'])}. It pays {c.loc['A-SB', 'margin_over_hurdle_bp']:.0f} basis points more than high-grade corporate bonds of the same life. "
        f"One fund values it, and the amount outstanding is small."])
    p.block(["A-4"], "Class A-4", [
        senior_credit + f" It is {100 * c.loc['A-4', 'balance'] / pos.pool_balance / (1 - deal.retained_share):.0f}% of the certificates outstanding, and "
        f"{c.loc['A-4', 'funds']:.0f} funds reported a valuation of it in its latest month, at {c.loc['A-4', 'distinct_prices']:.0f} distinct prices.",
        f"<span class='label'>What repays it.</span> The loans falling due between {when(c.loc['A-4', 'window'], last=False)} and {when(c.loc['A-4', 'window'])}: {wall['share_pct'].sum():.0f}% of the pool matures "
        f"by December 2027 against the {100 * (c.loc['A-4', 'balance'] + c.loc['A-SB', 'balance']) / (1 - deal.retained_share) / pos.pool_balance:.0f}% the senior classes "
        f"need. The class was repaid {m(float(pos.classes.loc['A-4', 'principal_distribution']))} this month, nearly all of it from the sale of Park Square. If income were 30% lower and loans were extended, its life would move from "
        f"{life('A-4', rv.BASE):.1f} to {r.lives.loc['A-4'].max():.1f} years and its yield from {y('A-4'):.2f}% to {r.yields.loc['A-4'].min():.2f}%.",
        f"<span class='label'>Recommendation.</span> Buy, as a short holding. It yields {y('A-4'):.2f}%, {c.loc['A-4', 'spread_bp']:.0f} basis points over Treasuries and "
        f"{c.loc['A-4', 'margin_over_hurdle_bp']:.0f} more than high-grade corporate bonds, and {c.loc['A-4', 'carry_bp']:.0f} more than it is assumed to cost to finance."])
    p.block(["A-S"], "Class A-S", [
        f"<span class='label'>Credit.</span> {c.loc['A-S', 'support_pct']:.1f}% of the pool stands beneath it, up from {c.loc['A-S', 'support_original_pct']:.1f}% at issue. It "
        f"loses nothing in any scenario, including a repeat of the worst vintage, and income would have to fall {c.loc['A-S', 'income_fall_before_loss_pct']:.0f}% from today "
        f"before it lost a dollar.",
        f"<span class='label'>The risk is time.</span> It is repaid in one payment in {when(c.loc['A-S', 'window'])} if the loans due by then repay. If they need "
        f"extensions it waits behind A-4: its life runs to {r.lives.loc['A-S'].max():.1f} years in the harshest scenario and, bought at {c.loc['A-S', 'price']:.2f}, its yield "
        f"falls to {r.yields.loc['A-S'].min():.2f}%.",
        f"<span class='label'>Recommendation.</span> Buy. It yields {y('A-S'):.2f}%, {gap('A-S', 'A-4'):.0f} basis points more than A-4, and passes all three tests with "
        f"{c.loc['A-S', 'margin_over_hurdle_bp']:.0f} basis points over high-grade corporate bonds. The valuation rests on one fund's holding of ${c.loc['A-S', 'face_held']:,.0f}, so the price needs "
        f"confirming more than any other in this review."])
    p.block(["B"], "Class B", [
        f"<span class='label'>Credit.</span> {c.loc['B', 'support_pct']:.1f}% of the pool stands beneath it, up from {c.loc['B', 'support_original_pct']:.1f}% at issue, and it "
        f"loses nothing in any scenario. Income would have to fall {c.loc['B', 'income_fall_before_loss_pct']:.0f}% from today before it lost a dollar. Its life runs from "
        f"{life('B', rv.BASE):.1f} years to {r.lives.loc['B'].max():.1f} if loans extend.",
        f"<span class='label'>Recommendation.</span> Review only: no fund reports a valuation, so there is no price to test. On credit it stands with A-S. At the market's usual "
        f"step of {usual_b:.0f} basis points over A-S it would pass all three tests of use of capital; a quote is needed."])
    p.block(["C"], "Class C", [
        f"<span class='label'>Credit.</span> {c.loc['C', 'support_pct']:.1f}% of the pool stands beneath it. It loses nothing on today's income, but "
        f"{loss_cell(float(r.losses.loc['C', 'Income 15% lower']))} with income 15% lower and {loss_cell(float(r.losses.loc['C', 'Income 30% lower']))} with income 30% lower. "
        f"It is safe from {esc(office['name'])} alone: that building would have to fetch less than {m(floor['C'])}.",
        f"<span class='label'>Recommendation.</span> Review only: no fund reports a valuation. By the rules its credit view is Weak, since a fall in income of "
        f"{c.loc['C', 'income_fall_before_loss_pct']:.0f}% reaches it, and it waits for its principal until {when(c.loc['C', 'window'])}."])
    p.block(["D"], "Class D", [
        f"<span class='label'>Credit.</span> {c.loc['D', 'support_pct']:.1f}% of the pool stands beneath it, {m(sum(c.loc[n, 'balance'] for n in ('E', 'F', 'G')))} of "
        f"certificates, of which Class G is already spoken for by the hotel. It is repaid from {esc(office['name'])}, due {month(office['maturity'])}. It loses "
        f"{loss_cell(float(r.losses.loc['D', rv.TODAY]))} on today's income and is whole only if that building fetches {m(floor['D'])}, "
        f"{100 * floor['D'] / office['value_now']:.0f}% of an appraisal now almost two years old.",
        f"<span class='label'>Recommendation.</span> Avoid. At the fund's valuation of {c.loc['D', 'mark_price']:.2f} it yields {y('D'):.0f}% if nothing further goes wrong and "
        f"loses money on today's income. That is a position on one office building in Philadelphia, held behind a coupon of {c.loc['D', 'coupon_pct']:.2f}%, and the trust's "
        f"own liquidations fetched between {100 * orland['proceeds'] / orland['appraisal']:.0f}% and {100 * park['proceeds'] / (park['appraisal'] * park['trust_share']):.0f}% "
        f"of appraisal. It may suit a buyer who has underwritten the building; it does not pass a rule-based review."])
    p.block(["E", "F", "G"], "Classes E, F and G", [
        f"<span class='label'>Review only.</span> No fund reports a valuation of any of them. Class G has lost {m(written_off)} of its {m(deal.classes['G'].balance)} and loses "
        f"the rest when the hotel is sold. Classes E and F are owed {m(owed['E'])} and {m(owed['F'])} of interest and are whole only if {esc(office['name'])} fetches "
        f"{m(floor['E'])} and {m(floor['F'])}, which is {100 * floor['E'] / office['value_now']:.0f}% and {100 * floor['F'] / office['value_now']:.0f}% of its appraisal. "
        f"What they are worth is the interest they collect before then, which this review does not price."],
        about="BB+ / BB-, B+ / B- and not rated at issue &nbsp;·&nbsp; Credit view: Weak")
    others = [n for n in p.order if c.loc[n, "kind"] != "principal" and n != "X-A"]
    p.block(["X-A"], "Class X-A", [
        f"<span class='label'>What it is.</span> An interest-only class on the senior certificates, in its last months: it is paid "
        f"{c.loc['X-A', 'coupon_pct']:.2f}% a year on a notional amount that ends when A-4 is repaid. Interest-only classes are quoted at 100% CPY, as if every loan repaid on the first "
        f"day it may without penalty. With years to run that hardly matters. With one year left it decides the answer: {c.loc['X-A', 'funds']:.0f} funds value the class at "
        f"{c.loc['X-A', 'mark_price']:.2f}% of its notional amount, all at one price, which is a yield of {xa_fast:.0f}% at that speed and {xa_slow:.0f}% if no loan repays "
        f"before maturity.",
        f"<span class='label'>Recommendation.</span> Review only. The valuation cannot be read as a yield, so there is no price to test: its value turns on a few months of "
        f"repayment timing that the model has no basis to call."], about="Interest only")
    p.block(others, f"Classes {join(others)}", [
        f"<span class='label'>Review only.</span> No fund reports a valuation of these interest-only classes. X-B is paid on Classes A-S, B and C; the others on Classes D to G, "
        f"and stop being paid as those are written off."], about="Interest only")

    # ---- appendices
    p.appendix("A", "The model and how it is checked")
    p.paragraph("Each loan is projected month by month from the terms in the servicer's loan-level file: Actual/360 interest, amortisation, balloon payments, administrative "
                "fees and the interest reserve. The waterfall pays interest and principal in the order the pooling and servicing agreement sets, carries shortfalls forward, and "
                "writes losses up from the most junior class. The sponsors' 5% takes its share of every dollar collected and lost, and the classes are run on the rest. Loans "
                "that default are advanced on, subject to appraisal reductions, charged special servicing fees and liquidated, with the proceeds applied in the agreement's "
                "order. The hotel already held by the trust starts with the advances, withheld interest, appraisal reduction and fees the trustee reports for it.")
    rows = p.check_rows() + [
        ["The two liquidations", "Principal lost, from the dates and the sale proceeds alone", f"{m(park['loss_engine'])} and {m(orland['loss_engine'])} against the trustee's "
                                                                                              f"{m(park['loss_reported'])} and {m(orland['loss_reported'])}"],
        ["Appraisal reductions", f"Interest withheld in {len(cuts)} loan-months", f"Within {100 * cut_gap:.1f}% on each of {cuts['pros_id'].nunique()} loans"]]
    p.add(table(["Checked against", "What is compared", "Result"], rows, "lll"))
    p.paragraph("Run <b>python run_cmbs_tieout.py bnk9</b> and <b>python -m pytest</b> to repeat every check. The loan tape is built from the loan-level file the trust filed at "
                "its offering, with no deal-specific parsing; the same reader reproduces the Annex A-1 tape of BANK 2024-BNK47 to the dollar.", "note")

    p.appendix("B", "Rules")
    p.rules("Class D falls here.")

    p.appendix("C", "Sources, assumptions and limits")
    p.add("<h3>Sources</h3><ul>"
          "<li>Class terms and the priority of payments: the prospectus, filed with the SEC. Ratings at issue: the term sheet filed with it.</li>"
          f"<li>Loan terms and today's position: the servicer's loan-level files (Form ABS-EE) from the offering to {p.report}, and the trustee's distribution statements "
          f"(Form 10-D) from {month(checks['history_first'] + '-01')} to {p.report}.</li>"
          "<li>The record of rated classes and companies: S&amp;P Global Ratings, Form NRSRO, Exhibit 1, annual filings of 2016 to 2026.</li>"
          f"<li>Prices, for this deal and for the market: valuations registered funds reported to the SEC (Form N-PORT data sets, {p.market['first'][:4]} to {p.market['last'][:4]}).</li>"
          "<li>Rates and benchmarks: the Treasury's daily par yield curve and high-quality market corporate bond curve; ICE BofA corporate index spreads published by the "
          "Federal Reserve Bank of St. Louis; the Federal Reserve Bank of New York's reference rates and tri-party repo statistics.</li>"
          f"<li>Historical defaults and losses of conduit loans: {esc(rv.HISTORY['source'])}, as reported in its press release.</li></ul>")
    p.add("<h3>Assumptions</h3><ul>"
          f"<li>A loan refinances at maturity if its property's income is at least {100 * rv.MIN_DEBT_YIELD:.0f}% of the balance due. If not, the property is valued at income over "
          f"{100 * rv.CAP_RATE:.1f}%: a loan covered by that value is extended two years and repays, paying a 1% workout fee, and one that is not is liquidated for it after 18 months.</li>"
          "<li>The hotel is sold a year from now at its latest appraisal less 10%. Its appraisal reduction stays the share of its balance it is today.</li>"
          "<li>Defeased loans pay as scheduled in every scenario.</li>"
          "<li>No loan prepays, except in pricing the interest-only classes, which follows the market's 100% CPY convention.</li>"
          "<li>Each class is priced at the spread implied by its latest fund valuation, unchanged since, read on the cash flows prices are quoted on. A class valued above "
          f"{rv.DISTRESSED_BP:,.0f} basis points is carried at its price.</li>"
          "<li>The historical default and loss rates, which are of loans over their whole lives, are applied to the loans still outstanding.</li>"
          "<li>What a class loses when it defaults is its loss in the worst-vintage scenarios. The financing spread over SOFR is assumed.</li></ul>")
    p.add("<h3>Limits</h3><ul>"
          "<li><span class='label'>Two transactions.</span> The model has been checked against this deal and one other on the same shelf. It refuses structures it has not been "
          "verified for.</li>"
          f"<li><span class='label'>Two liquidations.</span> They are real, and they are two. The engine's loss was within {100 * abs(park['loss_engine'] / park['loss_reported'] - 1):.0f}% "
          f"on one and {100 * abs(orland['loss_engine'] / orland['loss_reported'] - 1):.0f}% on the other.</li>"
          "<li><span class='label'>Ratings are as at issue.</span> Current ratings were not obtained. The record is read at the rating at issue only for classes that are owed no "
          "interest and have not lost credit support, and Class D shows that test can pass a class the market has marked down.</li>"
          "<li><span class='label'>The record is not this deal's.</span> It covers every CMBS class S&amp;P rated, of every type and age, in overlapping windows. It gives how "
          "often classes defaulted, not how much they lost.</li>"
          "<li><span class='label'>Scenarios are not forecasts.</span> No probability is attached to any one of them.</li>"
          "<li><span class='label'>Not modelled.</span> Nonrecoverability determinations before liquidation; new advances for taxes and insurance; yield maintenance; the "
          "clean-up call; Class R.</li>"
          "<li><span class='label'>Property income.</span> It is taken as reported, annualised from part-year statements, and compared with underwriting without adjustment for "
          "leases signed but not yet paying. A 7.5% yield on depressed income values an emptying building low and a re-leasing one too low.</li>"
          "<li><span class='label'>Prices are valuations.</span> Mostly from pricing services, not trades, and five to seven months old. Three rest on a single holding, and "
          "funds that share a pricing service count as one valuation, not several.</li>"
          f"<li><span class='label'>The three-year record has no crisis in it.</span> Its windows start between {p.starts[0]} and {p.starts[1]}. The ten-year record, which "
          f"includes 2005 to 2008, is several times worse for every rating.</li>"
          "<li><span class='label'>Statements before September 2021</span> are in a layout the reader does not take; the replay starts there.</li></ul>")
