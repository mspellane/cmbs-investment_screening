"""What is particular to the review of BANK 2024-BNK47: its opening, its conclusions and the paragraph on each class.

Every statement of fact in the text is asserted first, so the script stops if the numbers no longer support it.
"""
from __future__ import annotations

import pandas as pd

from . import review as rv
from .report import esc, join, money, month, table
from .review_page import MARKET, STEPS, Page, loss_cell, pct

FOOTER = "BANK 2024-BNK47 · Investment review · Not investment advice"
PDF = "CMBS investment review of BANK 2024-BNK47.pdf"


def market_level(year: int) -> float:
    """Median spread of the last senior class of ten-year deals with eight years or more to run, in one year, from the market panel."""
    return float(pd.read_csv(MARKET / "spread_levels_by_year.csv").set_index("year").loc[year, "last senior"])


def write(p: Page) -> None:
    r, c, loans, pos, deal, checks = p.r, p.c, p.loans, p.pos, p.deal, p.checks
    seniors, need, t = p.seniors, p.need, p.record_table
    now, every = p.market_now, p.market_all

    # ---- facts the text relies on
    special = loans[loans["special_servicing_since"].notna()]
    current = int((loans["status_code"] == "0").sum())
    weak = loans[(loans["dscr_now"] < 1.0) & loans["special_servicing_since"].isna()].sort_values("balance", ascending=False)
    assert len(special) == 1 and len(weak) >= 1
    assert list(c.loc[["A-1", "A-2", "A-5", "A-S", "B", "C"], "recommendation"]) == ["Buy", "Buy", "Neutral", "Buy", "Not recommended", "Not recommended"]
    assert (r.losses.loc[seniors].to_numpy() < rv.NO_LOSS).all() and c.loc["A-S", "view"] == "Strong" and c.loc["A-S", "margin_over_hurdle_bp"] >= need
    assert c.loc["B", "margin_over_hurdle_bp"] < 0 and c.loc["C", "margin_over_hurdle_bp"] < 0 and not c.loc["B", "covered"] and not c.loc["C", "covered"]
    assert checks["history_loss_months"] == 0 and p.years == 10 and r.reference == "A-5"
    watch, s33 = weak.iloc[0], special.iloc[0]
    maturing_2029 = loans[loans["maturity"].dt.year == 2029].sort_values("balance", ascending=False)
    a2_share = 100.0 * watch["balance"] / c.loc["A-2", "balance"]
    events_today = r.events[rv.TODAY]
    assert watch["name"] in set(events_today.loc[events_today["outcome"] == "Defaults", "name"]) and watch["maturity"].year == 2029
    watch_loss = float(events_today.loc[events_today["name"] == watch["name"], "loss"].iloc[0])
    y = lambda n: c.loc[n, "yield_pct"]
    gap = lambda a, b: 100.0 * (y(a) - y(b))
    as_loss = r.losses.loc["A-S", list(rv.WORST)]
    own = p.own_steps
    usual_b = float(now.loc[STEPS["B"], "median_gap_bp"])
    assert own["B"] < usual_b
    # Class B at the market's usual step over A-S, as a check on its single fund valuation
    b_spread = c.loc["A-S", "spread_bp"] + usual_b
    b_usual = r.hurdles.use(b_spread, c.loc["B", "treasury_pct"] + b_spread / 100.0, c.loc["B", "life_years"], c.loc["B", "chance_pct"], c.loc["B", "loss_if_default_pct"], True)
    assert not r.hurdles.passes(b_usual)
    gaps = checks["history_gap"]
    statement_gap = max(gaps["interest"], gaps["principal"], gaps["shortfall"], gaps["end_balance"])
    # the same three tests with the record read only on the start years after the 2005 to 2008 crisis
    later = {n: rv.use_on_later_windows(r, n) for n in ("A-S", "B", "C")}
    assert r.hurdles.passes(later["A-S"]) and not r.hurdles.passes(later["B"]) and not r.hurdles.passes(later["C"])
    assert later["B"].margin < 0 and later["C"].margin < 0 and not later["B"].covered and not later["C"].covered
    after = [year for year in p.record_all.columns if year >= rv.LATER_START]
    extra_all = float(p.record_all.loc["AA-"].mean() - p.record_all.loc["AAA"].mean())
    extra_later = float(p.record_all.loc["AA-", after].mean() - p.record_all.loc["AAA", after].mean())
    assert 10.0 * usual_b / extra_all < 100.0 < 10.0 * usual_b / extra_later          # the step's pay runs out on the full record, and never on the later years
    deals_now, deals_all = int(now.loc[STEPS["B"], "deals"]), int(every.loc[STEPS["B"], "deals"])
    usual_b_all = float(every.loc[STEPS["B"], "median"])
    p.remember(class_b_at_usual_step={"spread_bp": b_spread, "margin_over_hurdle_bp": b_usual.margin}, statement_gap=statement_gap,
               later_windows={n: {"chance_pct": u.chance, "expected_loss_bp": u.expected_loss, "hurdle_bp": u.hurdle, "margin_bp": u.margin, "passes": bool(r.hurdles.passes(u))}
                              for n, u in later.items()},
               aa_step={"extra_defaults_all": extra_all, "extra_defaults_later": extra_later, "deals_latest_year": deals_now, "deals_all_years": deals_all})

    # ---- front page
    p.open()
    buys_short = [n for n in seniors if c.loc[n, "recommendation"] == "Buy"]
    p.lead(f"Class A-S is the best value in the transaction. It yields {y('A-S'):.2f}%, {gap('A-S', 'A-5'):.0f} basis points more than Class A-5. In the record, "
           f"{c.loc['A-S', 'chance_pct']:.1f}% of AAA-rated CMBS classes defaulted within ten years, and in a repeat of the worst vintage this class loses "
           f"{loss_cell(float(as_loss.max()))} of its principal. Classes {join(buys_short)} are also recommended, as short holdings. Class A-5 is Neutral: it loses nothing "
           f"in any scenario but pays no more than high-grade corporate bonds. Classes B and C are not recommended. Classes with their ratings defaulted "
           f"{c.loc['B', 'chance_pct']:.0f}% and {c.loc['C', 'chance_pct']:.0f}% of the time within ten years, as often as companies rated {c.loc['B', 'corporate_twin']} and "
           f"{c.loc['C', 'corporate_twin']}, and they pay {-c.loc['B', 'margin_over_hurdle_bp']:.0f} and {-c.loc['C', 'margin_over_hurdle_bp']:.0f} basis points less than "
           f"corporate bonds with the same expected loss ({-later['B'].margin:.0f} and {-later['C'].margin:.0f} on the record without 2005 to 2008). The pool is performing: {current} of {len(loans)} loans are current and no principal has been lost.")
    p.recommendations("Classes D-RR to K-RR are retained.")
    p.conclusions([
        ("The model is checked against the documents.",
         f"It reproduces all {checks['decrement_cells']} cells of the prospectus decrement tables, each of the {checks['history_months']} monthly trustee statements since issue to "
         f"within ${statement_gap:.2f} on any class, and every loan's balance {checks['months_since_cutoff']} months after the cut-off date to within "
         f"${checks['loan_balance_gap_largest']:.2f}. Its handling of losses is checked against BANK 2017-BNK9, which has had them."),
        ("The pool.",
         f"One loan of {money(s33['balance'])} ({esc(s33['name'])}) has been with the special servicer since {month(s33['special_servicing_since'])}; its property was appraised at "
         f"{money(s33['value_now'])} in {month(s33['value_now_date'])}, above the debt. The loan to watch is {esc(watch['name'])}: {money(watch['balance'])}, "
         f"{watch['property_type'].lower()}, maturing {month(watch['maturity'])}, with income covering {watch['dscr_now']:.2f} times its debt service against "
         f"{watch['dscr_underwritten']:.2f} at underwriting. It supplies {a2_share:.0f}% of what repays Class A-2."),
        ("The record.",
         f"Ratings on CMBS classes have meant more risk than the same ratings on companies. Over ten-year windows starting {p.starts[0]} to {p.starts[1]}, "
         f"{t.loc['AA-', 'mean']:.0f}% of AA- classes and {t.loc['A', 'mean']:.0f}% of single-A classes defaulted, against {t.loc['AA-', 'corporate']:.1f}% and "
         f"{t.loc['A', 'corporate']:.1f}% of companies with those ratings. Leaving out the four windows that start in 2005 to 2008, the figures are "
         f"{p.record_all.loc['AA-', after].mean():.1f}% and {p.record_all.loc['A', after].mean():.1f}%."),
        ("Value.",
         f"After expected losses, A-S pays {c.loc['A-S', 'margin_over_hurdle_bp']:.0f} basis points more than corporate bonds with the same expected loss, and keeps a margin "
         f"unless a default costs more than {c.loc['A-S', 'spare_loss_pct']:.0f}% of its principal. Class B is paid for its risk only if a default costs less than "
         f"{c.loc['B', 'spare_loss_pct']:.0f}% of its principal, and Class C less than {c.loc['C', 'spare_loss_pct']:.0f}%."),
        ("The market.",
         f"The step from junior AAA to AA paid a median {usual_b:.0f} basis points in {p.market_year}, across {deals_now} deals ({usual_b_all:.0f} across {deals_all} since "
         f"{p.market['first'][:4]}). On the full record that is the worst-paid step in the stack: the pay is used up if a default costs {10 * usual_b / extra_all:.0f}% of the "
         f"class. On the start years after 2008 it covers even a total loss."),
        ("Prices.",
         "They are fund valuations, not trades, several months old. Classes A-S, B and C are each valued by one fund. A dealer's quote should replace them before any trade."),
    ])
    p.notice()

    # ---- 1. the transaction today
    p.section("The transaction today")
    cutoff = sum(spec.balance for spec in deal.classes.values() if spec.kind == "principal")
    shortfall = float(pos.state["K-RR"].unpaid_interest)
    p.paragraph(f"The trust issued {money(cutoff)} of certificates in June 2024 against {len(loans)} fixed-rate commercial mortgage loans. After {checks['months_since_cutoff']} "
                f"distributions the pool stands at {money(pos.pool_balance)}. The whole reduction is scheduled amortisation: no loan has prepaid, and no principal has been lost. "
                f"Special servicing fees on one loan have left Class K-RR short ${shortfall:,.0f} of interest to date.")
    p.class_table("Ratings are Fitch, Moody's and KBRA as expected at issue. Classes A-1 to A-5 share losses equally once the classes below them are exhausted, so they have the "
                  "same credit support. Expected repayment is from the scenario with no further defaults. Classes C to K-RR pay the pool's weighted average net rate. Classes "
                  "D-RR to K-RR, in grey, are held by the third-party purchaser under the risk retention rules.")

    # ---- 2. the loans
    p.section("The loans")
    p.income()
    p.standouts(f"{esc(watch['name'])} reports {pct(watch['occupancy_now'])} occupancy, so its shortfall may be rent that has yet to start under new leases.")
    p.maturities()

    # ---- 3. stress
    p.section("What it would take to lose principal")
    p.scenarios()
    p.class_losses(f"Class K-RR loses {r.losses.loc['K-RR', rv.BASE]:.1f}% with no further defaults: the sale of the specially serviced property repays the advances made on "
                   f"the loan ahead of principal.")
    p.paragraph(f"On today's income one more loan fails: {esc(watch['name'])} cannot refinance in {watch['maturity'].year} and is sold at a loss of {money(watch_loss)}, which Class "
                f"K-RR absorbs. It takes a fall in income of {c.loc['J-RR', 'income_fall_before_loss_pct']:.0f}% from today to reach Class J-RR, "
                f"{c.loc['C', 'income_fall_before_loss_pct']:.0f}% to reach Class C and {c.loc['A-S', 'income_fall_before_loss_pct']:.0f}% to reach Class A-S. History is the "
                f"harder test: the {rv.HISTORY['worst_vintage']} vintage lost {100 * rv.HISTORY['worst_loss_rate']:.1f}% of its balance, which passes through every class below "
                f"A-S and takes {loss_cell(float(as_loss.max()))} of A-S.")

    # ---- 4. the record
    p.section("How often classes like these have defaulted", keep=True)
    p.record(f"With {c.loc['A-5', 'support_pct']:.0f}% of the pool beneath them the senior classes of this deal are safer than the average AAA class in the record.")
    p.paragraph(f"A single-A CMBS class has defaulted {t.loc['A', 'mean'] / t.loc['A', 'corporate']:.0f} times as often as a single-A company, and about as often as a company "
                f"rated {t.loc['A', 'twin']}. The gap is widest in the middle of the stack, where classes are thin and a loss that reaches one takes most of it. The review turns "
                f"the record into an expected loss: the average share that defaulted, times what the class loses in the model when the pool loses what the worst vintage lost, "
                f"spread over the ten years.")

    # ---- 5. valuation
    p.section("Valuation")
    p.valuation(f"Registered funds report the value of each holding to the SEC. Each class's latest valuation is turned into a spread over Treasuries on its own date, using the "
                f"model's cash flows, and that spread is applied to the Treasury curve of {r.curve_date.day} {r.curve_date:%B %Y}. Treasury yields have risen since the valuations, "
                f"so prices today are lower than the funds reported.")
    p.yields("Classes above par gain yield when they are repaid later, which is why A-2 and A-3 earn more under stress. Interest-only classes earn more when loans run past "
             "their maturity, and less when loans are liquidated early.")
    p.market_steps(f"Class B of this deal is valued {own['B']:.0f} basis points over A-S by its one fund, against {usual_b:.0f} across the market this year. At {usual_b:.0f} it "
                   f"would still pay {-b_usual.margin:.0f} basis points less than corporate bonds with the same expected loss.")
    p.capital()
    p.add("<h3>The same tests without the crisis years</h3>")
    rows = [[f"<b>{n}</b>", f"{c.loc[n, 'chance_pct']:.1f}%", f"{c.loc[n, 'margin_over_hurdle_bp']:+.0f}", f"{u.chance:.1f}%", "under 1" if u.expected_loss < 1 else f"{u.expected_loss:.0f}",
             f"{esc(u.equivalent)}, {u.hurdle:.0f}", f"{u.margin:+.0f}", f"<b>{'Yes' if r.hurdles.passes(u) else 'No'}</b>"] for n, u in later.items()]
    p.add(table(["Class", "Defaulted in ten years,<br>all eleven start years", "Margin<br>(bp)", f"Defaulted in ten years,<br>start years {after[0]} to {after[-1]}",
                 "Expected loss<br>a year (bp)", "Corporate bonds with that<br>expected loss, and their spread", "Margin<br>(bp)", "Good use<br>of capital"], rows, "lrrrrlrl", tight=True))
    p.add(f"<p class='note'>Four of the record's eleven ten-year windows start in 2005 to 2008. Leaving them out, for classes and for companies alike, lowers every default "
          f"rate. Classes B and C still fail: a loss that reaches either takes all of it, so each would lose far more in a bad case than it earns, and each still pays less "
          f"than corporate bonds with the same expected loss.</p>")
    p.against_reference()

    # ---- 6. review by class
    p.section("Review by class")
    senior_credit = (f"<span class='label'>Credit.</span> {c.loc['A-5', 'support_pct']:.1f}% of the pool stands beneath the class, and it loses no principal in any scenario; "
                     f"the harshest loses {p.worst_loss:.1f}% of the pool.")
    life = lambda n, s: float(r.lives.loc[n, s])
    p.block(["A-1"], "Class A-1", [
        senior_credit,
        f"<span class='label'>Recommendation.</span> Buy, as a cash alternative. {money(c.loc['A-1', 'balance'])} is left, repaid within a year from scheduled amortisation and the "
        f"sale of the specially serviced property. It pays {c.loc['A-1', 'margin_over_hurdle_bp']:.0f} basis points more than high-grade corporate bonds of the same life. The amount "
        f"outstanding is small."])
    p.block(["A-2"], "Class A-2", [
        senior_credit,
        f"<span class='label'>What repays it.</span> Two loans maturing in 2029: {join([f'{esc(row.name)} ({money(row.balance)})' for row in maturing_2029.itertuples()])}. "
        f"{esc(watch['name'])} earns {watch['dscr_now']:.2f} times its debt service and fails the refinancing test on today's income. The class's average life then moves "
        f"from {life('A-2', rv.BASE):.1f} to {life('A-2', rv.TODAY):.1f} years.",
        f"<span class='label'>Recommendation.</span> Buy, as a short holding. It pays {c.loc['A-2', 'margin_over_hurdle_bp']:.0f} basis points more than high-grade corporate bonds. "
        f"At a price of {c.loc['A-2', 'price']:.2f} a longer life raises the yield, from {r.yields.loc['A-2', rv.BASE]:.2f}% to {r.yields.loc['A-2', rv.TODAY]:.2f}%, so the risk "
        f"is to timing and not to return."])
    p.block(["A-3"], "Class A-3", [
        senior_credit,
        f"<span class='label'>Recommendation.</span> Review only: no fund reports holding it, so the price is indicative. It is {money(c.loc['A-3', 'balance'])}, repaid after "
        f"A-2, and its life depends on A-2 being repaid on time: {life('A-3', rv.BASE):.1f} years with no further defaults, {life('A-3', rv.TODAY):.1f} on today's income."])
    p.block(["A-SB"], "Class A-SB", [
        senior_credit,
        f"<span class='label'>Recommendation.</span> Review only: no fund reports holding it. It is paid to a schedule from the pool's amortisation, and its life is "
        f"{life('A-SB', rv.BASE):.1f} years in almost every scenario."])
    p.block(["A-5"], "Class A-5", [
        senior_credit + f" It is {100 * c.loc['A-5', 'balance'] / sum(c.loc[n, 'balance'] for n in seniors):.0f}% of the senior certificates, and {c.loc['A-5', 'funds']:.0f} "
        f"funds reported a valuation of it in its latest month, at {c.loc['A-5', 'distinct_prices']:.0f} distinct prices.",
        f"<span class='label'>Recommendation.</span> Neutral. Its spread of {c.loc['A-5', 'spread_bp']:.0f} basis points is {abs(c.loc['A-5', 'margin_over_hurdle_bp']):.0f} "
        f"{'below' if c.loc['A-5', 'margin_over_hurdle_bp'] < 0 else 'above'} that of corporate bonds rated single-A or better at the same life, short of the {need:.0f} needed. "
        f"It is safe, and it is priced as safe. A-S pays {gap('A-S', 'A-5'):.0f} basis points more."])
    io = lambda n: (f"Class {n} yields {r.yields.loc[n, rv.BASE]:.2f}% at the 100% CPY at which interest-only classes are quoted, and between "
                    f"{r.yields.loc[n].min():.2f}% and {r.yields.loc[n].max():.2f}% across the scenarios.")
    p.block(["X-A", "X-B"], "Classes X-A and X-B", [
        f"<span class='label'>What they are.</span> Interest-only classes: they receive the difference between the pool's rate and the rates of the classes they reference, and "
        f"no principal. Their value depends on how long the loans stay outstanding. {io('X-A')} {io('X-B')}",
        f"<span class='label'>Recommendation.</span> Neutral. Their spreads, {c.loc['X-A', 'spread_bp']:.0f} and {c.loc['X-B', 'spread_bp']:.0f} basis points, are below those of "
        f"high-grade corporate bonds, and early liquidations cut their income. Class X-B is held by one fund."], about="Interest only")
    p.block(["A-S"], "Class A-S", [
        f"<span class='label'>Credit.</span> {c.loc['A-S', 'support_pct']:.1f}% of the pool stands beneath it. It loses nothing with income 30% lower or at the historical "
        f"average. In a repeat of the worst vintage it goes short of interest during the workouts and loses {loss_cell(float(as_loss.max()))} of its principal. Income would "
        f"have to fall {c.loc['A-S', 'income_fall_before_loss_pct']:.0f}% from today before it lost a dollar. In the record {c.loc['A-S', 'chance_pct']:.1f}% of AAA classes "
        f"defaulted within ten years, and {c.loc['A-S', 'chance_high_pct']:.1f}% in the worst start year.",
        f"<span class='label'>Recommendation.</span> Buy. It yields {y('A-S'):.2f}%, {gap('A-S', 'A-5'):.0f} basis points more than A-5, and passes all three tests: "
        f"{c.loc['A-S', 'margin_over_hurdle_bp']:.0f} basis points over corporate bonds with the same expected loss, {c.loc['A-S', 'earned_pct']:.1f}% of principal earned over "
        f"its life against {c.loc['A-S', 'bad_case_pct']:.1f}% lost in a bad case. In a repeat of the worst vintage it still yields "
        f"{r.yields.loc['A-S', list(rv.WORST)].min():.2f}% to {r.yields.loc['A-S', list(rv.WORST)].max():.2f}%, against {y('A-5'):.2f}% on A-5. One fund values it, so the "
        f"price needs confirming."])
    for n in ("B", "C"):
        row = c.loc[n]
        p.block([n], f"Class {n}", [
            f"<span class='label'>Credit.</span> {row['support_pct']:.1f}% of the pool stands beneath it and the class itself is {100 * row['balance'] / pos.pool_balance:.1f}% of "
            f"the pool. It loses nothing with income 30% lower or at the historical average, and all of its principal in a repeat of the worst vintage. In the record "
            f"{row['chance_pct']:.1f}% of classes rated {row['rating']} defaulted within ten years, the record of a company rated {row['corporate_twin']}.",
            f"<span class='label'>Recommendation.</span> Not recommended. It yields {y(n):.2f}%, {gap(n, 'A-5'):.0f} basis points more than A-5. Its expected loss is "
            f"{row['expected_loss_bp']:.0f} basis points a year, which takes most of its spread of {row['spread_bp']:.0f}; corporate bonds with that expected loss pay "
            f"{row['hurdle_bp']:.0f}. It would be paid for its risk only if a default cost less than {row['spare_loss_pct']:.0f}% of its principal, and the class is thin. "
            + (f"Its one valuation is also {own['B']:.0f} basis points over A-S, where the market pays {usual_b:.0f}." if n == "B" else
               f"It is the better of the two thin classes: {gap('C', 'B'):.0f} basis points more than B for the same outcome.")])
    retained = [n for n in p.order if not c.loc[n, "offered"]]
    first_weak = next(n for n in retained if c.loc[n, "view"] == "Weak")
    p.block(retained, f"Classes {retained[0]} to {retained[-1]}", [
        f"<span class='label'>Review only.</span> These {len(retained)} classes, {100 * sum(c.loc[n, 'balance'] for n in retained) / pos.pool_balance:.1f}% of the pool, are held by "
        f"the third-party purchaser under the risk retention rules and are not for sale. Classes {first_weak} and below lose principal at the historical average loss. "
        f"Class K-RR, the first to lose, is {100 * c.loc['K-RR', 'balance'] / pos.pool_balance:.1f}% of the pool and already bears the special servicing fees."],
        about="Retained under the risk retention rules")

    # ---- appendices
    p.appendix("A", "The model and how it is checked")
    p.paragraph("Each loan is projected month by month from the terms in the prospectus: Actual/360 interest, amortisation, balloon payments, administrative fees and the "
                "interest reserve. The waterfall pays interest and principal in the order the pooling and servicing agreement sets, carries shortfalls forward, and writes losses "
                "up from the most junior class. Loans that default are advanced on, subject to appraisal reductions, charged special servicing fees and liquidated, with the "
                "proceeds applied in the agreement's order: fees and advances, then principal, then the interest that was not advanced.")
    rows = [["Certificate summary in the prospectus", "Initial rates, weighted average lives and principal windows of every class", "All match as printed"]] + p.check_rows() + [
        ["Prices at issue", "Published yields at published prices, eight classes", "Match to four decimals"],
        ["Market panel", "Spread of the last senior class of new ten-year deals in 2024 against this deal's own pricing", f"{market_level(2024):.0f} against 95 basis points"]]
    p.add(table(["Checked against", "What is compared", "Result"], rows, "lll"))
    p.paragraph("Run <b>python run_cmbs_tieout.py bnk47</b> and <b>python -m pytest</b> to repeat every check. This deal has had no liquidation. The engine's handling of defaults, "
                "appraisal reductions, liquidations and losses is replayed against BANK 2017-BNK9, which has had two: see that deal's review.", "note")

    p.appendix("B", "Rules")
    p.rules("No class of this transaction falls here.")

    p.appendix("C", "Sources, assumptions and limits")
    p.add("<h3>Sources</h3><ul>"
          "<li>Loan terms, class terms and the priority of payments: the prospectus and its Annex A-1, and the pooling and servicing agreement, filed with the SEC.</li>"
          f"<li>Today's position: the trustee's distribution statement (Form 10-D) and the servicer's loan-level file (Form ABS-EE) for {p.report}; every monthly statement "
          f"since issue for the checks.</li>"
          "<li>The record of rated classes and companies: S&amp;P Global Ratings, Form NRSRO, Exhibit 1, annual filings of 2016 to 2026.</li>"
          f"<li>Prices, for this deal and for the market: valuations registered funds reported to the SEC (Form N-PORT data sets, {p.market['first'][:4]} to {p.market['last'][:4]}).</li>"
          "<li>Rates and benchmarks: the Treasury's daily par yield curve and high-quality market corporate bond curve; ICE BofA corporate index spreads published by the "
          "Federal Reserve Bank of St. Louis; the Federal Reserve Bank of New York's reference rates and tri-party repo statistics.</li>"
          f"<li>Historical defaults and losses of conduit loans: {esc(rv.HISTORY['source'])}, as reported in its press release.</li></ul>")
    p.add("<h3>Assumptions</h3><ul>"
          f"<li>A loan refinances at maturity if its property's income is at least {100 * rv.MIN_DEBT_YIELD:.0f}% of the balance due. If not, the property is valued at income over "
          f"{100 * rv.CAP_RATE:.1f}%: a loan covered by that value is extended two years and repays, paying a 1% workout fee, and one that is not is liquidated for it after 18 months.</li>"
          "<li>An appraisal arrives four months after the first missed payment and equals what the property later fetches. Interest is then advanced only against 90% of it.</li>"
          "<li>The specially serviced property is sold a year from now at its latest appraisal less 10%.</li>"
          "<li>No loan prepays, except in pricing the interest-only classes, which follows the market's 100% CPY convention.</li>"
          "<li>Each class is priced at the spread implied by its latest fund valuation, unchanged since. The spread is read on the cash flows prices are quoted on, every loan "
          "paying as scheduled.</li>"
          "<li>What a class loses when it defaults is its loss in the worst-vintage scenarios. The financing spread over SOFR is assumed.</li></ul>")
    p.add("<h3>Limits</h3><ul>"
          "<li><span class='label'>Two transactions.</span> The model has been checked against this deal and one other on the same shelf. It refuses structures it has not been "
          "verified for.</li>"
          "<li><span class='label'>The record is not this deal's.</span> It covers every CMBS class S&amp;P rated, of every type and age, in overlapping windows of which four of "
          "eleven start in 2005 to 2008. It gives how often classes defaulted, not how much they lost.</li>"
          "<li><span class='label'>Scenarios are not forecasts.</span> No probability is attached to any one of them.</li>"
          "<li><span class='label'>Not modelled.</span> Nonrecoverability determinations before liquidation; new advances for taxes and insurance; yield maintenance; the "
          "clean-up call; Classes V and R.</li>"
          "<li><span class='label'>Property income.</span> It is taken as reported, annualised from part-year statements, and compared with underwriting without adjustment for "
          "leases signed but not yet paying.</li>"
          "<li><span class='label'>Prices are valuations.</span> Mostly from pricing services, not trades, and several months old. Market spreads rest on an approximate life "
          "for each class; the gaps between classes of one deal do not.</li>"
          "<li><span class='label'>The public record has gaps.</span> Two of the trust's monthly loan-level filings, for May and July 2026, are defective (one is cut short, one "
          "carries another pool's notes) and are passed over.</li>"
          "<li><span class='label'>Ratings are as at issue.</span> Current ratings were not obtained.</li></ul>")
