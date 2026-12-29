"""The deal as it stands today: position, forward projection, prices, and the rules of the review."""
from datetime import date

import pandas as pd
import pytest

from cmbs import analytics, bnk47, review as rv, today
from cmbs.credit import LoanOutcome, project_pool_credit

AS_OF = date(2026, 12, 28)


@pytest.fixture(scope="module")
def position():
    return today.load_position("bnk47")


@pytest.fixture(scope="module")
def built():
    return rv.build("bnk47", AS_OF)


# ---- the position ------------------------------------------------------------------

def test_position_matches_the_trustee_and_servicer_reports(position):
    assert position.report_month == (2026, 11) and position.start == (2026, 12)
    certificates = sum(position.state[c].balance for c in position.deal.principal_classes)
    assert certificates == pytest.approx(position.pool_balance, abs=1.0)
    assert position.state["K-RR"].unpaid_interest == pytest.approx(86764.34)
    assert len(position.loans) == 52 and (position.loans["status_code"] == "0").sum() == 51


def test_the_model_tracks_the_servicer_after_29_months():
    checks = bnk47.tie_out_summary()
    assert checks["decrement_matched"] == checks["decrement_cells"] == 335
    assert checks["statement_interest_gap"] < 0.5 and checks["yield_gap_points"] < 0.002
    assert checks["months_since_cutoff"] == 29 and checks["loan_balance_gap_largest"] < 1.0 and checks["loan_balance_gap_pool"] < 1.0
    assert checks["loans_on_schedule"] == checks["loans_outstanding"] == 52
    # every statement since issue, each re-run from its opening position, and all of them carried forward in one run
    assert checks["history_months"] == 29 and checks["history_first"] == "2024-07" and max(checks["history_gap"].values()) < 0.25
    assert max(checks["carried_gap"].values()) < 5.0 and checks["history_loss_months"] == 0


def test_the_loan_in_default_is_sold_at_its_appraisal_less_a_haircut(position):
    assert [o.loan_id for o in position.known] == [33]
    outcome = position.known[0]
    assert outcome.default_period == 0 and outcome.severity_basis == "gross"       # already in default when the projection starts
    assert outcome.proceeds == pytest.approx((1 - today.APPRAISAL_HAIRCUT) * 7_800_000)
    assert outcome.lag_months == today.MONTHS_TO_RESOLVE - 1                       # sold a year after the report
    # what the trustee reports for the workout so far is carried in: advances for payments, taxes and insurance, and fifteen months of fees
    assert outcome.advances == pytest.approx(444_408.85 + 108_633.89) and outcome.fees_charged == pytest.approx(75_000.0)
    assert outcome.appraisal_reduction is None and outcome.interest_withheld == 0.0


def test_income_is_annualised_and_unusable_statements_are_left_out(position):
    loans = position.loans
    assert loans.loc[16, "income_ratio"] == pytest.approx(2 * 5676100.70 / 22589645.15)    # six months of 2026, doubled
    assert loans.loc[16, "dscr_now"] == pytest.approx(0.85)
    assert loans.loc[loans["cooperative"], "income_ratio"].isna().all()                    # cooperative housing does not report comparable income
    assert loans.loc[[27, 34], "income_ratio"].isna().all()                                # no statement filed
    restated = today.current_income_tape(position.tape, loans).set_index("loan_id")
    original = position.tape.set_index("loan_id")
    assert restated.loc[16, "uw_ncf_debt_yield"] == pytest.approx(original.loc[16, "uw_ncf_debt_yield"] * loans.loc[16, "income_ratio"])
    assert restated.loc[27, "uw_ncf_debt_yield"] == original.loc[27, "uw_ncf_debt_yield"]
    assert "with the special servicer" in rv.flags(loans)[33] and rv.flags(loans)[1] == ""


def test_sale_proceeds_in_dollars_replace_a_severity():
    deal, tape = bnk47.load()
    sold = lambda proceeds: project_pool_credit(tape, deal.first_due, [LoanOutcome(loan_id=33, default_period=16, lag_months=24, severity_basis="gross", proceeds=proceeds)])
    rich = sold(7_020_000.0).loans.set_index("loan_id").loc[33]
    assert rich["loss"] == 0.0 and rich["recovered"] > 4_900_000          # proceeds cover the balance, the fee and two years of advances
    poor = sold(3_000_000.0).loans.set_index("loan_id").loc[33]
    assert 2_500_000 < poor["loss"] < 3_300_000                           # $5.0m owed, $3.0m fetched, less the fee and the advances repaid first
    with pytest.raises(ValueError):
        LoanOutcome(loan_id=33, default_at_maturity=True, proceeds=1.0)   # proceeds are a gross-basis figure


# ---- forward from today -------------------------------------------------------------

def test_every_dollar_of_certificates_is_paid_or_written_off(position):
    _, result = today.project(position)
    paid, lost = result.classes["principal_paid"].sum(), result.classes["realized_loss"].sum()
    assert paid + lost == pytest.approx(position.pool_balance, abs=5.0)
    assert result.class_series("K-RR", "realized_loss").sum() < 0.01 * position.state["K-RR"].balance     # only the special servicing fees
    assert result.classes.loc[result.classes["class"] != "K-RR", "realized_loss"].sum() == 0.0


def test_a_buyer_sees_only_the_distributions_still_to_come(position):
    _, view = today.project(position, settlement=date(2026, 12, 30))
    first = view.classes.iloc[0]
    assert (int(first["year"]), int(first["month"])) == (2027, 1) and view.deal.accrual_start == "2026-12-01"
    assert view.deal.classes["A-2"].balance == pytest.approx(65_786_000.0)
    assert view.deal.classes["A-1"].balance < position.state["A-1"].balance       # December's principal has been paid
    price = analytics.price_from_yield(view, "A-5", 0.0564)
    assert analytics.bond_equivalent_yield(view, "A-5", price) == pytest.approx(0.0564, abs=1e-9)
    _, earlier = today.project(position, settlement=date(2026, 12, 10))           # before the December distribution
    assert int(earlier.classes.iloc[0]["month"]) == 12


def test_fund_valuations_become_spreads():
    spreads = today.spreads_at_marks("bnk47", today.fund_marks("bnk47"))
    assert set(spreads.index) == {"A-1", "A-2", "A-5", "X-A", "X-B", "A-S", "B", "C"}
    assert spreads.loc["A-5", "funds"] == 4 and spreads.loc["A-5", "mark_price"] == pytest.approx(102.536, abs=0.01)
    assert 40 < spreads.loc["A-5", "spread_bp"] < spreads.loc["A-S", "spread_bp"] < spreads.loc["C", "spread_bp"] < 400
    curve, when = today.treasury_curve(date(2026, 12, 30))
    assert when == date(2026, 12, 24) and curve[10] == pytest.approx(0.0504)


def test_the_treasury_curve_includes_bills():
    curve, when = today.treasury_curve(date(2026, 12, 30))
    assert when == date(2026, 12, 24) and curve[0.25] == pytest.approx(0.0446) and curve[0.5] == pytest.approx(0.0466) and curve[1.0] == pytest.approx(0.0477)
    # a class with four months to run is set against a bill, not the one-year note
    assert curve[0.25] < today.interpolate(curve, 0.34) < curve[0.5] < curve[1.0]


def test_a_defective_monthly_filing_is_passed_over():
    # the trust's loan-level filing for May 2026 holds 13 loans and July's carries another pool's notes: neither adds up to the certificates
    for month in ("2026-05", "2026-07"):
        with pytest.raises(today.Unreconciled):
            today.load_position("bnk47", month)
    assert today.position_on("bnk47", date(2026, 5, 31)).report_month == (2026, 4)
    assert today.position_on("bnk47", date(2026, 7, 31)).report_month == (2026, 6)
    assert today.position_on("bnk47", date(2026, 6, 30)).report_month == (2026, 6)


def test_prices_are_read_and_carried_on_the_quoting_convention(position):
    # as quoted, the loan in default pays to maturity; with no further defaults it is sold in a year and repays Class A-1 early
    _, quoted = today.project(position, settlement=date(2026, 12, 30), as_quoted=True)
    _, base = today.project(position, settlement=date(2026, 12, 30))
    assert analytics.weighted_average_life(base, "A-1") < analytics.weighted_average_life(quoted, "A-1")
    assert analytics.weighted_average_life(base, "A-5") == pytest.approx(analytics.weighted_average_life(quoted, "A-5"), abs=0.05)


# ---- the review ---------------------------------------------------------------------

def test_rules():
    none = {s: 0.0 for s in (rv.BASE,) + rv.MILD + rv.WORST}
    assert rv.credit_view(none) == "Very strong"
    assert rv.credit_view(none | {"Worst vintage, early": 4.8}) == "Strong"                      # clipped in a worst-vintage repeat
    assert rv.credit_view(none | {"Worst vintage": 100.0, "Worst vintage, early": 100.0}) == "Adequate"     # written off in one
    assert rv.credit_view(none | {"Historical average": 16.0, "Worst vintage": 100.0}) == "Weak"
    assert rv.recommend("Very strong", True, True, good_use=True) == "Buy"
    assert rv.recommend("Very strong", True, True, good_use=False) == "Neutral"                  # safe, and priced as safe
    assert rv.recommend("Strong", True, False, good_use=True) == "Review only"                   # no fund valuation
    assert rv.recommend("Weak", False, False) == "Review only"                                   # retained, not for sale
    assert rv.recommend("Adequate", True, True, good_use=False) == "Not recommended"
    assert rv.recommend("Adequate", True, True, good_use=True) == "Buy"
    assert rv.recommend("Interest only", True, True, margin_bp=30.0, keeps_spread=False) == "Neutral"
    assert rv.recommend("Interest only", True, True, margin_bp=30.0, keeps_spread=True) == "Buy"
    assert rv.recommend("Weak", True, True, good_use=True) == "Avoid"


def test_what_high_grade_corporate_bonds_pay():
    points, month = rv.corporate_points()
    assert month == "2026-11" and 30 < points[2.0] < points[5.0] < points[10.0] < 150
    assert rv.corporate_spread(points, 1.0) == points[2.0] and points[5.0] < rv.corporate_spread(points, 7.0) < points[10.0]


def test_review_of_the_deal(built):
    c = built.classes
    offered = ["A-1", "A-2", "A-3", "A-SB", "A-5", "X-A", "X-B", "A-S", "B", "C"]
    assert list(c.loc[offered, "recommendation"]) == ["Buy", "Buy", "Review only", "Review only", "Neutral", "Neutral", "Neutral", "Buy", "Not recommended", "Not recommended"]
    assert (c.loc[[n for n in c.index if n.endswith("-RR")], "recommendation"] == "Review only").all()
    seniors = list(built.position.deal.senior_principal)
    assert (built.losses.loc[seniors] < rv.NO_LOSS).all().all()
    assert built.losses.loc["B", "Worst vintage"] == pytest.approx(100.0) and 2.0 < built.losses.loc["A-S", "Worst vintage"] < rv.SMALL_LOSS
    # the pool loses what the record says, as a share of today's balance
    assert built.pools.loc["Worst vintage", "pool_loss_pct"] == pytest.approx(16.3, abs=0.6)
    assert built.pools.loc["Historical average", "pool_loss_pct"] == pytest.approx(4.4, abs=0.3)
    # the record of rated classes: each class is matched on the lowest of its ratings
    assert list(c.loc[["A-5", "A-S", "B", "C", "D-RR", "E-RR"], "rating"]) == ["AAA", "AAA", "AA-", "A", "A-", "BBB"]
    assert c.loc["A-S", "chance_pct"] < 2.0 < c.loc["B", "chance_pct"] < c.loc["C", "chance_pct"] < c.loc["F-RR", "chance_pct"]
    # use of capital: the senior classes carry no expected loss; the thin classes carry most of their spread in it
    assert built.record_years == 10 and built.reference == "A-5" and c["rating_stands"].drop("K-RR").all() and not c.loc["K-RR", "rating_stands"]
    assert c.loc["A-5", "expected_loss_bp"] == 0.0 and c.loc["A-S", "expected_loss_bp"] < 1.0
    # the spread read from the valuation is the spread the class earns with no further defaults, except where the loan in default changes its cash flows
    assert c.loc["A-5", "spread_bp"] == pytest.approx(c.loc["A-5", "mark_spread_bp"], abs=0.5) and not c["price_carried"].fillna(False).any()
    assert c.loc["B", "expected_loss_bp"] > 0.6 * c.loc["B", "spread_bp"] and c.loc["B", "margin_over_hurdle_bp"] < -100 and c.loc["C", "margin_over_hurdle_bp"] < -50
    assert c.loc["A-S", "good_use"] and c.loc["A-S", "covered"] and not c.loc["B", "covered"] and not c.loc["A-5", "good_use"]
    assert c.loc["B", "spare_loss_pct"] < c.loc["C", "spare_loss_pct"] < c.loc["A-S", "spare_loss_pct"]
    # against A-5: B breaks even at a chance below what the record shows for its rating; A-S well above
    assert built.breakeven.loc["B"].max() < c.loc["B", "chance_pct"] / 100 and built.breakeven.loc["A-S"].min() > 10 * c.loc["A-S", "chance_pct"] / 100
    # on today's income one more loan fails: the office loan maturing in 2029
    events = built.events[rv.TODAY]
    assert set(events.loc[events["outcome"] == "Defaults", "loan_id"]) == {16, 33}
    # a class priced above par earns more when it is repaid later
    assert built.lives.loc["A-2", rv.TODAY] > built.lives.loc["A-2", rv.BASE] and built.yields.loc["A-2", rv.TODAY] > built.yields.loc["A-2", rv.BASE]
    # appraisal reductions carry interest shortfalls up to the junior AAA class in a worst-vintage repeat, and no higher
    worst = built.runs["Worst vintage"]
    short = worst.classes.groupby("class")["interest_shortfall"].max()
    assert short["A-S"] > 1_000_000 and short["A-5"] == 0.0
    # how far income must fall before a loss rises with seniority
    falls = c.loc[["J-RR", "C", "A-S", "A-5"], "income_fall_before_loss_pct"].astype(float)
    assert falls.is_monotonic_increasing and c.loc["K-RR", "income_fall_before_loss_pct"] == 0.0


def test_the_calls_on_the_thin_classes_do_not_rest_on_the_crisis_years(built):
    """Four of the record's eleven ten-year windows start in 2005 to 2008. On the other seven, Classes B and C still fail."""
    later = {n: rv.use_on_later_windows(built, n) for n in ("A-S", "B", "C")}
    c = built.classes
    assert later["B"].chance < 0.4 * c.loc["B", "chance_pct"] and later["C"].chance < 0.6 * c.loc["C", "chance_pct"]
    assert c.loc["B", "margin_over_hurdle_bp"] < later["B"].margin < -50 and c.loc["C", "margin_over_hurdle_bp"] < later["C"].margin < -50
    assert not built.hurdles.passes(later["B"]) and not built.hurdles.passes(later["C"]) and built.hurdles.passes(later["A-S"])


def test_interest_only_classes_feel_the_stress(built):
    """A loan the scenario has failing at maturity does not repay early, so the interest-only classes' yields move with the scenario."""
    for name in ("X-A", "X-B"):
        assert built.yields.loc[name].round(2).nunique() >= 6
    # later repayment pays an interest-only class for longer; early liquidation cuts it off
    assert built.yields.loc["X-A", "Income 30% lower"] > built.yields.loc["X-A", rv.BASE] > built.yields.loc["X-A", "Worst vintage, early"]


def test_saved_review_matches_the_rules():
    saved = pd.read_csv(bnk47.ROOT / "outputs" / "cmbs_review" / "bnk47_classes.csv").set_index("class")
    assert saved.loc["A-S", "recommendation"] == "Buy" and saved.loc["A-5", "recommendation"] == "Neutral"
    assert (saved.loc[["B", "C"], "recommendation"] == "Not recommended").all()
    assert saved.loc["A-5", "price"] == pytest.approx(100.59, abs=0.05) and saved.loc["A-S", "yield_pct"] > saved.loc["A-5", "yield_pct"]
