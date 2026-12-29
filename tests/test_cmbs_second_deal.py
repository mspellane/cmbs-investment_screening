"""A second deal, entered from its public filings alone: BANK 2017-BNK9, nine years old, with real losses.

The first half checks the general machinery (the loan-level file reader, the prospectus and statement readers, a
vertical retained interest) against both deals. The second half is the older deal's history: every statement since
2021 replayed, its two liquidations, its appraisal reductions, and the review of it as it stands today.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from cmbs import absee, library, prospectus, review as rv, statement, today
from cmbs.credit import LoanOutcome, ServicingTerms, project_pool_credit
from cmbs.deal import load_deal
from cmbs.loans import project_pool
from cmbs.waterfall import ClassState, initial_state, run_waterfall

AS_OF = date(2026, 12, 28)
KEY = "bnk9"


@pytest.fixture(scope="module")
def checks():
    return library.tie_out_summary(KEY)


@pytest.fixture(scope="module")
def position():
    return today.load_position(KEY)


@pytest.fixture(scope="module")
def built():
    return rv.build(KEY, AS_OF)


# ---- reading the filings ---------------------------------------------------------------

def test_the_loan_file_gives_the_same_tape_as_the_prospectus_annex():
    """For the deal whose Annex A-1 was parsed by hand, the general reader arrives at the same loans."""
    deal, annex = library.load("bnk47")
    files = library.files("bnk47")
    tape = absee.tape(absee.loans(absee.read(files.path(files.offering_loans))), deal.first_due, "securitization")
    a, b = annex.set_index("loan_id"), tape.set_index("loan_id")
    for column in ("rem_term", "rem_io_months", "rem_amort", "seasoning", "protected_payments_cpp", "protected_payments_cpy"):
        assert (a[column].astype(int) == b[column].astype(int)).all(), column
    assert (a["cutoff_balance"] - b["cutoff_balance"]).abs().max() < 1.0 and (a["rate"] - b["rate"]).abs().max() < 1e-7
    assert (a["monthly_pi"].fillna(0.0) - b["monthly_pi"]).abs().max() < 0.01 and (a["admin_fee_rate"] - b["admin_fee_rate"]).abs().max() < 1e-9
    assert b.loc[17, "ard"] and b.loc[17, "rem_term"] == 119                       # the loan with an anticipated repayment date repays on it
    theirs, ours = project_pool(annex, deal.first_due), project_pool(tape, deal.first_due)
    assert np.abs(theirs.principal.sum(axis=0) - ours.principal.sum(axis=0)).max() < 5.0
    assert np.abs(theirs.net_interest_remitted.sum(axis=0) - ours.net_interest_remitted.sum(axis=0)).max() < 1.0
    # and the trust's share of each loan split with other holders, which Annex A-1 states and the loan file only implies
    split = a[a["pari_passu"].fillna(False)].index.difference([3])
    assert (a.loc[split, "trust_share"] - b.loc[split, "trust_share"]).abs().max() < 0.002 and (b.loc[b.index.difference(a[a["pari_passu"].fillna(False)].index), "trust_share"] == 1.0).all()


def test_a_monthly_loan_file_projects_the_same_cash_as_the_tape_at_issue():
    deal, annex = library.load("bnk47")
    now = absee.tape(absee.loans(absee.read(library.files("bnk47").path("loans_2026-11.xml"))), (2026, 12), "report")
    from_issue, from_today = project_pool(annex, deal.first_due), project_pool(now, (2026, 12))
    k = 29
    assert from_today.due_months[0] == from_issue.due_months[k]
    assert np.abs(from_issue.principal.sum(axis=0)[k:] - from_today.principal.sum(axis=0)).max() < 5.0
    assert np.abs(from_issue.net_interest_remitted.sum(axis=0)[k:] - from_today.net_interest_remitted.sum(axis=0)).max() < 10.0


def test_property_names_filed_in_capitals_are_put_in_ordinary_case():
    assert absee._name("BWI AIRPORT MARRIOTT") == "BWI Airport Marriott" and absee._name("MARRIOTT AT LEGACY TOWN CENTER") == "Marriott at Legacy Town Center"
    assert absee._name("Bass Pro & Cabela's Portfolio") == "Bass Pro & Cabela's Portfolio"


def test_the_prospectus_reader_reproduces_the_tables_saved_by_hand():
    """The first deal's tables were extracted once by hand; the reader gets the same from the filed document."""
    text = prospectus.text_of(library.files("bnk47").path(library.files("bnk47").prospectus))
    folder = library.files("bnk47").folder
    saved = pd.read_csv(folder / "prospectus_decrement_tables.csv", dtype=str)
    read = prospectus.decrement_tables(text)
    merged = read.merge(saved, on=["class", "distribution_date"], suffixes=("", "_saved"))
    assert len(read) == len(saved) == len(merged) == 83
    number = lambda column: column.str.rstrip("%").astype(float)
    assert all((number(merged[f"cpp_{s}"]) == number(merged[f"cpp_{s}_saved"])).all() for s in prospectus.SPEEDS)
    assert len(prospectus.yield_tables(text)) == 70
    schedule = prospectus.planned_balance(text)
    assert len(schedule) == 112 and schedule["2024-07"] == 14_226_000.0 and schedule == load_deal(library.files("bnk47").deal_file).planned_balance


def test_the_statement_reader():
    report = statement.read(library.files(KEY).path(library.files(KEY).latest_statement))
    assert report.distribution_date == pd.Timestamp("2026-12-17") and len(report.classes) == 20
    assert report.classes.loc["G", "realized_losses"] == pytest.approx(14_386_789.90) and report.classes.loc["RR Interest", "realized_losses"] == pytest.approx(757_199.47)
    assert report.classes.loc["E", "prior_interest_shortfalls"] == pytest.approx(560_314.95) and report.classes.loc["X-A", "is_notional"]
    assert report.funds["Total Expenses/Reimbursements"] == pytest.approx(-253_704.28) and report.funds["Total Principal Collected"] == pytest.approx(45_656_813.95)
    assert report.loans["ending_balance"].sum() == pytest.approx(711_655_133.39) and report.loans.loc["8", "appraisal_reduction_amount"] == pytest.approx(17_622_853.26)
    sold = report.liquidated.loc["7"]
    assert sold["gross_proceeds"] == pytest.approx(49_601_882.14) and sold["realized_loss"] == pytest.approx(15_143_989.37)
    assert report.shortfalls.loc["8", "aser"] == pytest.approx(70_711.70) and report.shortfalls.loc["7", "special_servicing_fee"] == pytest.approx(-324_583.39)


# ---- the structure ---------------------------------------------------------------------

def test_the_sponsors_slice_takes_its_share_of_every_dollar():
    deal, _ = library.load(KEY)
    assert deal.retained_share == 0.05
    whole = sum(spec.balance for spec in deal.classes.values() if spec.kind == "principal") / 0.95
    assert whole == pytest.approx(1_053_725_816.90, abs=1.0)                        # the certificates and the retained interest of $52,686,290.90
    # one month: $5m of interest and $2m of principal collected on the whole pool, and the pool written down by $3m
    state = initial_state(deal)
    result = run_waterfall(deal, [(2018, 1)], interest_available=np.array([5e6]), principal_available=np.array([2e6]), wac_rate=np.array([0.04]),
                           pool_end_balance=np.array([whole - 2e6 - 3e6]), state=state)
    assert result.classes["principal_paid"].sum() == pytest.approx(0.95 * 2e6) and result.classes["realized_loss"].sum() == pytest.approx(0.95 * 3e6)
    paid_out = result.classes["interest_paid"].sum() + result.classes["principal_paid"].sum() + result.periods["residual"].sum()
    assert paid_out == pytest.approx(0.95 * 7e6) and result.classes["interest_shortfall"].sum() == pytest.approx(0.0, abs=1e-6)


def test_a_later_recovery_restores_a_balance_that_was_written_down():
    deal, _ = library.load(KEY)
    state = {name: ClassState(balance=spec.balance if spec.kind == "principal" else 0.0) for name, spec in deal.classes.items()}
    state["G"].balance -= 5e6
    state["G"].unreimbursed_loss = 5e6
    certificates = sum(st.balance for st in state.values())
    # the pool stands $1m above the certificates after the month: $1m of the earlier loss has come back
    result = run_waterfall(deal, [(2024, 3)], interest_available=np.array([0.0]), principal_available=np.array([0.0]), wac_rate=np.array([0.04]),
                           pool_end_balance=np.array([(certificates + 1e6) / 0.95]), state=state)
    g = result.classes.set_index("class").loc["G"]
    assert g["realized_loss"] == pytest.approx(-1e6) and g["end_balance"] == pytest.approx(deal.classes["G"].balance - 4e6)
    assert result.classes["realized_loss"].sum() == pytest.approx(-1e6)             # no other class is touched


def test_the_engine_reproduces_the_prospectus(checks):
    assert checks["decrement_matched"] == checks["decrement_cells"] == 350
    assert checks["life_gap_years"] < 0.006 and checks["yield_gap_points"] < 0.002 and checks["yield_values"] == 550


# ---- nine years of the trustee's statements -----------------------------------------------

def test_every_statement_since_2021_is_reproduced(checks):
    assert checks["history_months"] == 64 and checks["history_first"] == "2021-09" and checks["history_last"] == "2026-12"
    gap = checks["history_gap"]
    assert gap["rate"] < 1e-5 and max(gap["interest"], gap["shortfall"]) < 1.0 and max(gap["principal"], gap["loss"], gap["end_balance"]) < 0.05
    # six months in which principal was written off or written back, among them two recoveries that wrote Class G up
    monthly = checks["history"]
    moved = monthly[monthly["loss_reported"].abs() > 0.005]
    assert list(moved.index) == ["2023-08", "2024-03", "2024-05", "2024-06", "2025-11", "2026-12"] and (moved["loss_reported"] < 0).sum() == 2
    assert checks["history_losses"] == pytest.approx(21_551_967.42) and moved["loss"].max() < 0.05
    # and the fourteen months with a day of interest held back or released
    assert (monthly.drop(columns="loss_reported").loc[[m for m in monthly.index if m[5:] in ("01", "02", "03")]].max().max()) < 1.0


def test_one_run_through_all_64_months_ends_where_the_trustee_does(checks):
    carried = checks["carried"]
    assert (carried["end_balance_model"] - carried["end_balance_statement"]).abs().max() < 0.05
    assert carried.loc["G", "loss_model"] == pytest.approx(21_551_967.42, abs=0.05)
    assert (carried["shortfall_model"] - carried["shortfall_statement"]).abs().max() < 10.0 and carried.loc["G", "shortfall_statement"] > 4.7e6


def test_loans_still_on_their_schedule_match_the_servicer_after_nine_years(checks):
    assert checks["months_since_cutoff"] == 108 and checks["loans_outstanding"] == 38 and checks["loans_on_schedule"] == 37
    assert checks["loan_balance_gap_largest"] < 1.0


def test_fees_borne_on_a_loan_are_repaid_at_its_sale():
    """What the trust had paid in special servicing fees on Park Square, summed from the statements, is the amount returned to it in the month of the sale."""
    borne = library.fees_borne(KEY, "2026-11")
    assert borne[7] == pytest.approx(324_583.39) and library.fees_borne(KEY, "2026-12")[7] == pytest.approx(0.0, abs=0.01)
    # the engine does the same: the fees come back as interest in the month of the sale, and the principal recovered is that much less
    deal, tape = library.load(KEY)
    terms = ServicingTerms.from_deal(deal)
    outcome = LoanOutcome(loan_id=7, default_period=81, lag_months=26, severity_basis="gross", proceeds=49_601_882.14)
    pool = project_pool_credit(tape, deal.first_due, [outcome], terms)
    assert pool.expenses[81 + 26] < -300_000 and pool.expenses.sum() == pytest.approx(0.0, abs=1e-6)


def test_the_two_liquidations():
    sold = library.workouts(KEY)
    park, orland = sold.loc[7], sold.loc[25]
    assert park["trust_share"] == pytest.approx(0.375, abs=0.002) and park["months"] == 26 and orland["months"] == 34
    # told only when each loan defaulted, when it was sold and what the sale fetched
    assert park["loss_engine"] == pytest.approx(park["loss_reported"], rel=0.05)
    assert orland["loss_engine"] == pytest.approx(orland["loss_reported"], rel=0.20) and orland["loss_engine"] == pytest.approx(orland["loss_after_adjustments"], rel=0.15)
    for row in (park, orland):                                                      # principal lost and interest withheld together
        assert row["loss_engine"] + row["withheld_engine"] == pytest.approx(row["loss_reported"] + row["withheld_reported"], rel=0.08)
    # the rule of the latest appraisal less 10% missed on both, once each way
    assert park["loss_rule"] > 1.4 * park["loss_reported"] and orland["loss_rule"] < 0.75 * orland["loss_reported"]
    assert library.workouts("bnk47").empty


def test_interest_withheld_follows_the_appraisal_reduction():
    cuts = library.appraisal_reductions(KEY)
    by_loan = cuts.groupby("pros_id")[["withheld", "rule"]].sum()
    assert set(by_loan.index) == {"7", "8", "25"} and len(cuts) > 90
    assert ((by_loan["rule"] / by_loan["withheld"] - 1.0).abs() < 0.005).all()


# ---- the deal today ---------------------------------------------------------------------

def test_position(position):
    assert position.report_month == (2026, 12) and position.start == (2027, 1) and len(position.loans) == 38
    certificates = sum(position.state[c].balance for c in position.deal.principal_classes)
    assert certificates == pytest.approx(0.95 * position.pool_balance, abs=1.0)
    assert position.state["A-1"].balance == 0.0 and position.state["G"].unreimbursed_loss == pytest.approx(21_551_967.42, abs=0.05)
    assert position.state["F"].unpaid_interest == pytest.approx(821_000.89)
    loans = position.loans
    assert loans["defeased"].sum() == 6 and loans.loc[1, "modified"] and loans.loc[1, "maturity"].year == 2029 and loans.loc[1, "value_now"] == pytest.approx(70_900_000.0)
    assert pd.isna(loans.loc[1, "special_servicing_since"]) and loans.loc[1, "returned_from_special_servicing"].year == 2025        # back with the master servicer
    # the hotel the trust holds carries in what the trustee reports for it
    assert [o.loan_id for o in position.known] == [8] and set(position.settled) == {8} | set(loans.index[loans["defeased"]])
    hotel = position.known[0]
    assert hotel.proceeds == pytest.approx(0.9 * 34_900_000.0) and hotel.advances == pytest.approx(3_604_901.35) and hotel.interest_withheld == pytest.approx(3_163_139.67)
    assert hotel.appraisal_reduction == pytest.approx(17_622_853.26) and hotel.fees_charged > 500_000


def test_a_reduction_already_in_force_applies_from_the_first_month(position):
    pool, _ = today.project(position)
    hotel = position.loans.loc[8]
    share = 17_622_853.26 / hotel["balance"]
    assert pool.interest_not_advanced[0] == pytest.approx(pool.interest_not_advanced[5], rel=0.15) and pool.interest_not_advanced[0] > 60_000
    # January's remittance is 30 days of net interest: one of December's 31 is held in the interest reserve
    assert pool.interest_not_advanced[0] == pytest.approx(share * hotel["balance"] * (0.0482 - 0.00014) * 30 / 360, rel=0.01)


def test_review_of_the_older_deal(built):
    c = built.classes
    assert built.reference == "A-4" and built.record_years == 3 and "A-1" not in c.index           # paid-off classes are left out
    assert list(c.loc[["A-SB", "A-4", "A-S", "D"], "recommendation"]) == ["Buy", "Buy", "Buy", "Avoid"]
    assert (c.loc[["B", "C", "E", "F", "G", "X-B", "X-D", "X-A"], "recommendation"] == "Review only").all()
    assert list(c.loc[["A-SB", "A-4", "A-S", "B"], "view"]) == ["Very strong"] * 4 and (c.loc[["C", "D", "E", "F", "G"], "view"] == "Weak").all()
    # a class that is owed interest, or has lost credit support, is given no figure from the record
    assert not c.loc[["E", "F", "G"], "rating_stands"].any() and c.loc[["A-4", "A-S", "B", "C", "D"], "rating_stands"].all()
    assert c.loc["A-S", "rating"] == "AA" and c.loc["A-S", "chance_pct"] < 0.5 and pd.isna(c.loc["E", "hurdle_bp"])
    # a class valued for a loss keeps its last price; the others keep their spread
    assert c.loc["D", "price_carried"] and c.loc["D", "price"] == c.loc["D", "mark_price"] and not c.loc["A-4", "price_carried"]
    assert 60 < c.loc["A-4", "spread_bp"] < c.loc["A-S", "spread_bp"] < 300 and c.loc["A-S", "good_use"] and not c.loc["D", "good_use"]
    # a Weak class is an Avoid whatever it pays, and is not put through the tests of use of capital
    assert pd.isna(c.loc["D", "hurdle_bp"]) and c.loc["D", "recommendation"] == "Avoid"
    # with no further defaults the only loss is on the hotel, and it finishes Class G
    events = built.events[rv.BASE]
    assert list(events["loan_id"]) == [8] and built.losses.loc["G", rv.BASE] == pytest.approx(100.0) and built.losses.loc["F", rv.BASE] < rv.NO_LOSS
    # on today's income the largest loan fails, and the loss reaches Class D
    failed = built.events[rv.TODAY]
    assert 1 in set(failed.loc[failed["outcome"] == "Defaults", "loan_id"]) and built.losses.loc["D", rv.TODAY] > 50.0 and built.losses.loc["C", rv.TODAY] < rv.NO_LOSS
    # no scenario touches a defeased loan
    defeased = set(built.position.loans.index[built.position.loans["defeased"]])
    assert all(defeased.isdisjoint(set(e["loan_id"])) for e in built.events.values())
    # a class bought below par earns less when it is repaid later
    assert built.yields.loc["A-S"].min() < built.yields.loc["A-S", rv.BASE] and built.lives.loc["A-S"].max() > 2.0


def test_what_the_office_building_must_fetch(position):
    appraisal = float(position.loans.loc[1, "value_now"])
    floor = {n: rv.proceeds_before_loss(position, 1, n) for n in ("B", "C", "D", "E")}
    assert floor["B"] is None                                                        # safe even if the building fetches nothing
    assert floor["C"] < 0.3 * appraisal and 0.9 * appraisal < floor["D"] < appraisal < floor["E"]


def test_an_interest_only_valuation_that_cannot_be_read_as_a_yield(built):
    """Class X-A has a year left. Funds value it at more than it would be paid if every loan repaid on the first day it
    may, which is how interest-only classes are quoted, so no spread, price or yield is read from the valuation."""
    row = built.classes.loc["X-A"]
    assert row["price_basis"] == "unread" and pd.isna(row["price"]) and pd.isna(row["yield_pct"]) and row["mark_spread_bp"] < 0
    assert row["mark_yield_quoted_pct"] < 0 < row["mark_yield_no_prepayment_pct"] and row["recommendation"] == "Review only"
    assert "X-A" not in built.yields.index


def test_funds_that_share_a_price_are_one_valuation():
    marks = today.fund_marks(KEY)
    assert marks.loc["A-4", "funds"] == 14 and marks.loc["A-4", "distinct_prices"] == 4 and marks.loc["X-A", "distinct_prices"] == 1


def test_a_defeased_loan_does_not_prepay(position):
    """At the speed interest-only classes are quoted at, every loan free to repay does so on the first day it may. A defeased loan is not free to."""
    pool, _ = today.project(position, cpr=1.0, convention="CPY", as_quoted=True)
    tape = position.tape.set_index("loan_id")
    defeased = tape.index[tape["defeased"]]
    assert len(defeased) == 6
    from cmbs.loans import project_pool
    plain = project_pool(position.tape, position.start, cpr=1.0, convention="CPY")
    rows = [list(plain.loan_ids).index(i) for i in defeased]
    assert plain.prepayment[rows].sum() == 0.0 and plain.prepayment.sum() > 0.0
    last = [int(tape.loc[i, "rem_term"]) - 1 for i in defeased]
    assert all(plain.scheduled_principal[r, k] > 0.0 for r, k in zip(rows, last))               # each repays at its maturity
