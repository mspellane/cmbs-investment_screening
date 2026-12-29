"""Credit scenario engine and class comparison, on BANK 2024-BNK47."""
from dataclasses import replace

import numpy as np
import pytest

from cmbs import analytics, bnk47, relative_value as rv
from cmbs.loans import accrual_days
from cmbs.credit import (
    LoanOutcome,
    ServicingTerms,
    project_pool_credit,
    refinance_test,
    run_scenario,
    spread_default,
    uniform_default,
)
from cmbs.loans import project_pool
from cmbs.waterfall import run_waterfall

POOL = 1_081_999_008.0


def full_advancing(deal):
    """Servicing terms with interest advanced in full throughout a workout, for checks of the plain arithmetic."""
    return replace(ServicingTerms.from_deal(deal), appraisal_reductions=False)


@pytest.fixture(scope="module")
def deal_and_tape():
    return bnk47.load()


@pytest.fixture(scope="module")
def base(deal_and_tape):
    deal, tape = deal_and_tape
    return project_pool(tape, deal.first_due)


def _check_conservation(pool, result):
    classes, periods = result.classes, result.periods
    paid = classes.groupby("period")[["interest_paid", "principal_paid", "loss_reimbursed"]].sum().sum(axis=1)
    funds = periods["interest_available"] + periods["principal_available"] - periods["expenses_paid"]
    assert np.abs(paid.to_numpy() + periods["residual"].to_numpy() - funds.to_numpy()).max() < 0.01
    principal = classes[~classes["class"].isin(["X-A", "X-B"])]
    bonds = principal.groupby("period")["end_balance"].sum().to_numpy()
    # after losses are allocated the certificates equal the pool, every month
    assert np.abs(pool.pool_end_balance - bonds).max() < 0.01
    assert (classes[["interest_paid", "principal_paid", "loss_reimbursed", "end_balance"]].to_numpy() >= -1e-9).all()


def test_no_outcomes_reproduces_the_base_projection(deal_and_tape, base):
    deal, tape = deal_and_tape
    pool = project_pool_credit(tape, deal.first_due)
    assert np.abs(pool.interest_available - base.net_interest_remitted.sum(axis=0)).max() < 1e-6
    assert np.abs(pool.principal_available - base.principal.sum(axis=0)).max() < 1e-6
    assert np.abs(pool.pool_end_balance - base.end_balance.sum(axis=0)).max() < 1e-6
    assert np.abs(pool.wac_rate - base.wac_rate()).max() < 1e-12
    assert pool.expenses.sum() == 0.0 and pool.total_loss == 0.0


def test_net_severity_is_the_loss_to_the_trust(deal_and_tape, base):
    deal, tape = deal_and_tape
    outcome = LoanOutcome(loan_id=1, default_at_maturity=True, lag_months=12, severity=0.40)
    pool, result = run_scenario(deal, tape, [outcome], full_advancing(deal))
    assert pool.total_loss == pytest.approx(40_000_000.0)
    row = pool.loans[pool.loans["loan_id"] == 1].iloc[0]
    assert row["default_period"] == 119 and row["liquidation_period"] == 131
    # with no appraisal reduction, interest keeps reaching the trust while the loan is in default (it is advanced)
    assert pool.interest_available[125] == pytest.approx(100_000_000 * (0.05948 - 0.0001387) * 30 / 360, rel=0.04)
    # special servicing fee: 0.25% a year on the balance, each month in default
    assert pool.expenses.sum() == pytest.approx(100_000_000 * 0.0025 * 396 / 360, rel=0.01)
    losses = result.classes.groupby("class")["realized_loss"].sum()
    assert losses["K-RR"] == pytest.approx(32_460_008.0)
    assert losses["J-RR"] == pytest.approx(40_000_000.0 - 32_460_008.0)
    assert losses[["A-1", "A-2", "A-3", "A-SB", "A-5", "A-S", "B", "C", "D-RR", "E-RR", "F-RR"]].sum() == 0.0
    _check_conservation(pool, result)


def test_appraisal_reductions_cut_interest_advances(deal_and_tape):
    deal, tape = deal_and_tape
    outcome = LoanOutcome(loan_id=1, default_at_maturity=True, lag_months=12, severity=0.40)     # owed $100m, worth $60m
    full, full_result = run_scenario(deal, tape, [outcome], full_advancing(deal))
    cut, result = run_scenario(deal, tape, [outcome])
    # nothing changes until the appraisal, four months after the first missed payment
    assert cut.interest_available[122] == pytest.approx(full.interest_available[122]) and cut.interest_not_advanced[:123].sum() == 0.0
    # then interest is advanced only on what 90% of the property's value covers: $54m of about $103m owed
    k = 125
    loan_interest = 100_000_000 * (0.05948 - 0.0001387) * 30 / 360
    assert 0.46 < cut.interest_not_advanced[k] / loan_interest < 0.52
    assert cut.interest_available[k] == pytest.approx(full.interest_available[k] - cut.interest_not_advanced[k])
    # the classes still accrue at the loans' rates, so the junior ones go short of interest during the workout
    assert cut.wac_rate[k] == pytest.approx(full.wac_rate[k])
    short = lambda r: r.classes[r.classes["period"] == k].set_index("class")["interest_shortfall"]
    assert short(result)["G-RR"] > short(full_result)["G-RR"] + 100_000 and short(result)["A-5"] == 0.0
    # the principal loss is the one the severity fixes; the interest never advanced is lost on top of it
    assert cut.total_loss == pytest.approx(full.total_loss)
    assert result.classes["interest_paid"].sum() < full_result.classes["interest_paid"].sum() - 1_000_000
    _check_conservation(cut, result)


def test_interest_not_advanced_is_recovered_after_principal(deal_and_tape):
    deal, tape = deal_and_tape
    sold = lambda proceeds, terms=None: project_pool_credit(tape, deal.first_due, [LoanOutcome(loan_id=1, default_period=10, lag_months=30, severity_basis="gross", proceeds=proceeds)], terms)
    # a sale that covers the fee, the advances and all the principal, with money to spare: the withheld interest comes back
    rich = sold(125_000_000.0)
    assert rich.total_loss == 0.0 and rich.interest_not_advanced.sum() > 50_000
    assert rich.interest_available.sum() == pytest.approx(sold(125_000_000.0, full_advancing(deal)).interest_available.sum(), rel=1e-9)
    # a sale that falls short of the principal: none of it comes back, and less was advanced, so less principal is lost
    poor, poor_full = sold(60_000_000.0), sold(60_000_000.0, full_advancing(deal))
    assert poor.interest_available.sum() == pytest.approx(poor_full.interest_available.sum() - poor.interest_not_advanced.sum(), rel=1e-9)
    assert 40_000_000 < poor.total_loss < poor_full.total_loss


def test_gross_severity_deducts_fees_advances_and_advance_interest(deal_and_tape, base):
    deal, tape = deal_and_tape
    terms = full_advancing(deal)
    start, lag, severity = 10, 6, 0.25
    outcome = LoanOutcome(loan_id=1, default_period=start, lag_months=lag, severity=severity, severity_basis="gross")
    pool = project_pool_credit(tape, deal.first_due, [outcome], terms)

    advances = advance_interest = fees = 0.0
    for k in range(start, start + lag + 1):
        advance_interest += advances * terms.advance_rate / 12.0
        advances += base.net_interest_remitted[0, k]  # loan 1 is interest-only
        days = accrual_days(*base.due_months[k])
        fees += max(100_000_000.0 * terms.special_fee_rate * days / 360.0, terms.special_fee_min_monthly)
    proceeds = (1 - severity) * 100_000_000.0
    # the proceeds repay the liquidation fee, the advances with interest, and the special servicing fees the trust has borne
    expected_loss = 100_000_000.0 - (proceeds - 0.01 * proceeds - advances - advance_interest - fees)
    assert pool.total_loss == pytest.approx(expected_loss, rel=1e-9)
    assert pool.total_loss > severity * 100_000_000.0
    # those fees come back to the classes as interest in the month of the sale: that month's expenses are negative
    assert pool.expenses[start + lag] == pytest.approx(-(fees - max(100_000_000.0 * terms.special_fee_rate * days / 360.0, terms.special_fee_min_monthly)), rel=1e-9)
    assert pool.expenses.sum() == pytest.approx(0.0, abs=1e-6)
    assert float(pool.loans["advances_at_liquidation"].sum()) == pytest.approx(advances + advance_interest, rel=1e-9)


def test_a_loan_that_is_to_fail_or_be_extended_does_not_prepay_first(deal_and_tape):
    """At 100% CPY every loan repays on the first day it may. One the scenario has failing at maturity, or being extended, is not doing that."""
    deal, tape = deal_and_tape
    free = project_pool_credit(tape, deal.first_due, [], cpr=1.0, convention="CPY")
    failing = project_pool_credit(tape, deal.first_due, [LoanOutcome(loan_id=1, default_at_maturity=True, lag_months=12, severity=0.3)], cpr=1.0, convention="CPY")
    extended = project_pool_credit(tape, deal.first_due, [LoanOutcome(loan_id=1, extension_months=24)], cpr=1.0, convention="CPY")
    loan = failing.loans.set_index("loan_id").loc[1]
    assert loan["default_balance"] == pytest.approx(100_000_000.0) and loan["loss"] == pytest.approx(30_000_000.0)      # it reached its maturity, and defaulted
    assert free.loans["default_balance"].sum() == 0.0 and len(free.due_months) < len(failing.due_months) < len(extended.due_months) + 13
    maturity = int(tape.set_index("loan_id").loc[1, "rem_term"])
    assert extended.pool_end_balance[maturity + 22] == pytest.approx(100_000_000.0)             # still outstanding near the end of its extension


def test_unrecovered_advances_are_charged_to_the_rest_of_the_pool(deal_and_tape):
    deal, tape = deal_and_tape
    outcome = LoanOutcome(loan_id=1, default_period=10, lag_months=36, severity=1.0, severity_basis="gross")
    pool, result = run_scenario(deal, tape, [outcome], full_advancing(deal))
    # nothing is recovered, so with full advancing the loss is the whole balance plus three years of advances with interest
    assert pool.total_loss > 100_000_000.0 * 1.15
    # with appraisal reductions a worthless property stops the interest advances after four months
    stopped, _ = run_scenario(deal, tape, [outcome])
    assert 100_000_000.0 * 1.01 < stopped.total_loss < 100_000_000.0 * 1.04
    bond_loss = result.classes["realized_loss"].sum()
    assert bond_loss >= pool.total_loss - 1.0
    _check_conservation(pool, result)


def test_fractional_default_scales(deal_and_tape):
    deal, tape = deal_and_tape
    half = project_pool_credit(tape, deal.first_due, uniform_default(tape, 0.5, 0.3))
    full = project_pool_credit(tape, deal.first_due, uniform_default(tape, 1.0, 0.3))
    assert half.total_loss == pytest.approx(0.5 * full.total_loss, rel=1e-9)
    assert half.pool_begin_balance[0] == pytest.approx(POOL, abs=1.0)
    assert len(half.loans) == 104 and uniform_default(tape, 0.0, 0.3) == []
    with pytest.raises(ValueError):
        project_pool_credit(tape, deal.first_due, [LoanOutcome(1, fraction=0.7, severity=0.1, default_at_maturity=True)] * 2)


def test_extension_moves_the_balloon_without_loss(deal_and_tape, base):
    deal, tape = deal_and_tape
    pool, result = run_scenario(deal, tape, [LoanOutcome(loan_id=9, extension_months=12)])  # a five-year loan
    assert pool.total_loss == 0.0
    # the workout fee: 1% of the balloon and of a year's interest, paid ahead of the most junior class
    assert 0.01 * 41_000_000 < pool.expenses.sum() < 0.01 * 41_000_000 * 1.10
    original = base.principal.sum(axis=0)
    assert original[59] - pool.principal_available[59] == pytest.approx(41_000_000.0)
    assert pool.principal_available[71] - original[71] == pytest.approx(41_000_000.0)
    assert analytics.weighted_average_life(result, "A-2") > 4.94 + 0.5
    losses = result.classes.groupby("class")["realized_loss"].sum()
    assert losses.drop("K-RR").sum() == pytest.approx(0.0, abs=1e-3) and 0.0 < losses["K-RR"] < 800_000
    _check_conservation(pool, result)


def test_early_defaults_hurt_more_than_defaults_at_maturity(deal_and_tape):
    deal, tape = deal_and_tape
    _, late = run_scenario(deal, tape, uniform_default(tape, 0.2, 0.4))
    pool, early = run_scenario(deal, tape, uniform_default(tape, 0.2, 0.4, default_period=24))
    assert early.class_series("G-RR", "interest_paid").sum() < late.class_series("G-RR", "interest_paid").sum()
    _check_conservation(pool, early)


def test_refinance_test_gets_harsher_with_the_income_cut(deal_and_tape):
    deal, tape = deal_and_tape
    assert refinance_test(tape, 0.0, 0.07, 0.06) == []
    previous = -1.0
    for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
        pool = project_pool_credit(tape, deal.first_due, refinance_test(tape, cut, 0.09, 0.075))
        assert pool.total_loss >= previous
        previous = pool.total_loss
    assert previous > 0.10 * POOL


def test_expenses_beyond_collections_are_carried_forward(deal_and_tape):
    deal, _ = deal_and_tape
    result = run_waterfall(
        deal,
        [(2025, 5), (2025, 6)],
        interest_available=np.array([1_000_000.0, 6_000_000.0]),
        principal_available=np.zeros(2),
        wac_rate=np.full(2, 0.066),
        expenses=np.array([1_500_000.0, 0.0]),
    )
    periods = result.periods
    assert periods["expenses_paid"].tolist() == [1_000_000.0, 500_000.0]
    assert periods["unpaid_expenses"].tolist() == [500_000.0, 0.0]
    assert result.classes[result.classes["period"] == 0]["interest_paid"].sum() == 0.0


# ---- class comparison -----------------------------------------------------------

def test_quotes_resolve_consistently(deal_and_tape):
    deal, _ = deal_and_tape
    _, base_result = bnk47.run_base_case()
    curve = {1: 0.05, 2: 0.047, 3: 0.045, 5: 0.043, 7: 0.043, 10: 0.043, 20: 0.045, 30: 0.044}
    prices = rv.resolve_prices(base_result, {"A-5": {"spread_bp": 110}, "A-1": {"price": 100.0}, "X-A": {"yield": 0.06}}, curve)
    assert prices.loc["A-5", "base_yield"] == pytest.approx(0.043 + 0.011)
    assert analytics.bond_equivalent_yield(base_result, "A-5", prices.loc["A-5", "price"]) == pytest.approx(0.054, abs=1e-9)
    assert round(100 * prices.loc["A-1", "base_yield"], 3) == 5.499  # the prospectus yield at par
    assert rv.interpolate(curve, 4.0) == pytest.approx(0.044)
    with pytest.raises(ValueError):
        rv.resolve_prices(base_result, {"X-A": {"spread_bp": 100}}, None)
    with pytest.raises(ValueError):
        rv.resolve_prices(base_result, {"X-A": {}}, curve)


def test_scenario_table_and_yields(deal_and_tape):
    deal, tape = deal_and_tape
    scenarios = {"base": [], "stress": uniform_default(tape, 0.327, 0.5, lag_months=24)}
    classes, pools = rv.scenario_table(deal, tape, scenarios, {"A-5": 100.0, "K-RR": 45.0, "C": 100.0})
    table = classes.set_index(["scenario", "class"])
    assert pools.loc["base", "pool_loss_pct"] == 0.0
    assert pools.loc["stress", "loss_severity_pct"] == pytest.approx(50.0)
    assert table.loc[("stress", "A-5"), "loss_pct"] == 0.0
    assert table.loc[("stress", "C"), "loss_pct"] == pytest.approx(100.0)
    assert table.loc[("stress", "C"), "yield"] < 0 < table.loc[("base", "C"), "yield"]
    assert table.loc[("stress", "K-RR"), "yield"] < table.loc[("base", "K-RR"), "yield"]
    assert np.isnan(table.loc[("base", "B"), "yield"])  # no quote given


def test_breakevens_follow_credit_support(deal_and_tape):
    deal, tape = deal_and_tape
    severity = 0.30

    def builder(x):
        return uniform_default(tape, x, severity)

    plain = full_advancing(deal)
    first = rv.breakeven(deal, tape, "C", builder, 0.01, servicing=plain)
    wipe = rv.breakeven(deal, tape, "C", builder, 99.99, servicing=plain)
    # Class C has 9.603% credit support and is 1.647% thick; amortization before
    # maturity makes the loss per unit of default slightly less than the severity.
    assert 0.09603 / severity < first < 0.09603 / severity + 0.015
    assert 0.1125 / severity < wipe < 0.1125 / severity + 0.015
    assert rv.breakeven(deal, tape, "K-RR", builder, 0.01) < 0.001
    assert rv.breakeven(deal, tape, "A-5", builder, 0.01, servicing=plain) is None  # 30% severity cannot exceed 30% support
    # interest withheld under appraisal reductions is lost as well, so the class is reached sooner
    assert 0.5 * first < rv.breakeven(deal, tape, "C", builder, 0.01) < first


def test_spread_defaults_come_a_year_apart(deal_and_tape):
    deal, tape = deal_and_tape
    outcomes = spread_default(tape, 0.2, 0.4, first_period=40, years=4, lag_months=18, skip=(33,))
    assert len(outcomes) == 4 * 51 and sum(o.fraction for o in outcomes if o.loan_id == 1) == pytest.approx(0.2)
    assert sorted(o.default_period for o in outcomes if o.loan_id == 1) == [40, 52, 64, 76]
    pool = project_pool_credit(tape, deal.first_due, outcomes)
    together = project_pool_credit(tape, deal.first_due, uniform_default(tape, 0.2, 0.4, lag_months=18, default_period=40, skip=(33,)))
    assert pool.total_loss == pytest.approx(together.total_loss, rel=0.03)          # the same loans default; only the timing differs
    assert pool.defaulted_balance.max() < 0.75 * together.defaulted_balance.max()  # and less is in workout at any one time
