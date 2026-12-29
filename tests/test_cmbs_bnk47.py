"""Tie-outs of the CMBS model to BANK 2024-BNK47's prospectus and a trustee statement."""
import json

import numpy as np
import pandas as pd
import pytest

from cmbs import analytics, bnk47
from cmbs.annex import parse_prepay_provision, protected_payments
from cmbs.deal import load_deal
from cmbs.loans import project_pool, withholds_interest
from cmbs.waterfall import initial_state, run_waterfall

CPPS = (0, 25, 50, 75, 100)
OFFERED_PRINCIPAL = ["A-1", "A-2", "A-3", "A-SB", "A-5", "A-S", "B", "C"]


@pytest.fixture(scope="module")
def deal_and_tape():
    return bnk47.load()


@pytest.fixture(scope="module")
def runs():
    return {cpp: bnk47.run_base_case(cpr=cpp / 100.0) for cpp in CPPS}


@pytest.fixture(scope="module")
def targets():
    return {
        "summary": pd.read_csv(bnk47.EDGAR_DIR / "prospectus_certificate_summary.csv"),
        "decrement": pd.read_csv(bnk47.EDGAR_DIR / "prospectus_decrement_tables.csv"),
        "yields": pd.read_csv(bnk47.EDGAR_DIR / "prospectus_price_yield_tables.csv"),
    }


def _pct(text) -> float:
    return float(str(text).strip().rstrip("%"))


# ---- loan tape and loan engine -------------------------------------------------

def test_tape_matches_prospectus_pool(deal_and_tape):
    _, tape = deal_and_tape
    assert len(tape) == 52
    assert tape["cutoff_balance"].sum() == pytest.approx(1_081_999_009, abs=2)
    wac = (tape["rate"] * tape["cutoff_balance"]).sum() / tape["cutoff_balance"].sum()
    assert round(100 * wac, 4) == 6.6258
    assert (tape["accrual"] == "Actual/360").all()
    assert int((tape["amort_type"] == "Interest Only").sum() + tape["ard"].sum()) == 27


def test_prepay_provision_parsing():
    assert parse_prepay_provision("L(24),D(90),O(6)") == [("L", 24), ("D", 90), ("O", 6)]
    assert protected_payments("L(24),D(90),O(6)") == 114
    assert protected_payments("YM1(113),1%(3),O(4)", "CPP") == 116
    assert protected_payments("YM1(113),1%(3),O(4)", "CPY") == 113
    assert protected_payments("L(26),DorYM1(89),O(5)", "CPR") == 0


def test_interest_reserve_months():
    assert withholds_interest(2025, 1) and withholds_interest(2025, 2)
    assert not withholds_interest(2028, 1) and withholds_interest(2028, 2)
    assert not withholds_interest(2025, 3)


def test_balloon_balances_match_annex(deal_and_tape, runs):
    _, tape = deal_and_tape
    pool, _ = runs[0]
    balloons = np.array([pool.scheduled_principal[i, term - 1] for i, term in enumerate(tape["rem_term"])])
    assert np.abs(balloons - tape["maturity_balance"].to_numpy()).max() < 2.0


def test_initial_wac_rate(runs):
    pool, _ = runs[0]
    assert round(100 * pool.wac_rate()[0], 4) == 6.6063
    # a 31-day accrual month pays 31/30 of the net rate
    assert pool.wac_rate()[1] == pytest.approx(pool.wac_rate()[0] * 31 / 30, rel=2e-5)


def test_interest_reserve_conserves_interest(runs):
    pool, _ = runs[0]
    assert pool.net_interest_remitted.sum() == pytest.approx(pool.net_interest.sum(), abs=0.01)


# ---- waterfall against the prospectus tables -----------------------------------

@pytest.mark.parametrize("cpp", CPPS)
def test_weighted_average_lives(runs, targets, cpp):
    table = targets["decrement"]
    rows = table[table["distribution_date"].str.startswith("Weighted Average Life")]
    _, result = runs[cpp]
    for row in rows.itertuples():
        expected = float(getattr(row, f"cpp_{cpp}"))
        model = analytics.weighted_average_life(result, getattr(row, "_1"))
        assert abs(model - expected) <= 0.00501, (getattr(row, "_1"), cpp, model, expected)


@pytest.mark.parametrize("cpp", CPPS)
def test_decrement_tables(runs, targets, cpp):
    table = targets["decrement"]
    rows = table[table["distribution_date"].str.startswith("June")]
    _, result = runs[cpp]
    checked = 0
    for row in rows.itertuples():
        year = int(row.distribution_date.split()[1])
        outstanding = analytics.percent_outstanding(result, getattr(row, "_1"), month=6)
        assert round(outstanding.get(year, 0.0)) == _pct(getattr(row, f"cpp_{cpp}")), (getattr(row, "_1"), year, cpp)
        checked += 1
    assert checked == 67


@pytest.mark.parametrize("cpp", CPPS)
def test_yield_tables(runs, targets, cpp):
    _, result = runs[cpp]
    worst = 0.0
    for row in targets["yields"].itertuples():
        expected = _pct(getattr(row, f"yield_cpp_{cpp}"))
        model = 100 * analytics.bond_equivalent_yield(result, getattr(row, "_1"), _pct(row.assumed_price_pct))
        worst = max(worst, abs(model - expected))
    assert worst < 0.002, worst


def test_price_and_yield_are_inverse(runs):
    _, result = runs[0]
    y = analytics.bond_equivalent_yield(result, "A-5", 101.5)
    assert analytics.price_from_yield(result, "A-5", y) == pytest.approx(101.5, abs=1e-6)


def test_principal_windows_and_initial_rates(runs, targets):
    _, result = runs[0]
    summary = targets["summary"]
    for row in summary[summary["class"].isin(OFFERED_PRINCIPAL)].itertuples():
        first, last = analytics.principal_window(result, getattr(row, "_2"))
        assert f"{first} – {last}" == row.expected_principal_window, getattr(row, "_2")
    for row in summary.dropna(subset=["initial_balance_or_notional"]).itertuples():
        model = 100 * result.class_series(getattr(row, "_2"), "rate")[0]
        assert abs(model - _pct(row.approx_initial_pass_through_rate)) < 0.0001, getattr(row, "_2")


@pytest.mark.parametrize("cpp", (0, 100))
def test_asb_follows_planned_balance(deal_and_tape, runs, cpp):
    deal, _ = deal_and_tape
    _, result = runs[cpp]
    rows = result.classes[result.classes["class"] == "A-SB"]
    planned = np.array([deal.planned_balance_for(int(y), int(m)) for y, m in zip(rows["year"], rows["month"])])
    assert np.abs(rows["end_balance"].to_numpy() - planned).max() < 0.01


@pytest.mark.parametrize("cpp", CPPS)
def test_cash_and_balance_conservation(runs, cpp):
    pool, result = runs[cpp]
    classes, periods = result.classes, result.periods
    paid = classes.groupby("period")[["interest_paid", "principal_paid", "loss_reimbursed"]].sum().sum(axis=1)
    funds = periods["interest_available"] + periods["principal_available"] - periods["expenses_paid"]
    assert np.abs(paid.to_numpy() + periods["residual"].to_numpy() - funds.to_numpy()).max() < 0.01
    principal = classes[~classes["class"].isin(["X-A", "X-B"])]
    bonds = principal.groupby("period")["end_balance"].sum().to_numpy()
    assert np.abs(bonds - pool.end_balance.sum(axis=0)).max() < 0.01
    assert classes["realized_loss"].abs().max() < 1e-4
    assert classes["interest_shortfall"].abs().max() < 0.01


# ---- waterfall against an actual distribution ----------------------------------

def test_replay_of_november_2026_statement():
    replay = bnk47.replay_statement()
    assert (replay["rate_model_pct"] - replay["rate_statement_pct"]).abs().max() < 2e-6
    assert (replay["principal_model"] - replay["principal_statement"]).abs().max() < 0.005
    assert (replay["end_balance_model"] - replay["end_balance_statement"]).abs().max() < 0.005
    assert (replay["interest_model"] - replay["interest_statement"]).abs().max() < 0.25
    assert (replay["shortfall_model"] - replay["shortfall_statement"]).abs().max() < 0.25
    # the junior class alone absorbs the month's trust expenses
    short = replay["shortfall_model"]
    assert short.drop("K-RR").abs().max() == 0.0 and short["K-RR"] > 86_000


# ---- loss and shortfall mechanics (synthetic) ----------------------------------

def _one_period(deal, pool_end, interest, principal=0.0, expenses=0.0, state=None, periods=1):
    balance = sum(c.balance for c in deal.classes.values() if c.kind == "principal")
    return run_waterfall(
        deal,
        [(2025, 5 + i) for i in range(periods)],
        interest_available=np.full(periods, interest),
        principal_available=np.full(periods, principal),
        wac_rate=np.full(periods, 0.066),
        pool_end_balance=np.full(periods, balance - principal if pool_end is None else pool_end),
        expenses=np.full(periods, expenses),
        state=state,
    )


def test_losses_are_written_down_from_the_bottom(deal_and_tape):
    deal, _ = deal_and_tape
    total = sum(c.balance for c in deal.classes.values() if c.kind == "principal")
    loss = 40_000_000.0  # more than K-RR (32.46M), so J-RR takes the rest
    result = _one_period(deal, total - loss, interest=6_000_000.0)
    losses = result.classes.set_index("class")["realized_loss"]
    assert losses["K-RR"] == pytest.approx(32_460_008.0)
    assert losses["J-RR"] == pytest.approx(loss - 32_460_008.0)
    assert losses.drop(["K-RR", "J-RR"]).abs().max() == 0.0
    ends = result.classes.set_index("class")["end_balance"]
    assert ends["K-RR"] == 0.0 and ends["X-A"] == 757_399_000.0


def test_losses_beyond_the_subordinates_hit_seniors_pro_rata(deal_and_tape):
    deal, _ = deal_and_tape
    seniors = sum(deal.classes[c].balance for c in deal.senior_principal)
    result = _one_period(deal, seniors * 0.9, interest=6_000_000.0)
    rows = result.classes.set_index("class")
    for name in deal.senior_principal:
        assert rows.loc[name, "end_balance"] == pytest.approx(0.9 * deal.classes[name].balance)
    assert rows.loc[list(deal.subordinate), "end_balance"].abs().max() == 0.0
    assert rows.loc["X-A", "end_balance"] == pytest.approx(0.9 * seniors)


def test_shortfall_carries_with_interest_and_is_repaid(deal_and_tape):
    deal, _ = deal_and_tape
    full = _one_period(deal, None, interest=1e9).classes.set_index("class")["interest_entitled"]
    need = full.sum()
    # month 1 is short by 100,000; month 2 has more than enough
    result = run_waterfall(
        deal,
        [(2025, 5), (2025, 6)],
        interest_available=np.array([need - 100_000.0, need + 500_000.0]),
        principal_available=np.zeros(2),
        wac_rate=np.full(2, 0.066),
    )
    k = result.classes[result.classes["class"] == "K-RR"]
    assert k["interest_shortfall"].iloc[0] == pytest.approx(100_000.0)
    others = result.classes[(result.classes["class"] != "K-RR") & (result.classes["period"] == 0)]
    assert others["interest_shortfall"].abs().max() < 1e-6
    repaid = k["interest_paid"].iloc[1] - k["accrued_interest"].iloc[1]
    assert repaid == pytest.approx(100_000.0 * (1 + 0.066 / 12))
    assert k["interest_shortfall"].iloc[1] == pytest.approx(0.0, abs=1e-6)


def test_loss_reimbursement_follows_class_interest_and_principal(deal_and_tape):
    deal, _ = deal_and_tape
    total = sum(c.balance for c in deal.classes.values() if c.kind == "principal")
    state = initial_state(deal)
    state["K-RR"].balance -= 1_000_000.0
    state["K-RR"].unreimbursed_loss = 1_000_000.0
    result = _one_period(deal, total - 1_000_000.0, interest=1e9, state=state)
    k = result.classes.set_index("class").loc["K-RR"]
    assert k["loss_reimbursed"] == pytest.approx(1_000_000.0 * (1 + 0.066 / 12))
    assert k["end_balance"] == pytest.approx(32_460_008.0 - 1_000_000.0)


def test_unverified_structures_are_rejected(tmp_path):
    raw = json.loads(bnk47.DEAL_FILE.read_text())
    raw["exchangeable_classes"] = ["A-S", "B", "C"]
    path = tmp_path / "deal.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(NotImplementedError):
        load_deal(path)


def test_non_actual_360_loans_are_rejected(deal_and_tape):
    deal, tape = deal_and_tape
    changed = tape.copy()
    changed.loc[0, "accrual"] = "30/360"
    with pytest.raises(NotImplementedError):
        project_pool(changed, deal.first_due)
