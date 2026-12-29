"""A deal as it stands at a trustee report, projected forward and valued as of a settlement date.

Two public files give the position: the month's loan-level file (SEC Form ABS-EE) for each loan's balance, terms,
payment status and latest property financials, and the trustee statement (Form 10-D) for each class's balance and
unpaid interest and for the workout figures of loans in default.

The loan engine starts at the first due date after the report, on the loans as they then stand. A loan already in
default carries in its advances, the interest already withheld, the appraisal reduction in force and the fees the
trust has borne, and is given the outcome its servicer's reports point to. The waterfall starts from the statement's
balances, and a buyer settling later is shown only the distributions still to come.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import absee, analytics, library
from .credit import CreditCashflows, LoanOutcome, ServicingTerms, project_pool_credit
from .deal import DealSpec
from .loans import add_months
from .waterfall import ClassState, WaterfallResult, initial_state, run_waterfall

STALE_MONTHS = 18          # property financials older than this are not used
APPRAISAL_HAIRCUT = 0.10   # a specially serviced property is assumed to sell this far below its latest appraisal
MONTHS_TO_RESOLVE = 12     # and to be resolved this long after the latest report
STATUS = absee.STATUS
IN_DEFAULT = ("3", "5")
RATES_FILE = library.SAMPLES / "rates_direct" / "ust_par_yield_curve_2026.csv"
MARKS = "fund_holdings_2026q3.csv"


@dataclass
class Position:
    key: str
    deal: DealSpec
    tape: pd.DataFrame                # the loans as they stand; period 0 is the first due date after the report
    start: tuple[int, int]            # (year, month) of that due date
    loans: pd.DataFrame               # one row per loan as it stands, indexed by loan_id
    state: dict[str, ClassState]      # each class after the reported distribution
    classes: pd.DataFrame             # the statement's class table for the month
    report_month: tuple[int, int]
    known: list[LoanOutcome]          # outcomes of the loans already in default

    @property
    def pool_balance(self) -> float:
        return float(self.loans["balance"].sum())

    @property
    def settled(self) -> tuple[int, ...]:
        """Loans no scenario touches: those already in default, and those whose collateral has been swapped for Treasuries."""
        return tuple(o.loan_id for o in self.known) + tuple(int(i) for i in self.loans.index[self.loans["defeased"]])


# ---------------------------------------------------------------------------------------------------------------
# the loans today

def surveillance(by_loan: pd.DataFrame, tape: pd.DataFrame, workout: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each loan today against underwriting: balance, payment status, income, coverage, occupancy and value.

    by_loan: the month's loan-level file, one row per loan (cmbs.absee.loans). tape: the same loans as the engine
    takes them. workout: the statement's loan table for the month, for appraisal reductions and interest withheld."""
    raw = by_loan.loc[tape["loan_id"]]
    terms = tape.set_index("loan_id")
    out = pd.DataFrame(index=terms.index)
    out["name"] = terms["name"]
    out["property_type"] = terms["property_type"]
    out["cooperative"] = raw["prop_propertyTypeCode"].eq("CH")
    out["defeased"] = terms["defeased"]
    out["balance"] = raw["reportPeriodEndScheduledLoanBalanceAmount"]
    out["share_pct"] = 100.0 * out["balance"] / out["balance"].sum()
    out["maturity"] = pd.to_datetime(terms["maturity_date"])
    out["modified"] = raw["modifiedIndicator"].astype(str).str.lower().eq("true") if "modifiedIndicator" in raw else False
    code = raw["paymentStatusLoanCode"].astype(str).str.replace(".0", "", regex=False)
    out["status_code"] = code
    out["status"] = code.map(STATUS).fillna("Code " + code)
    transferred, returned = raw["mostRecentSpecialServicerTransferDate"], raw.get("mostRecentMasterServicerReturnDate", pd.Series(pd.NaT, index=raw.index))
    out["special_servicing_since"] = transferred.where(returned.isna() | (returned < transferred))
    out["returned_from_special_servicing"] = returned.where(returned >= transferred)
    out["paid_through"] = raw["paidThroughDate"]
    advances = [c for c in ("totalPrincipalInterestAdvancedOutstandingAmount", "totalTaxesInsuranceAdvancesOutstandingAmount", "otherExpensesAdvancedOutstandingAmount") if c in raw]
    out["advances_outstanding"] = raw[advances].fillna(0.0).sum(axis=1)

    # Income: the file gives net cash flow for a stated period, often part of a year. It is annualised and set
    # against the underwritten figure. Cooperative housing, defeased loans and stale or missing statements are left out.
    report_end = raw["reportingPeriodEndDate"].max()
    start, end = raw["prop_mostRecentFinancialsStartDate"], raw["prop_mostRecentFinancialsEndDate"]
    months = (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month) + 1
    recent = end >= report_end - pd.DateOffset(months=STALE_MONTHS)
    usable = recent & (months >= 3) & ~out["cooperative"] & ~out["defeased"] & (raw["prop_netCashFlowFlowSecuritizationAmount"] > 0)
    out["financials_end"] = end.where(usable)
    out["financials_months"] = months.where(usable)
    out["ncf_underwritten"] = raw["prop_netCashFlowFlowSecuritizationAmount"]
    out["ncf_now"] = (raw["prop_mostRecentNetCashFlowAmount"] * 12.0 / months).where(usable)
    out["income_ratio"] = out["ncf_now"] / out["ncf_underwritten"]
    out["dscr_underwritten"] = raw["prop_debtServiceCoverageNetCashFlowSecuritizationPercentage"]
    out["dscr_now"] = raw["prop_mostRecentDebtServiceCoverageNetCashFlowpercentage"].where(usable)
    percent = lambda s: s.where(s <= 1.5, s / 100.0)       # some rows give occupancy as 95, others as 0.95
    out["occupancy_underwritten"] = percent(raw["prop_physicalOccupancySecuritizationPercentage"])
    out["occupancy_now"] = percent(raw["prop_mostRecentPhysicalOccupancyPercentage"]).where(usable)
    out["value_underwritten"] = raw["prop_valuationSecuritizationAmount"]
    new_value = raw["prop_mostRecentValuationDate"] > raw["prop_valuationSecuritizationDate"] + pd.DateOffset(months=6)
    out["value_now"] = raw["prop_mostRecentValuationAmount"].where(new_value)
    out["value_now_date"] = raw["prop_mostRecentValuationDate"].where(new_value)
    out["trust_share"] = terms["trust_share"]
    out["report_end"] = report_end
    for column in ("appraisal_reduction_amount", "cumulative_aser"):
        out[column] = 0.0 if workout is None else workout[column].groupby(workout.index.str.extract(r"^(\d+)")[0].astype(int).to_numpy()).sum().reindex(out.index).fillna(0.0)
    return out


def current_income_tape(tape: pd.DataFrame, loans: pd.DataFrame) -> pd.DataFrame:
    """The loan tape with each loan's cash flow restated to its latest reported level, where one is reported."""
    ratio = loans["income_ratio"].reindex(tape["loan_id"]).fillna(1.0).to_numpy()
    out = tape.copy()
    for column in ("uw_ncf", "uw_ncf_dscr", "uw_ncf_debt_yield"):
        out[column] = out[column] * ratio
    return out


def known_outcomes(loans: pd.DataFrame, fees_borne: pd.Series | None = None) -> list[LoanOutcome]:
    """Outcomes for loans already in default: sold a year after the report at the latest appraisal less a haircut, with
    what the trustee reports for the workout so far carried in."""
    outcomes = []
    for loan_id, row in loans[loans["status_code"].isin(IN_DEFAULT)].iterrows():
        scaled = row["value_underwritten"] * min(row["income_ratio"] if row["income_ratio"] == row["income_ratio"] else 1.0, 1.0)
        value = row["value_now"] if row["value_now"] == row["value_now"] else scaled
        reduction = float(row["appraisal_reduction_amount"])
        outcomes.append(LoanOutcome(loan_id=int(loan_id), default_period=0, lag_months=MONTHS_TO_RESOLVE - 1, severity_basis="gross",
                                    proceeds=float(value * (1.0 - APPRAISAL_HAIRCUT) * row["trust_share"]), advances=float(row["advances_outstanding"]),
                                    interest_withheld=float(row["cumulative_aser"]), appraisal_reduction=reduction if reduction > 0.0 else None,
                                    fees_charged=0.0 if fees_borne is None else max(float(fees_borne.get(loan_id, 0.0)), 0.0)))
    return outcomes


def closing_state(deal: DealSpec, classes: pd.DataFrame) -> dict[str, ClassState]:
    """Each class after the month's distribution. A subordinate class is paid no principal while a class ahead of it is
    outstanding, so if it stands below its original balance it has lost the difference."""
    state = initial_state(deal)
    ordered = list(deal.principal_classes)
    for name, spec in deal.classes.items():
        row = classes.loc[name]
        state[name].unpaid_interest = float(row["cumulative_interest_shortfalls"])
        if spec.kind == "principal":
            state[name].balance = float(row["ending_balance"])
            ahead = any(float(classes.loc[c, "ending_balance"]) > 0.0 for c in ordered[:ordered.index(name)])
            if name in deal.subordinate and ahead:
                state[name].unreimbursed_loss = max(0.0, spec.balance - state[name].balance)
    return state


class Unreconciled(ValueError):
    """A month's loan-level file does not add up to the certificates the trustee reports for the month."""


def _month_loans(key: str, month: str, certificates: float, retained_share: float) -> pd.DataFrame:
    """The month's loan-level file, one row per loan, checked against the certificates.

    A filing can carry notes that are not the trust's (BANK 2024-BNK47's of July 2026 repeats nine from elsewhere):
    if the file does not add up, notes that were not in the offering file are dropped and it is checked again."""
    files = library.files(key)
    path = files.path(f"loans_{month}.xml")
    if not path.exists():
        raise FileNotFoundError(f"no loan-level file for {month} on file for {key}: run_cmbs_history.py {key} --loan-files {month}")
    assets = absee.read(path)
    adds_up = lambda frame: abs(certificates - (1.0 - retained_share) * frame["reportPeriodEndScheduledLoanBalanceAmount"].sum()) <= 5.0
    by_loan = absee.loans(assets)
    if not adds_up(by_loan):
        offering = absee.read(files.path(files.offering_loans))
        ours = set(zip(offering.loc[offering["is_note"], "assetNumber"], offering.loc[offering["is_note"], "originalLoanAmount"].round(2)))
        known = pd.Series([note and (number, round(amount, 2)) in ours for note, number, amount in zip(assets["is_note"], assets["assetNumber"], assets["originalLoanAmount"])],
                          index=assets.index)
        has_known = known.groupby(assets["assetNumber"]).transform("any")          # an asset number with a note of ours: its other notes are strangers
        by_loan = absee.loans(assets[~(assets["is_note"] & has_known & ~known)])
        if not adds_up(by_loan):
            raise Unreconciled(f"{key} {month}: loans of {by_loan['reportPeriodEndScheduledLoanBalanceAmount'].sum():,.2f} do not match certificates of {certificates:,.2f}")
    return by_loan


@lru_cache(maxsize=None)
def _position(key: str, month: str) -> Position:
    deal, at_cutoff = library.load(key)
    year, mon = int(month[:4]), int(month[5:7])
    start = add_months(year, mon, 1)
    classes_all, _, loans_all = library.history(key)
    classes = classes_all[classes_all["month"] == month].set_index("class")
    if classes.empty:
        raise ValueError(f"no trustee statement for {month} in the history on file for {key}")
    state = closing_state(deal, classes)
    by_loan = _month_loans(key, month, sum(state[c].balance for c in deal.principal_classes), deal.retained_share)
    tape = absee.tape(by_loan, start, "report")
    # what the offering documents say of each loan and no monthly file repeats
    static = at_cutoff.set_index("loan_id")
    tape["trust_share"] = static["trust_share"].reindex(tape["loan_id"]).fillna(1.0).to_numpy()
    workout = loans_all[loans_all["month"] == month].set_index("pros_id")
    loans = surveillance(by_loan, tape, workout)
    return Position(key=key, deal=deal, tape=tape, start=start, loans=loans, state=state, classes=classes, report_month=(year, mon),
                    known=known_outcomes(loans, library.fees_borne(key, month)))


def load_position(key: str, month: str | None = None) -> Position:
    """The deal after the distribution of `month` ("YYYY-MM"); the latest on file if none is given."""
    if month is None:
        month = max(library.history(key)[0]["month"])
    return _position(key, month)


def position_on(key: str, when: date, back: int = 3) -> Position:
    """The deal at the latest report on or before a date for which the loan-level file is sound. A month whose file is
    missing or does not add up is passed over (the trust's filing for it may be cut short); up to `back` months."""
    last = None
    for step in range(back + 1):
        year, month = add_months(when.year, when.month, -step)
        try:
            return _position(key, f"{year:04d}-{month:02d}")
        except (Unreconciled, FileNotFoundError) as error:
            last = error
    raise last


# ---------------------------------------------------------------------------------------------------------------
# forward from today

def view_from(result: WaterfallResult, start: int, settlement: date) -> WaterfallResult:
    """The same projection as a buyer settling on `settlement` sees it: earlier distributions dropped, each class's
    balance restated to what is outstanding, and interest accruing from the start of the month before the next one."""
    classes = result.classes[result.classes["period"] >= start].copy()
    periods = result.periods[result.periods["period"] >= start].copy()
    first = classes[classes["period"] == start].set_index("class")
    year, month = int(first["year"].iloc[0]), int(first["month"].iloc[0])
    accrual = date(year - 1, 12, 1) if month == 1 else date(year, month - 1, 1)
    deal = result.deal
    now = replace(deal, classes={name: replace(spec, balance=float(first.loc[name, "begin_balance"])) for name, spec in deal.classes.items()},
                  settlement=settlement.isoformat(), accrual_start=accrual.isoformat())
    return WaterfallResult(deal=now, periods=periods, classes=classes)


def first_unpaid(result: WaterfallResult, settlement: date) -> int:
    """Period of the first distribution a buyer settling on `settlement` receives."""
    day = result.deal.assumed_distribution_day
    for row in result.periods.itertuples():
        if date(int(row.year), int(row.month), day) > settlement:
            return int(row.period)
    raise ValueError("no distribution falls after the settlement date")


def project(position: Position, outcomes: list[LoanOutcome] | None = None, settlement: date | None = None, tape: pd.DataFrame | None = None,
            cpr: float = 0.0, convention: str = "CPP", as_quoted: bool = False) -> tuple[CreditCashflows, WaterfallResult]:
    """Run the pool and the waterfall forward from the report. With `settlement`, the result is the buyer's view.

    as_quoted: every loan pays as scheduled and repays at maturity, those in default included. Nobody expects that of a
    loan in foreclosure; it is the convention prices and spreads are quoted on, and is used only to read a price as a
    spread and back."""
    deal = position.deal
    skip = set(position.settled)
    every = [] if as_quoted else [o for o in (outcomes or []) if o.loan_id not in skip] + position.known
    pool = project_pool_credit(position.tape if tape is None else tape, position.start, every, ServicingTerms.from_deal(deal), cpr=cpr, convention=convention)
    result = run_waterfall(deal, pool.due_months, interest_available=pool.interest_available, principal_available=pool.principal_available,
                           wac_rate=pool.wac_rate, pool_end_balance=pool.pool_end_balance, expenses=pool.expenses, state=position.state)
    if settlement is not None:
        result = view_from(result, first_unpaid(result, settlement), settlement)
    return pool, result


def losses_from_today(position: Position, pool: CreditCashflows) -> float:
    """Principal the trust loses from the latest report on, as a share of today's pool balance."""
    return float(pool.loans["loss"].sum()) / position.pool_balance


# ---------------------------------------------------------------------------------------------------------------
# prices

def treasury_curve(as_of: date, path: str | Path = RATES_FILE) -> tuple[dict[float, float], date]:
    """Treasury par yields (as fractions) by maturity in years, bills included, on or just before a date, from the
    Treasury's daily file, and the date used."""
    curve = pd.read_csv(path)
    curve["Date"] = pd.to_datetime(curve["Date"], format="%m/%d/%Y")
    curve = curve[curve["Date"] <= pd.Timestamp(as_of)].sort_values("Date")
    if curve.empty:
        raise ValueError(f"no Treasury curve on or before {as_of}")
    row = curve.iloc[-1]
    out = {}
    for column in curve.columns:
        number, _, unit = column.partition(" ")
        if unit in ("Yr", "Mo", "Month") and row[column] == row[column]:
            out[float(number) if unit == "Yr" else float(number) / 12.0] = float(row[column]) / 100.0
    return out, row["Date"].date()


def interpolate(curve: dict[float, float], years: float) -> float:
    tenors = sorted(curve)
    return float(np.interp(years, tenors, [curve[t] for t in tenors]))


def fund_marks(key: str) -> pd.DataFrame:
    """The latest month-end price registered funds reported for each class: the median across funds, and how many."""
    holdings = pd.read_csv(library.files(key).path(MARKS), parse_dates=["report_date"])
    holdings["month"] = holdings["report_date"].dt.strftime("%Y-%m")
    latest = holdings[holdings["month"] == holdings.groupby("class")["month"].transform("max")]
    out = latest.groupby("class").agg(price=("price", "median"), low=("price", "min"), high=("price", "max"), funds=("price", "size"),
                                      distinct_prices=("price", lambda s: s.round(3).nunique()), face_held=("balance", "sum"), as_of=("report_date", "max"))
    return out


def spreads_at_marks(key: str, marks: pd.DataFrame) -> pd.DataFrame:
    """Turn each fund price into a yield and a spread over Treasuries on its own date.

    The cash flows are the quoting convention's: the deal as it stood at the latest report before the price, every
    loan paying as scheduled (interest-only classes at the prepayment speed they are quoted at)."""
    rows = []
    for name, mark in marks.iterrows():
        when = mark["as_of"].date()
        position = position_on(key, when)
        spec = position.deal.classes[name]
        speed = position.deal.io_pricing if spec.kind == "notional" else {"cpr": 0.0, "convention": "CPP"}
        _, view = project(position, settlement=when, cpr=speed["cpr"], convention=speed["convention"], as_quoted=True)
        curve, _ = treasury_curve(when)
        tenor = analytics.pricing_tenor(view, name)
        yield_ = analytics.bond_equivalent_yield(view, name, float(mark["price"]))
        benchmark = interpolate(curve, tenor)
        row = {"class": name, "mark_date": when, "mark_price": float(mark["price"]), "funds": int(mark["funds"]), "distinct_prices": int(mark["distinct_prices"]),
               "face_held": float(mark["face_held"]), "tenor_at_mark": tenor, "yield_at_mark": yield_, "treasury_at_mark": benchmark, "spread_bp": 1e4 * (yield_ - benchmark)}
        if spec.kind == "notional":
            _, slow = project(position, settlement=when, as_quoted=True)          # the same price if no loan repays before its maturity
            row["yield_at_mark_no_prepayment"] = analytics.bond_equivalent_yield(slow, name, float(mark["price"]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("class")
