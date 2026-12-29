"""Loan-level cash flow projection for a fixed-rate conduit pool (no credit events yet).

Period k is the k-th monthly due date after the cut-off date. Interest for a
due date accrues over the preceding one-month period, which for Actual/360
loans has as many days as the calendar month before the due month, whichever
day of the month the loan is actually due on.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass

import numpy as np
import pandas as pd


def add_months(year: int, month: int, k: int) -> tuple[int, int]:
    index = year * 12 + (month - 1) + k
    return index // 12, index % 12 + 1


def accrual_days(due_year: int, due_month: int) -> int:
    """Days in the one-month period ending on a due date in the given month."""
    year, month = add_months(due_year, due_month, -1)
    return calendar.monthrange(year, month)[1]


def withholds_interest(due_year: int, due_month: int) -> bool:
    """Whether one day of net interest goes into the interest reserve this month.

    Actual/360 loans have a day withheld from the February remittance and, in
    years that are not leap years, the January remittance. Everything withheld
    is released in March, so the three remittances together carry what three
    30-day months would.
    """
    return due_month == 2 or (due_month == 1 and not calendar.isleap(due_year))


@dataclass
class PoolCashflows:
    """Arrays are [n_loans, n_periods] unless noted."""

    loan_ids: np.ndarray            # [n_loans]
    due_months: list[tuple[int, int]]  # [n_periods] (year, month) of each due date
    begin_balance: np.ndarray
    gross_interest: np.ndarray
    admin_fee: np.ndarray
    net_interest: np.ndarray        # gross interest less admin fees, before interest reserve
    net_interest_remitted: np.ndarray  # after interest reserve deposits/withdrawals
    scheduled_principal: np.ndarray    # amortization plus balloon/ARD payoffs
    prepayment: np.ndarray
    end_balance: np.ndarray

    @property
    def n_periods(self) -> int:
        return len(self.due_months)

    @property
    def principal(self) -> np.ndarray:
        return self.scheduled_principal + self.prepayment

    def wac_rate(self) -> np.ndarray:
        """30/360-equivalent weighted average net mortgage rate per period.

        Weighted by balances at the start of the period; computed as twelve
        times the remitted net interest over the beginning pool balance, which
        restates Actual/360 interest and the interest reserve to 30/360.
        """
        balance = self.begin_balance.sum(axis=0)
        interest = self.net_interest_remitted.sum(axis=0)
        return np.divide(12.0 * interest, balance, out=np.zeros_like(interest), where=balance > 0)

    def pool_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "due_year": [y for y, _ in self.due_months],
                "due_month": [m for _, m in self.due_months],
                "begin_balance": self.begin_balance.sum(axis=0),
                "gross_interest": self.gross_interest.sum(axis=0),
                "admin_fee": self.admin_fee.sum(axis=0),
                "net_interest_remitted": self.net_interest_remitted.sum(axis=0),
                "scheduled_principal": self.scheduled_principal.sum(axis=0),
                "prepayment": self.prepayment.sum(axis=0),
                "end_balance": self.end_balance.sum(axis=0),
                "wac_rate": self.wac_rate(),
            }
        )


def project_pool(
    tape: pd.DataFrame,
    first_due: tuple[int, int],
    cpr: float = 0.0,
    convention: str = "CPP",
    prepay_on_first_open_date: bool = True,
) -> PoolCashflows:
    """Project every loan from the cut-off date to its maturity or ARD.

    tape: output of cmbs.annex.build_loan_tape (balances as of the cut-off date).
    first_due: (year, month) of the first due date after the cut-off date.
    cpr: annual voluntary prepayment rate applied once a loan is past its
        protected period under `convention` (CPP, CPY or CPR).
    prepay_on_first_open_date: if True the first prepayment falls on the due
        date of the first unprotected payment; if False, one month later.

    Assumes no delinquencies, defaults, modifications or extensions, and that
    an ARD loan repays in full on its anticipated repayment date.
    """
    unsupported = tape.loc[tape["accrual"] != "Actual/360", "loan_id"].tolist()
    if unsupported:
        raise NotImplementedError(f"only Actual/360 loans are supported; loans {unsupported} differ")
    if not 0.0 <= cpr <= 1.0:
        raise ValueError("cpr must be between 0 and 1")

    n_loans = len(tape)
    n_periods = int(tape["rem_term"].max())
    due_months = [add_months(first_due[0], first_due[1], k) for k in range(n_periods)]
    days = np.array([accrual_days(y, m) for y, m in due_months], dtype=float)

    rate = tape["rate"].to_numpy(float)
    fee_rate = tape["admin_fee_rate"].to_numpy(float)
    rem_term = tape["rem_term"].to_numpy(int)
    rem_io = tape["rem_io_months"].to_numpy(int)
    payment = tape["monthly_pi"].fillna(0.0).to_numpy(float)
    amortizing = tape["rem_amort"].to_numpy(int) > 0
    if (amortizing & (payment <= 0)).any():
        raise ValueError("amortizing loan without a P&I payment in the tape")

    # Payments already made count toward the protected period.
    protected = tape[f"protected_payments_{convention.lower()}"].to_numpy(int) if convention != "CPR" else np.zeros(n_loans, int)
    first_prepay_period = protected - tape["seasoning"].to_numpy(int) + (0 if prepay_on_first_open_date else 1)
    defeased = tape["defeased"].fillna(False).to_numpy(bool) if "defeased" in tape else np.zeros(n_loans, bool)   # a defeased loan pays to maturity
    smm = 1.0 - (1.0 - cpr) ** (1.0 / 12.0)

    shape = (n_loans, n_periods)
    begin = np.zeros(shape)
    gross = np.zeros(shape)
    fee = np.zeros(shape)
    net_remitted = np.zeros(shape)
    sched = np.zeros(shape)
    prepay = np.zeros(shape)
    end = np.zeros(shape)

    balance = tape["cutoff_balance"].to_numpy(float).copy()
    reserve = np.zeros(n_loans)  # interest reserve held per loan
    for k in range(n_periods):
        payment_number = k + 1  # counted from the cut-off date
        begin[:, k] = balance
        gross[:, k] = balance * rate * days[k] / 360.0
        fee[:, k] = balance * fee_rate * days[k] / 360.0

        # Interest reserve: amounts are withheld on the balance at the start of
        # the period and released in March whatever the loan's balance is by
        # then, so a loan that pays off in January or February still gets its
        # withheld days passed through.
        year, month = due_months[k]
        net = gross[:, k] - fee[:, k]
        withheld = balance * (rate - fee_rate) / 360.0 if withholds_interest(year, month) else 0.0
        released = reserve.copy() if month == 3 else 0.0
        reserve = reserve + withheld - released
        net_remitted[:, k] = net - withheld + released

        in_amort = amortizing & (payment_number > rem_io)
        amort = np.where(in_amort, np.clip(payment - gross[:, k], 0.0, balance), 0.0)
        at_maturity = payment_number >= rem_term
        sched[:, k] = np.where(at_maturity, balance, amort)

        after_sched = balance - sched[:, k]
        can_prepay = (k >= first_prepay_period) & ~at_maturity & ~defeased
        prepay[:, k] = np.where(can_prepay, after_sched * smm, 0.0)
        balance = after_sched - prepay[:, k]
        end[:, k] = balance

    return PoolCashflows(
        loan_ids=tape["loan_id"].to_numpy(),
        due_months=due_months,
        begin_balance=begin,
        gross_interest=gross,
        admin_fee=fee,
        net_interest=gross - fee,
        net_interest_remitted=net_remitted,
        scheduled_principal=sched,
        prepayment=prepay,
        end_balance=end,
    )
