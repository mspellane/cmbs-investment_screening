"""Monthly bond waterfall for a sequential-pay conduit CMBS deal.

One commingled pool of available funds is run through the priority of
distributions each month:

  1. interest, pro rata, to the senior principal classes and the interest-only classes
  2. principal to the senior classes: the planned-balance class down to its
     planned balance, then the other senior classes in order, then the
     planned-balance class again (pro rata by balance once every subordinate
     class has been written down to zero)
  3. reimbursement of realized losses on the senior classes, with interest
  4. for each subordinate class in order: interest, then principal, then loss reimbursement

Realized losses are whatever the certificates still owe in excess of the pool
balance after distributions, written down from the most junior class upward
and pro rata across the senior classes. If a later recovery leaves the
certificates below the pool, written-down balances are restored, senior first.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

from .deal import DealSpec


@dataclass
class ClassState:
    """Carry-forward position of one class between distribution dates."""

    balance: float = 0.0               # certificate balance (principal classes)
    unpaid_interest: float = 0.0       # interest shortfall carried from prior dates
    unreimbursed_loss: float = 0.0     # realized losses not yet reimbursed
    loss_interest: float = 0.0         # interest accrued on unreimbursed losses


@dataclass
class WaterfallResult:
    deal: DealSpec
    periods: pd.DataFrame      # one row per distribution: dates, funds, WAC rate, residual
    classes: pd.DataFrame      # one row per class per distribution

    def class_series(self, name: str, column: str) -> np.ndarray:
        rows = self.classes[self.classes["class"] == name]
        return rows[column].to_numpy()


def initial_state(deal: DealSpec) -> dict[str, ClassState]:
    return {
        name: ClassState(balance=spec.balance if spec.kind == "principal" else 0.0)
        for name, spec in deal.classes.items()
    }


def _cents(amount: float) -> float:
    """Round to cents, halves up, as trustee statements do."""
    return float(Decimal(repr(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _pay_pro_rata(available: float, claims: dict[str, float]) -> dict[str, float]:
    total = sum(claims.values())
    if total <= 0.0:
        return {name: 0.0 for name in claims}
    share = max(0.0, min(1.0, available / total))
    return {name: claim * share for name, claim in claims.items()}


def pass_through_rates(deal: DealSpec, balances: dict[str, float], wac: float) -> dict[str, float]:
    """Pass-through rate of every class for one distribution, given pre-distribution balances."""
    rates: dict[str, float] = {}
    for name, spec in deal.classes.items():
        if spec.coupon_type == "fixed":
            rates[name] = spec.rate
        elif spec.coupon_type == "wac_cap":
            rates[name] = min(spec.rate, wac)
        elif spec.coupon_type == "wac":
            rates[name] = wac
    for name, spec in deal.classes.items():
        if spec.coupon_type == "wac_strip":
            notional = sum(balances[r] for r in spec.references)
            if notional > 0.0:
                average = sum(balances[r] * rates[r] for r in spec.references) / notional
                rates[name] = max(0.0, wac - average)
            else:
                rates[name] = 0.0
    return rates


def run_waterfall(
    deal: DealSpec,
    distribution_months: list[tuple[int, int]],
    interest_available: np.ndarray,
    principal_available: np.ndarray,
    wac_rate: np.ndarray,
    pool_end_balance: np.ndarray | None = None,
    expenses: np.ndarray | None = None,
    state: dict[str, ClassState] | None = None,
    round_cents: bool = False,
) -> WaterfallResult:
    """Run the priority of distributions over consecutive distribution dates.

    interest_available: net interest reaching the trust (after administrative
        fees and the interest reserve) per distribution.
    principal_available: principal collected or advanced per distribution; this
        is the principal distribution amount before any carried shortfall.
    wac_rate: 30/360-equivalent weighted average net mortgage rate per distribution.
    pool_end_balance: aggregate stated principal balance of the loans after
        each collection period. If omitted, no realized losses arise.
    expenses: additional trust expenses (special servicing fees, advance
        interest and the like) taken out of available funds ahead of the classes;
        any part a month's collections cannot cover is carried forward.
    state: starting positions; defaults to the closing-date balances.
    round_cents: round interest accruals to cents, as on trustee statements.

    The four pool inputs are for the whole pool. Where the deal has a vertical
    retained slice, the classes here receive and lose their share of each.
    """
    n = len(distribution_months)
    expenses = np.zeros(n) if expenses is None else np.asarray(expenses, float)
    for label, array in (("interest_available", interest_available), ("principal_available", principal_available), ("wac_rate", wac_rate), ("expenses", expenses)):
        if len(array) != n:
            raise ValueError(f"{label} has {len(array)} entries for {n} distributions")

    share = 1.0 - deal.retained_share
    interest_available = np.asarray(interest_available, float) * share
    principal_available = np.asarray(principal_available, float) * share
    expenses = expenses * share
    pool_end_balance = None if pool_end_balance is None else np.asarray(pool_end_balance, float) * share

    state = initial_state(deal) if state is None else {k: ClassState(**vars(v)) for k, v in state.items()}
    notional_names = [n_ for n_, s in deal.classes.items() if s.kind == "notional"]
    senior_other = [c for c in deal.senior_principal if c != deal.planned_class]
    principal_shortfall = 0.0
    unpaid_expenses = 0.0
    period_rows, class_rows = [], []

    for k, (year, month) in enumerate(distribution_months):
        wac = float(wac_rate[k])
        balances = {name: st.balance for name, st in state.items()}
        rates = pass_through_rates(deal, balances, wac)
        begin = dict(balances)
        for name in notional_names:
            begin[name] = sum(balances[r] for r in deal.classes[name].references)

        # Interest entitlement: this month's 30/360 accrual plus any carried
        # shortfall, which itself earns one month's interest.
        accrued, entitled = {}, {}
        for name, spec in deal.classes.items():
            accrual = begin[name] * rates[name] / 12.0
            if round_cents:
                accrual = _cents(accrual)
            carry_rate = wac if spec.kind == "notional" else rates[name]
            carry_interest = state[name].unpaid_interest * carry_rate / 12.0
            if round_cents:
                carry_interest = _cents(carry_interest)
            accrued[name] = accrual
            entitled[name] = accrual + state[name].unpaid_interest + carry_interest
            st = state[name]
            st.loss_interest += (st.unreimbursed_loss + st.loss_interest) * rates[name] / 12.0

        # Trust expenses come off the top. Any amount the month's collections
        # cannot cover is carried to the next distribution.
        collections = float(interest_available[k]) + float(principal_available[k])
        if collections < -1e-6:
            raise ValueError(f"collections are negative in {year}-{month:02d}")
        expenses_due = float(expenses[k]) + unpaid_expenses
        expenses_paid = min(expenses_due, max(collections, 0.0))
        unpaid_expenses = expenses_due - expenses_paid
        funds = max(collections - expenses_paid, 0.0)
        principal_due = float(principal_available[k]) + principal_shortfall
        interest_paid = {name: 0.0 for name in deal.classes}
        principal_paid = {name: 0.0 for name in deal.classes}
        loss_reimbursed = {name: 0.0 for name in deal.classes}

        def pay_principal(name: str, cap: float) -> None:
            nonlocal funds, principal_due
            amount = max(0.0, min(cap, principal_due, funds))
            state[name].balance -= amount
            principal_paid[name] += amount
            principal_due -= amount
            funds -= amount

        def reimburse(names: list[str]) -> None:
            nonlocal funds
            claims = {c: state[c].unreimbursed_loss + state[c].loss_interest for c in names}
            for c, amount in _pay_pro_rata(funds, claims).items():
                st = state[c]
                to_interest = min(amount, st.loss_interest)
                st.loss_interest -= to_interest
                st.unreimbursed_loss -= amount - to_interest
                loss_reimbursed[c] += amount
                funds -= amount

        # 1. senior interest, pro rata by entitlement
        paid = _pay_pro_rata(funds, {c: entitled[c] for c in deal.senior_interest})
        for c, amount in paid.items():
            interest_paid[c] = amount
            funds -= amount

        # 2. senior principal
        crossed_over = all(state[c].balance <= 0.0 for c in deal.subordinate)
        if crossed_over:
            cap = min(principal_due, funds)
            for c, amount in _pay_pro_rata(cap, {c: state[c].balance for c in deal.senior_principal}).items():
                pay_principal(c, amount)
        else:
            if deal.planned_class is not None:
                planned = deal.planned_balance_for(year, month)
                pay_principal(deal.planned_class, state[deal.planned_class].balance - planned)
            for c in senior_other:
                pay_principal(c, state[c].balance)
            if deal.planned_class is not None:
                pay_principal(deal.planned_class, state[deal.planned_class].balance)

        # 3. senior loss reimbursement
        reimburse(list(deal.senior_principal))

        # 4. subordinate classes in order
        for c in deal.subordinate:
            amount = max(0.0, min(entitled[c], funds))
            interest_paid[c] = amount
            funds -= amount
            pay_principal(c, state[c].balance)
            reimburse([c])

        # Realized losses: certificates outstanding in excess of the pool.
        losses = {name: 0.0 for name in deal.classes}
        if pool_end_balance is not None:
            excess = sum(state[c].balance for c in deal.principal_classes) - float(pool_end_balance[k])
            for c in reversed(deal.subordinate):
                if excess <= 1e-9:
                    break
                hit = min(excess, state[c].balance)
                state[c].balance -= hit
                state[c].unreimbursed_loss += hit
                losses[c] = hit
                excess -= hit
            if excess > 1e-9:
                for c, hit in _pay_pro_rata(excess, {c: state[c].balance for c in deal.senior_principal}).items():
                    state[c].balance -= hit
                    state[c].unreimbursed_loss += hit
                    losses[c] = hit

            # A later recovery on a loan already written off leaves the certificates below the pool: balances that
            # were written down are restored, the most senior first, up to what each has lost.
            if excess < -0.005:
                room = -excess
                order = [list(deal.senior_principal)] + [[c] for c in deal.subordinate]
                for group in order:
                    for c, back in _pay_pro_rata(room, {c: state[c].unreimbursed_loss for c in group}).items():
                        state[c].balance += back
                        state[c].unreimbursed_loss -= back
                        losses[c] = -back
                        room -= back
                    if room <= 1e-9:
                        break

        # Principal that could not be paid is carried forward, unless the
        # balance test above has already written it off: it is then owed as
        # a loss reimbursement instead, and carrying it too would count it twice.
        principal_shortfall = max(0.0, principal_due - sum(max(v, 0.0) for v in losses.values()))

        end = {name: st.balance for name, st in state.items()}
        for name in notional_names:
            end[name] = sum(state[r].balance for r in deal.classes[name].references)
        for name in deal.classes:
            state[name].unpaid_interest = max(0.0, entitled[name] - interest_paid[name])
            class_rows.append(
                {
                    "period": k,
                    "year": year,
                    "month": month,
                    "class": name,
                    "begin_balance": begin[name],
                    "rate": rates[name],
                    "accrued_interest": accrued[name],
                    "interest_entitled": entitled[name],
                    "interest_paid": interest_paid[name],
                    "interest_shortfall": state[name].unpaid_interest,
                    "principal_paid": principal_paid[name],
                    "realized_loss": losses[name],
                    "loss_reimbursed": loss_reimbursed[name],
                    "end_balance": end[name],
                }
            )
        period_rows.append(
            {
                "period": k,
                "year": year,
                "month": month,
                "wac_rate": wac,
                "interest_available": float(interest_available[k]),
                "principal_available": float(principal_available[k]),
                "expenses": float(expenses[k]),
                "expenses_paid": expenses_paid,
                "unpaid_expenses": unpaid_expenses,
                "principal_shortfall": principal_shortfall,
                "residual": funds,
            }
        )

    return WaterfallResult(deal=deal, periods=pd.DataFrame(period_rows), classes=pd.DataFrame(class_rows))
