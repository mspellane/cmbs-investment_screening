"""Bond analytics on waterfall output, using the prospectus table conventions.

Distributions are assumed to fall on a fixed day of each month, time is
measured from the settlement date on a 30/360 basis, and yields are monthly
discount rates converted to a semi-annual corporate bond equivalent.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .waterfall import WaterfallResult


def days_30_360(start: date, end: date) -> int:
    d1, d2 = min(start.day, 30), end.day
    if d2 == 31 and d1 == 30:
        d2 = 30
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _months_from_settlement(result: WaterfallResult, name: str) -> np.ndarray:
    deal = result.deal
    settle = date.fromisoformat(deal.settlement)
    rows = result.classes[result.classes["class"] == name]
    return np.array(
        [days_30_360(settle, date(int(y), int(m), deal.assumed_distribution_day)) / 30.0 for y, m in zip(rows["year"], rows["month"])]
    )


def weighted_average_life(result: WaterfallResult, name: str) -> float:
    """Years from settlement to each dollar of principal, weighted by principal paid."""
    principal = result.class_series(name, "principal_paid")
    total = principal.sum()
    if total <= 0.0:
        return float("nan")
    return float((principal * _months_from_settlement(result, name)).sum() / total / 12.0)


def principal_window(result: WaterfallResult, name: str) -> tuple[str, str] | None:
    rows = result.classes[(result.classes["class"] == name) & (result.classes["principal_paid"] > 1.0)]
    if rows.empty:
        return None
    first, last = rows.iloc[0], rows.iloc[-1]
    return (f"{int(first['month']):02d}/{int(first['year']) % 100:02d}", f"{int(last['month']):02d}/{int(last['year']) % 100:02d}")


def percent_outstanding(result: WaterfallResult, name: str, month: int) -> pd.Series:
    """Percent of the initial balance left after the distribution in `month` of each year."""
    initial = result.deal.classes[name].balance
    rows = result.classes[(result.classes["class"] == name) & (result.classes["month"] == month)]
    return pd.Series((100.0 * rows["end_balance"] / initial).to_numpy(), index=rows["year"].astype(int).to_numpy())


def _solve(function, low: float, high: float, tolerance: float = 1e-13) -> float:
    f_low, f_high = function(low), function(high)
    if f_low * f_high > 0:
        raise ValueError("root is not bracketed")
    for _ in range(200):
        mid = 0.5 * (low + high)
        f_mid = function(mid)
        if f_low * f_mid <= 0:
            high = mid
        else:
            low, f_low = mid, f_mid
        if high - low < tolerance:
            break
    return 0.5 * (low + high)


def accrued_interest_at_settlement(result: WaterfallResult, name: str) -> float:
    """Interest accrued from the accrual start date to settlement, at the first period's rate."""
    deal = result.deal
    rows = result.classes[result.classes["class"] == name]
    days = days_30_360(date.fromisoformat(deal.accrual_start), date.fromisoformat(deal.settlement))
    return float(rows["begin_balance"].iloc[0] * rows["rate"].iloc[0] * days / 360.0)


def class_cash(result: WaterfallResult, name: str) -> np.ndarray:
    """Everything a class receives each distribution: interest, principal and loss reimbursements."""
    return result.class_series(name, "interest_paid") + result.class_series(name, "principal_paid") + result.class_series(name, "loss_reimbursed")


def months_from_settlement(result: WaterfallResult, name: str) -> np.ndarray:
    return _months_from_settlement(result, name)


def yield_of_cash(cash: np.ndarray, months: np.ndarray, cost: float) -> float:
    """Bond-equivalent yield that discounts a stream of cash to `cost`.

    Returns -1.0 (minus 100%) if nothing is ever received.
    """
    if cash.sum() <= 0.0:
        return -1.0

    def gap(monthly_rate: float) -> float:
        return float((cash / (1.0 + monthly_rate) ** months).sum() - cost)

    monthly = _solve(gap, -0.9, 1.0)
    return 2.0 * ((1.0 + monthly) ** 6 - 1.0)


def value_of_cash(cash: np.ndarray, months: np.ndarray, yield_cbe: float) -> float:
    """Present value of a stream of cash at a bond-equivalent yield."""
    monthly = (1.0 + yield_cbe / 2.0) ** (1.0 / 6.0) - 1.0
    return float((cash / (1.0 + monthly) ** months).sum())


def bond_equivalent_yield(result: WaterfallResult, name: str, price_pct: float) -> float:
    """Yield at a price quoted as a percent of initial balance or notional, plus accrued interest.

    Cash flows are whatever the scenario pays, so with losses this is a
    loss-adjusted yield. Returns -1.0 (minus 100%) if the class receives nothing.
    """
    initial = result.deal.classes[name].balance
    cost = initial * price_pct / 100.0 + accrued_interest_at_settlement(result, name)
    return yield_of_cash(class_cash(result, name), _months_from_settlement(result, name), cost)


def price_from_yield(result: WaterfallResult, name: str, yield_cbe: float) -> float:
    """Clean price (percent of initial balance or notional) at a bond-equivalent yield."""
    value = value_of_cash(class_cash(result, name), _months_from_settlement(result, name), yield_cbe)
    initial = result.deal.classes[name].balance
    return 100.0 * (value - accrued_interest_at_settlement(result, name)) / initial


def pricing_tenor(result: WaterfallResult, name: str) -> float:
    """Years used to pick a benchmark for a class: its weighted average life.

    For an interest-only class this is the average life of its notional
    amount, i.e. of the principal classes it references.
    """
    if result.deal.classes[name].kind == "principal":
        return weighted_average_life(result, name)
    rows = result.classes[result.classes["class"] == name]
    reduction = (rows["begin_balance"] - rows["end_balance"]).to_numpy()
    if reduction.sum() <= 0.0:
        return float("nan")
    return float((reduction * _months_from_settlement(result, name)).sum() / reduction.sum() / 12.0)


def summary(result: WaterfallResult) -> pd.DataFrame:
    rows = []
    for name, spec in result.deal.classes.items():
        window = principal_window(result, name) if spec.kind == "principal" else None
        rows.append(
            {
                "class": name,
                "initial_balance": spec.balance,
                "initial_rate": result.class_series(name, "rate")[0],
                "wal_years": weighted_average_life(result, name) if spec.kind == "principal" else float("nan"),
                "window": f"{window[0]} - {window[1]}" if window else "",
                "total_interest": result.class_series(name, "interest_paid").sum(),
                "total_principal": result.class_series(name, "principal_paid").sum(),
                "total_loss": result.class_series(name, "realized_loss").sum(),
            }
        )
    return pd.DataFrame(rows)
