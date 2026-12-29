"""Compare the classes of a deal across credit scenarios at given prices.

For each class and scenario: the loss-adjusted yield at the class's price, the
share of principal written off, interest still unpaid at the end, and the
weighted average life. Breakevens answer "how bad does it have to get before
this class loses its first dollar, and before it is wiped out".
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import analytics
from .credit import LoanOutcome, ServicingTerms, refinance_test, run_scenario, uniform_default
from .deal import DealSpec
from .waterfall import WaterfallResult

TREASURY_TENORS = (1, 2, 3, 5, 7, 10, 20, 30)


def treasury_curve(rates_dir: str | Path, as_of: str) -> dict[int, float]:
    """Constant-maturity Treasury yields (as fractions) on or just before a date, from FRED CSVs."""
    curve = {}
    for tenor in TREASURY_TENORS:
        series = pd.read_csv(Path(rates_dir) / f"fred_DGS{tenor}.csv", parse_dates=["observation_date"])
        series = series.dropna()
        series = series[series["observation_date"] <= pd.Timestamp(as_of)]
        if series.empty:
            raise ValueError(f"no DGS{tenor} observation on or before {as_of}")
        curve[tenor] = float(series.iloc[-1, 1]) / 100.0
    return curve


def interpolate(curve: dict[int, float], years: float) -> float:
    tenors = sorted(curve)
    return float(np.interp(years, tenors, [curve[t] for t in tenors]))


def resolve_prices(
    base: WaterfallResult, quotes: dict[str, dict], curve: dict[int, float] | None = None
) -> pd.DataFrame:
    """Turn per-class quotes into prices and base-case yields.

    Each quote is one of {"price": pct}, {"yield": fraction} or
    {"spread_bp": bp}, the last being a spread over the benchmark curve
    interpolated at the class's base-case weighted average life (for an
    interest-only class, the average life of its notional amount).
    """
    rows = []
    for name, quote in quotes.items():
        if name not in base.deal.classes:
            raise KeyError(f"quote given for unknown class {name!r}")
        wal = analytics.pricing_tenor(base, name)
        benchmark = interpolate(curve, wal) if curve and wal == wal else float("nan")
        if "price" in quote:
            price = float(quote["price"])
            base_yield = analytics.bond_equivalent_yield(base, name, price)
        elif "yield" in quote:
            base_yield = float(quote["yield"])
            price = analytics.price_from_yield(base, name, base_yield)
        elif "spread_bp" in quote:
            if curve is None or benchmark != benchmark:
                raise ValueError(f"class {name}: a spread quote needs a Treasury curve and a weighted average life")
            base_yield = benchmark + float(quote["spread_bp"]) / 1e4
            price = analytics.price_from_yield(base, name, base_yield)
        else:
            raise ValueError(f"class {name}: quote must have price, yield or spread_bp")
        rows.append(
            {
                "class": name,
                "price": price,
                "base_yield": base_yield,
                "tenor": wal,
                "benchmark_yield": benchmark,
                "spread_bp": (base_yield - benchmark) * 1e4 if benchmark == benchmark else float("nan"),
            }
        )
    return pd.DataFrame(rows).set_index("class")


def class_metrics(result: WaterfallResult, name: str, price: float | None = None) -> dict:
    spec = result.deal.classes[name]
    rows = result.classes[result.classes["class"] == name]
    loss = rows["realized_loss"].sum() - rows["loss_reimbursed"].sum()
    hit = rows[rows["realized_loss"] > 1.0]
    short = rows[rows["interest_shortfall"] > 1.0]
    return {
        "class": name,
        "yield": analytics.bond_equivalent_yield(result, name, price) if price is not None else float("nan"),
        "loss_pct": 100.0 * rows["realized_loss"].sum() / spec.balance if spec.kind == "principal" else float("nan"),
        "net_loss": float(loss) if spec.kind == "principal" else float("nan"),
        "wal": analytics.weighted_average_life(result, name) if spec.kind == "principal" else float("nan"),
        "months_with_interest_shortfall": int(len(short)),
        "unpaid_interest_at_end": float(rows["interest_shortfall"].iloc[-1]),
        "first_loss": f"{int(hit.iloc[0]['year'])}-{int(hit.iloc[0]['month']):02d}" if len(hit) else "",
    }


def run_scenarios(
    deal: DealSpec,
    tape: pd.DataFrame,
    scenarios: dict[str, list[LoanOutcome]],
    servicing: ServicingTerms | None = None,
    cpr: float = 0.0,
) -> dict[str, tuple]:
    """Run every scenario once. Returns label -> (pool cash flows, waterfall result)."""
    return {label: run_scenario(deal, tape, outcomes, servicing, cpr=cpr) for label, outcomes in scenarios.items()}


def scenario_table(
    deal: DealSpec,
    tape: pd.DataFrame,
    scenarios: dict[str, list[LoanOutcome]],
    prices: pd.Series | dict[str, float],
    servicing: ServicingTerms | None = None,
    cpr: float = 0.0,
    runs: dict[str, tuple] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per class per scenario metrics, and a per scenario pool summary.

    Pass `runs` (from run_scenarios) to reuse scenarios that were already run.
    """
    class_rows, pool_rows = [], []
    initial = float(tape["cutoff_balance"].sum())
    runs = runs if runs is not None else run_scenarios(deal, tape, scenarios, servicing, cpr)
    for label in scenarios:
        pool, result = runs[label]
        defaulted = pool.loans[pool.loans["default_period"] >= 0]
        pool_rows.append(
            {
                "scenario": label,
                "defaulted_pct_of_pool": 100.0 * defaulted["cutoff_balance"].sum() / initial,
                "extended_pct_of_pool": 100.0 * pool.loans.loc[(pool.loans["extension_months"] > 0) & (pool.loans["default_period"] < 0), "cutoff_balance"].sum() / initial,
                "pool_loss_pct": 100.0 * pool.total_loss / initial,
                "loss_severity_pct": 100.0 * pool.total_loss / defaulted["default_balance"].sum() if len(defaulted) else 0.0,
                "special_servicing_and_other_expenses": float(pool.expenses.sum()),
            }
        )
        for name in deal.classes:
            price = prices.get(name) if hasattr(prices, "get") else None
            metrics = class_metrics(result, name, None if price is None or price != price else float(price))
            metrics["scenario"] = label
            class_rows.append(metrics)
    return pd.DataFrame(class_rows), pd.DataFrame(pool_rows).set_index("scenario")


def _class_loss_pct(deal: DealSpec, tape: pd.DataFrame, name: str, outcomes: list[LoanOutcome], servicing) -> float:
    _, result = run_scenario(deal, tape, outcomes, servicing)
    return 100.0 * result.class_series(name, "realized_loss").sum() / deal.classes[name].balance


def breakeven(
    deal: DealSpec,
    tape: pd.DataFrame,
    name: str,
    builder: Callable[[float], list[LoanOutcome]],
    target_loss_pct: float,
    low: float = 0.0,
    high: float = 1.0,
    servicing: ServicingTerms | None = None,
    tolerance: float = 1e-4,
) -> float | None:
    """Smallest stress x in [low, high] at which the class's loss reaches target_loss_pct.

    `builder(x)` must produce scenarios whose losses do not fall as x rises.
    Returns None if even x = high does not get there.
    """
    if _class_loss_pct(deal, tape, name, builder(high), servicing) < target_loss_pct:
        return None
    if _class_loss_pct(deal, tape, name, builder(low), servicing) >= target_loss_pct:
        return low
    while high - low > tolerance:
        mid = 0.5 * (low + high)
        if _class_loss_pct(deal, tape, name, builder(mid), servicing) >= target_loss_pct:
            high = mid
        else:
            low = mid
    return high


def breakeven_table(
    deal: DealSpec,
    tape: pd.DataFrame,
    severity: float = 0.30,
    lag_months: int = 12,
    min_debt_yield: float = 0.09,
    cap_rate: float = 0.075,
    servicing: ServicingTerms | None = None,
) -> pd.DataFrame:
    """First-loss and wipe-out points for every principal class under two stress families.

    default rate: the same share of every loan defaults at maturity at the
        given severity (net basis).
    income decline: the refinance test with underwritten cash flow cut by x.
    """
    def by_default_rate(x: float) -> list[LoanOutcome]:
        return uniform_default(tape, x, severity, lag_months)

    def by_income_decline(x: float) -> list[LoanOutcome]:
        return refinance_test(tape, x, min_debt_yield, cap_rate)

    rows = []
    for name in deal.principal_classes:
        row = {"class": name}
        for label, builder, high in (("default_rate", by_default_rate, 1.0), ("income_decline", by_income_decline, 0.95)):
            first = breakeven(deal, tape, name, builder, 0.01, high=high, servicing=servicing)
            wipe = breakeven(deal, tape, name, builder, 99.99, high=high, servicing=servicing)
            row[f"{label}_first_loss_pct"] = None if first is None else 100.0 * first
            row[f"{label}_wipe_out_pct"] = None if wipe is None else 100.0 * wipe
        rows.append(row)
    order = [c for c in deal.classes if c in deal.principal_classes]
    return pd.DataFrame(rows).set_index("class").loc[order]
