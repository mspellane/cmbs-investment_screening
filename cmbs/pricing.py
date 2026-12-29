"""Two stand-ins for a live quote: a spread grid and a model-implied value.

Spread grid ("matrix pricing"): a class's spread is read from a table by
pricing bucket (rating and position in the stack) and average life, added to
a benchmark yield at that average life, and run through the class's base-case
cash flows to get a price.

Model-implied value: the class's cash flows are averaged across credit
scenarios using the investor's probabilities, then either discounted at the
benchmark plus a chosen premium (a price), or solved for the yield at the
market price (a loss-adjusted spread).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import analytics
from .waterfall import WaterfallResult


def _interpolate(points: dict[float, float], years: float) -> float:
    """Linear in tenor, flat beyond the first and last points."""
    tenors = sorted(points)
    return float(np.interp(years, tenors, [points[t] for t in tenors]))


@dataclass
class SpreadGrid:
    as_of: str
    source: str
    buckets: dict[str, dict[float, float]]            # bucket -> {tenor in years: spread in bp}
    benchmark_points: dict[float, float] | None = None  # {tenor: yield}; None means use a supplied curve
    adjustments_bp: dict[str, float] = field(default_factory=dict)  # per class, added to the grid spread

    @classmethod
    def load(cls, path: str | Path) -> "SpreadGrid":
        raw = json.loads(Path(path).read_text())
        benchmark = raw.get("benchmark", {})
        if benchmark.get("type") == "points":
            points = {float(k): float(v) for k, v in benchmark["curve"].items()}
        elif benchmark.get("type") == "treasury":
            points = None
        else:
            raise ValueError("grid benchmark type must be 'points' or 'treasury'")
        return cls(
            as_of=raw["as_of"],
            source=raw.get("source", ""),
            buckets={b: {float(k): float(v) for k, v in pts.items()} for b, pts in raw["buckets"].items()},
            benchmark_points=points,
            adjustments_bp={k: float(v) for k, v in raw.get("adjustments_bp", {}).items()},
        )

    def benchmark_yield(self, years: float, curve: dict[int, float] | None = None) -> float:
        points = self.benchmark_points if self.benchmark_points is not None else curve
        if points is None:
            raise ValueError("this grid is quoted over Treasuries: pass a Treasury curve")
        return _interpolate({float(k): v for k, v in points.items()}, years)

    def spread_bp(self, bucket: str, years: float) -> float:
        """Grid spread for a bucket at a tenor; NaN if the grid has no such bucket."""
        if bucket not in self.buckets:
            return float("nan")
        return _interpolate(self.buckets[bucket], years)


def grid_prices(
    base: WaterfallResult,
    grid: SpreadGrid,
    curve: dict[int, float] | None = None,
    io_base: WaterfallResult | None = None,
) -> pd.DataFrame:
    """Price every class off the grid, using its base-case cash flows.

    io_base: cash flows at the speed interest-only classes are quoted at
        (conventionally full prepayment once call protection ends); used for
        the notional classes if given.
    """
    rows = []
    for name, spec in base.deal.classes.items():
        flows = io_base if (io_base is not None and spec.kind == "notional") else base
        tenor = analytics.pricing_tenor(flows, name)
        benchmark = grid.benchmark_yield(tenor, curve)
        spread = grid.spread_bp(spec.pricing_bucket, tenor) + grid.adjustments_bp.get(name, 0.0)
        grid_yield = benchmark + spread / 1e4
        rows.append(
            {
                "class": name,
                "rating": spec.rating,
                "bucket": spec.pricing_bucket,
                "tenor": tenor,
                "benchmark_yield": benchmark,
                "grid_spread_bp": spread,
                "grid_yield": grid_yield,
                "grid_price": analytics.price_from_yield(flows, name, grid_yield) if spread == spread else float("nan"),
            }
        )
    return pd.DataFrame(rows).set_index("class")


def expected_cash(results: dict[str, WaterfallResult], weights: dict[str, float], name: str) -> tuple[np.ndarray, np.ndarray]:
    """Probability-weighted cash flows of a class and their timing in months from settlement."""
    longest = max((results[label] for label in weights), key=lambda r: len(r.periods))
    months = analytics.months_from_settlement(longest, name)
    cash = np.zeros(len(months))
    for label, weight in weights.items():
        flows = analytics.class_cash(results[label], name)
        cash[: len(flows)] += weight * flows
    return cash, months


def check_weights(results: dict[str, WaterfallResult], weights: dict[str, float]) -> None:
    unknown = [label for label in weights if label not in results]
    if unknown:
        raise KeyError(f"weights given for scenarios that were not run: {unknown}")
    if any(w < 0 for w in weights.values()) or abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError("scenario weights must be non-negative and sum to 1")


def model_implied(
    results: dict[str, WaterfallResult],
    weights: dict[str, float],
    base_label: str,
    market_price: pd.Series,
    benchmark_yield: pd.Series,
    premium_bp: pd.Series | float,
) -> pd.DataFrame:
    """Compare each class's market price with its probability-weighted cash flows.

    market_price: percent of balance, by class (NaN where there is no quote).
    benchmark_yield: the benchmark yield at each class's pricing tenor.
    premium_bp: what the investor requires over the benchmark for bearing the
        class once expected losses are already in the cash flows (liquidity
        and risk premium). A number, or one per class.

    Columns:
      promised_spread_bp   - spread at the market price if nothing defaults
      expected_spread_bp   - spread at the market price on the weighted cash flows
      loss_cost_bp         - the difference: spread given up to expected losses
      model_price          - weighted cash flows discounted at benchmark + premium
      model_minus_market   - in price points; positive means the model values
                             the class above its market price
    """
    check_weights(results, weights)
    base = results[base_label]
    deal = base.deal
    rows = []
    for name, spec in deal.classes.items():
        cash, months = expected_cash(results, weights, name)
        accrued = analytics.accrued_interest_at_settlement(base, name)
        benchmark = float(benchmark_yield[name])
        premium = float(premium_bp[name]) if hasattr(premium_bp, "__getitem__") else float(premium_bp)
        price = float(market_price.get(name, float("nan")))
        row = {
            "class": name,
            "market_price": price,
            "promised_spread_bp": float("nan"),
            "expected_spread_bp": float("nan"),
            "loss_cost_bp": float("nan"),
            "premium_bp": premium,
            "model_price": float("nan"),
            "model_minus_market": float("nan"),
            "expected_loss_pct": float("nan"),
            "probability_of_loss": float("nan"),
        }
        if premium == premium:
            value = analytics.value_of_cash(cash, months, benchmark + premium / 1e4)
            row["model_price"] = 100.0 * (value - accrued) / spec.balance
        if price == price:
            cost = spec.balance * price / 100.0 + accrued
            promised = analytics.bond_equivalent_yield(base, name, price)
            expected = analytics.yield_of_cash(cash, months, cost)
            row["promised_spread_bp"] = (promised - benchmark) * 1e4
            row["expected_spread_bp"] = (expected - benchmark) * 1e4
            row["loss_cost_bp"] = (promised - expected) * 1e4
            row["model_minus_market"] = row["model_price"] - price
        if spec.kind == "principal":
            losses = {label: results[label].class_series(name, "realized_loss").sum() for label in weights}
            row["expected_loss_pct"] = 100.0 * sum(weights[l] * losses[l] for l in weights) / spec.balance
            row["probability_of_loss"] = sum(weights[l] for l in weights if losses[l] > 1.0)
        rows.append(row)
    return pd.DataFrame(rows).set_index("class")


def liquidity_premium(grid: SpreadGrid, gridded: pd.DataFrame, senior_bucket: str = "AAA senior") -> pd.Series:
    """A default required premium per class: the top-rated spread at its tenor.

    A class in a AAA bucket uses its own bucket's spread; every other class
    uses the senior AAA spread at its tenor. Spreads on top-rated bonds are
    mostly compensation for liquidity and not for credit, so this is the
    floor an investor would ask before any reward for bearing credit risk.
    """
    premium = {}
    for name, row in gridded.iterrows():
        bucket = row["bucket"] if str(row["bucket"]).startswith("AAA") and row["bucket"] in grid.buckets else senior_bucket
        premium[name] = grid.spread_bp(bucket, row["tenor"])
    return pd.Series(premium)
