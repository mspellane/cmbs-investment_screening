"""Compare the classes of BANK 2024-BNK47 across credit scenarios, as the deal stood at issue.

    python run_cmbs_relative_value.py [--quotes FILE] [--grid FILE] [--weights FILE]
                                      [--premium-bp N] [--out DIR]

Defaults: quotes are the deal's actual issuance prices (from its prospectus) and
the spread grid is the deal's own pricing announcement. The analysis is as of the
settlement date (June 26, 2024), from the cut-off pool. For the deal as it stands
today, see run_cmbs_review.py.

Section 3, a value from probability-weighted scenarios, runs only when --weights
names a file of the investor's own scenario probabilities
(cmbs/deals/bnk47_scenario_weights_example.json shows the format).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from cmbs import analytics, bnk47, pricing, relative_value as rv
from cmbs.credit import refinance_test, uniform_default
from cmbs.review import HISTORY

RATES_DIR = bnk47.ROOT / "data" / "cmbs_public_samples" / "rates_direct"
DEALS = Path(bnk47.DEAL_FILE).parent
DEFAULT_QUOTES = DEALS / "bnk47_quotes_issuance.json"
DEFAULT_GRID = DEALS.parent / "grids" / "spread_grid_2024-06-11_bnk47_pricing.json"
BASE = "Base (no defaults)"


def build_scenarios(tape: pd.DataFrame) -> dict:
    # KBRA's conduit study, 1995 to the first quarter of 2025: 16.9% of loans defaulted and 4.4% of balance was lost;
    # for the 2008 vintage, 32.7% and 16.3%. The severity on defaults is the loss rate over the default rate.
    average = dict(fraction=HISTORY["default_rate"], severity=HISTORY["loss_rate"] / HISTORY["default_rate"], lag_months=18)
    worst = dict(fraction=HISTORY["worst_default_rate"], severity=HISTORY["worst_loss_rate"] / HISTORY["worst_default_rate"], lag_months=24)
    return {
        BASE: [],
        "Historical average": uniform_default(tape, **average),
        "2008-vintage": uniform_default(tape, **worst),
        # the same two, but with the defaults in year 3 instead of at maturity
        "Historical average, year-3 defaults": uniform_default(tape, default_period=36, **average),
        "2008-vintage, year-3 defaults": uniform_default(tape, default_period=36, **worst),
        # loan-by-loan refinance tests: income cut, debt yield hurdle, liquidation cap rate
        "Refi stress: income -20%": refinance_test(tape, 0.20, min_debt_yield=0.09, cap_rate=0.075),
        "Refi stress: income -30%": refinance_test(tape, 0.30, min_debt_yield=0.10, cap_rate=0.080),
        "Refi stress: income -40%": refinance_test(tape, 0.40, min_debt_yield=0.10, cap_rate=0.085),
    }


def _load(path: Path) -> dict:
    return {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quotes", type=Path, default=DEFAULT_QUOTES, help="per-class price, yield or spread")
    parser.add_argument("--grid", type=Path, default=DEFAULT_GRID, help="spread grid by pricing bucket and tenor")
    parser.add_argument("--weights", type=Path, help="the investor's scenario probabilities; without it section 3 is skipped")
    parser.add_argument("--premium-bp", type=float, help="required premium over the benchmark for every class; default is the grid's senior AAA spread at each class's tenor")
    parser.add_argument("--out", type=Path, help="directory for CSV output")
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    deal, tape = bnk47.load()
    order = list(deal.classes)
    scenarios = build_scenarios(tape)
    runs = rv.run_scenarios(deal, tape, scenarios)
    base = runs[BASE][1]
    results = {label: run[1] for label, run in runs.items()}

    # 1. Spread grid
    grid = pricing.SpreadGrid.load(args.grid)
    treasuries = rv.treasury_curve(RATES_DIR, deal.settlement)
    io_base = None
    if deal.io_pricing:
        _, io_base = bnk47.run_base_case(cpr=deal.io_pricing["cpr"], convention=deal.io_pricing["convention"])
    gridded = pricing.grid_prices(base, grid, treasuries, io_base=io_base)
    benchmark_curve = grid.benchmark_points if grid.benchmark_points is not None else treasuries
    prices = rv.resolve_prices(base, _load(args.quotes), benchmark_curve)
    print(f"{deal.name}, as of settlement {deal.settlement}.")
    print(f"Quotes: {args.quotes.name}. Grid: {args.grid.name} (as of {grid.as_of}).")
    comparison = gridded[["bucket", "tenor", "benchmark_yield", "grid_spread_bp", "grid_price"]].copy()
    comparison["benchmark_yield"] *= 100
    comparison["quote_price"] = prices["price"]
    comparison["quote_yield"] = 100 * prices["base_yield"]
    if io_base is not None:  # interest-only classes are quoted at their own prepayment speed
        for name in (c for c, spec in deal.classes.items() if spec.kind == "notional"):
            comparison.loc[name, "quote_yield"] = 100 * analytics.bond_equivalent_yield(io_base, name, prices.loc[name, "price"])
    comparison["quote_spread_bp"] = (comparison["quote_yield"] - comparison["benchmark_yield"]) * 100
    comparison["grid_minus_quote"] = comparison["grid_price"] - comparison["quote_price"]
    print("\n1. Spread grid price against the quote (blank grid cells: the grid has no level for that bucket)")
    if io_base is not None:
        print(f"Interest-only classes at {100 * deal.io_pricing['cpr']:.0f}% {deal.io_pricing['convention']} (assumed convention); others at 0% CPP.")
    print(comparison.round(3).to_string(na_rep=""))

    # 2. Scenarios
    classes, pools = rv.scenario_table(deal, tape, scenarios, prices["price"], runs=runs)
    print("\n2. Scenarios (percent of the cut-off pool):")
    print(pools.round(2).to_string())
    yields = (100 * classes.pivot(index="class", columns="scenario", values="yield")).loc[order, list(scenarios)]
    losses = classes.pivot(index="class", columns="scenario", values="loss_pct").loc[order, list(scenarios)]
    print("\nLoss-adjusted yield at the quoted price, % (bond equivalent):")
    print(yields.round(2).to_string())
    print("\nPrincipal written off, % of original balance:")
    print(losses.round(1).to_string(na_rep=""))

    # 3. Model-implied value, only with the investor's own probabilities
    implied = None
    if args.weights is not None:
        weights = _load(args.weights)
        if args.premium_bp is not None:
            premium = pd.Series(args.premium_bp, index=order)
            premium_note = f"{args.premium_bp:.0f} bp for every class"
        else:
            premium = pricing.liquidity_premium(grid, gridded)
            premium_note = "the grid's AAA spread at each class's tenor (its own bucket if AAA, else senior AAA)"
        implied = pricing.model_implied(results, weights, BASE, prices["price"], gridded["benchmark_yield"], premium)
        print(f"\n3. Model-implied value. Weights from {args.weights.name}: {', '.join(f'{k} {100 * v:.0f}%' for k, v in weights.items())}.")
        print(f"Required premium over the benchmark: {premium_note}.")
        print(implied.round(2).to_string(na_rep=""))
    else:
        print("\n3. Model-implied value: skipped. Pass --weights with your own scenario probabilities to run it.")

    # 4. Breakevens
    breakevens = rv.breakeven_table(deal, tape, severity=0.30)
    print("\n4. Breakevens. default_rate: share of every loan defaulting at maturity at 30% severity.")
    print("income_decline: cut to underwritten cash flow in the refinance test (9% debt yield hurdle, 7.5% cap rate).")
    print("Blank means not reached even at the most extreme value tested.")
    print(breakevens.round(1).to_string(na_rep=""))

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(args.out / "bnk47_grid_vs_quote.csv")
        classes.to_csv(args.out / "bnk47_class_scenarios.csv", index=False)
        pools.to_csv(args.out / "bnk47_pool_scenarios.csv")
        if implied is not None:
            implied.to_csv(args.out / "bnk47_model_implied.csv")
        breakevens.to_csv(args.out / "bnk47_breakevens.csv")
        print(f"\nWrote CSVs to {args.out}")


if __name__ == "__main__":
    main()
