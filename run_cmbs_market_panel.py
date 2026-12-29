"""What the market pays to move down the stack of a conduit CMBS deal, from the valuations funds report to the SEC.

    python run_cmbs_market_panel.py                      # the saved panel
    SEC_USER_AGENT="<name and email>" python run_cmbs_market_panel.py --download FOLDER    # rebuild the panel first

The panel is one row per class per month-end, from the SEC's Form N-PORT quarterly data sets (2019q4 to 2026q3;
each is about 450 MB and is cut down to the conduit holdings as it is read). For each deal and month the script
takes the gap in spread between two of its classes, and sets what the market has paid for each step against how
much more often the lower class has defaulted in the record of rated classes (cmbs.record).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cmbs import bnk47, capital, market, record as rec

OUT = bnk47.ROOT / "outputs" / "cmbs_market"
QUARTERS = [f"{year}q{q}" for year in range(2019, 2027) for q in range(1, 5) if (year, q) >= (2019, 4) and (year, q) <= (2026, 3)]
BLUE, ORANGE, INK, SECONDARY, GRID, AXIS, GREY = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b0b0b0"
RATING_OF = {"senior": "AAA", "AS": "AAA", "B": "AA-", "C": "A"}        # the usual rating at issue of each class


def build_panel(folder: Path) -> pd.DataFrame:
    for quarter in QUARTERS:
        if not market.fetch_quarter(quarter, folder):
            print(f"{quarter}: not published", flush=True)
    have = [q for q in QUARTERS if (folder / f"{q}_holdings.tsv").exists()]
    raw = pd.concat([market.read_quarter(folder, q) for q in have], ignore_index=True)
    named = market.name_holdings(raw)
    print(f"{len(raw):,} holdings in {len(have)} quarters; {len(named):,} with a deal and class named ({named['ISSUER_CUSIP'].nunique():,} classes of {named['deal'].nunique():,} deals)")
    curve = pd.read_csv(market.CURVE).set_index("month")
    panel = market.class_months(named, curve)
    keep = panel[["ISSUER_CUSIP", "deal", "shelf", "vintage", "term", "cls", "kind", "month", "price", "coupon", "funds", "life", "yield_pct", "spread_bp"]].rename(columns={"ISSUER_CUSIP": "cusip"})
    keep = keep.sort_values(["deal", "cls", "month"]).round({"price": 3, "coupon": 4, "life": 2, "yield_pct": 3, "spread_bp": 1})
    market.PANEL.parent.mkdir(parents=True, exist_ok=True)
    keep.to_csv(market.PANEL, index=False)
    return market.load_panel()


def chart(by_year: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=200)
    colours = {"AA over junior AAA": BLUE, "Single-A over junior AAA": ORANGE}
    for label, colour in colours.items():
        part = by_year[by_year["step"] == label]
        ax.plot(part["year"], part["median_gap_bp"], color=colour, linewidth=2, marker="o", markersize=4)
        ax.annotate(label, (part["year"].iloc[-1], part["median_gap_bp"].iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.2, color=INK, fontweight="bold")
    ax.set_xlim(by_year["year"].min() - 0.2, by_year["year"].max() + 2.2)
    ax.set_ylim(0, None)
    ax.set_xticks(sorted(by_year["year"].unique()))
    ax.set_ylabel("Extra spread, basis points", fontsize=7, color=SECONDARY)
    ax.tick_params(axis="both", labelsize=7, colors=SECONDARY, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--download", type=Path, help="folder for the quarterly extracts; downloads what is missing and rebuilds the panel")
    args = parser.parse_args()
    pd.set_option("display.width", 220)
    panel = build_panel(args.download) if args.download else market.load_panel()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Panel: {len(panel):,} class-months, {panel['cusip'].nunique():,} classes, {panel['deal'].nunique():,} deals, {panel['month'].min()} to {panel['month'].max()}")

    # 1. spread levels of ten-year deals in their first two years, by class and year, as a check against known market levels
    new = panel[(panel["term"] == 10) & (panel["life"] >= 8.0)].copy()
    new["year"] = new["month"].dt.year
    levels = new[new["kind"].isin(["AS", "B", "C", "D"])].groupby(["year", "kind"])["spread_bp"].median().unstack().round(0)
    senior = market.last_senior(new).assign(year=lambda d: d["month"].dt.year).groupby("year")["spread_bp"].median().round(0)
    levels.insert(0, "last senior", senior)
    print("\n1. Median spread over Treasuries of classes of ten-year deals with eight years or more to run, bp")
    print(levels.to_string())
    levels.to_csv(OUT / "spread_levels_by_year.csv")

    # 2. the gap between two classes of the same deal in the same month
    gaps = market.steps(panel)
    gaps = gaps[(gaps["life"] >= 2.0) & gaps["gap_bp"].between(-300, 1500)]
    gaps["year"] = gaps["month"].dt.year
    overall = gaps.groupby("step")["gap_bp"].agg(median="median", low=lambda s: s.quantile(0.25), high=lambda s: s.quantile(0.75), pairs="size").round(0)
    overall["deals"] = gaps.groupby("step")["deal"].nunique()
    print("\n2. Extra spread of the lower class over the higher, same deal and month, bp (median and middle half)")
    print(overall.to_string())
    by_year = gaps.groupby(["step", "year"]).agg(median_gap_bp=("gap_bp", "median"), pairs=("gap_bp", "size"), deals=("deal", "nunique")).round(1).reset_index()
    print(by_year.pivot(index="year", columns="step", values="median_gap_bp").round(0).to_string())
    by_year.to_csv(OUT / "class_gaps_by_year.csv", index=False)
    near_par = gaps[gaps["price"].between(95, 105) & gaps["price_lower"].between(95, 105)].groupby("step")["gap_bp"].median().round(0)
    recent = gaps[gaps["year"] >= 2025].groupby("step")["gap_bp"].median().round(0)
    print("near par only:", near_par.to_dict(), "| 2025 on:", recent.to_dict())

    # 3. what each step has cost: defaults over ten years in the record, and the expected loss they imply
    record = rec.load()
    chance = {kind: rec.chance(record, rating) for kind, rating in RATING_OF.items()}
    hurdles = capital.Hurdles(record)
    rows = []
    for upper, lower, label in market.STEPS:
        paid = float(overall.loc[label, "median"])
        extra_defaults = chance[upper].mean - chance[lower].mean
        rows.append({"step": label, "paid_bp": paid, "defaults_upper_pct": chance[upper].mean, "defaults_lower_pct": chance[lower].mean, "extra_defaults_pct": extra_defaults,
                     "loss_on_default_that_uses_up_the_pay_pct": 100.0 * paid * capital.WINDOW / (100.0 * extra_defaults) if extra_defaults > 0 else float("nan")})
    cost = pd.DataFrame(rows).set_index("step").round(1)
    print("\n3. What the market pays for each step, and what the step has cost in the record")
    print(cost.to_string())
    cost.to_csv(OUT / "paid_against_cost.csv")

    chart(by_year[by_year["year"] >= 2020], OUT / "class_gaps_by_year.png")
    summary = {"class_months": int(len(panel)), "classes": int(panel["cusip"].nunique()), "deals": int(panel["deal"].nunique()), "first": str(panel["month"].min()), "last": str(panel["month"].max()),
               "gaps": overall.reset_index().to_dict("records"), "gaps_near_par": near_par.to_dict(), "gaps_2025_on": recent.to_dict(),
               "paid_against_cost": cost.reset_index().to_dict("records"), "corporate_expected_loss_bp": hurdles.corporate_loss,
               "corporate_spread_7y_bp": {k: hurdles.spread(k, 7.0) for k in rec.LETTERS}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
