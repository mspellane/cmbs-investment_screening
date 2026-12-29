"""Tie-out of a deal on file: its prospectus tables, every trustee statement on file, and any loans it has liquidated.

    python run_cmbs_tieout.py bnk47            # print the comparison
    python run_cmbs_tieout.py bnk9
    python run_cmbs_tieout.py bnk9 --csv DIR   # also write class cash flows per prepayment speed
"""
import argparse
from pathlib import Path

import pandas as pd

from cmbs import analytics, library
from cmbs.report import rounded

CPPS = (0, 25, 50, 75, 100)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("deal", choices=sorted(library.DEALS))
    parser.add_argument("--csv", type=Path, help="directory for class cash flow CSVs")
    args = parser.parse_args()
    pd.set_option("display.width", 220)
    key = args.deal

    deal, tape = library.load(key)
    print(f"{deal.name}: {len(tape)} loans, cut-off balance ${tape['cutoff_balance'].sum():,.0f}")
    checks = library.tie_out_summary(key, CPPS)
    runs = checks["runs"]

    summary_file = library.files(key).path("prospectus_certificate_summary.csv")
    if summary_file.exists():
        summary = pd.read_csv(summary_file).set_index("class")
        base = analytics.summary(runs[0][1]).set_index("class")
        table = pd.DataFrame({"rate_model_pct": (100 * base["initial_rate"]).round(4), "rate_prospectus": summary["approx_initial_pass_through_rate"],
                              "wal_model": base["wal_years"].round(2), "wal_prospectus": summary["wal_years"],
                              "window_model": base["window"], "window_prospectus": summary["expected_principal_window"]}).loc[list(deal.classes)]
        print("\nBase case (0% CPP) against the prospectus certificate summary")
        print(table.to_string())

    print("\nAgainst the prospectus, across 0/25/50/75/100% CPP")
    print(f"  weighted average life: largest gap {checks['life_gap_years']:.4f} years over {checks['life_values']} values (printed to 0.01)")
    print(f"  decrement tables: {checks['decrement_matched']} of {checks['decrement_cells']} cells match")
    print(f"  price/yield tables: largest gap {checks['yield_gap_points']:.4f} points of yield over {checks['yield_values']} values")

    replay = checks["replay"]
    print(f"\nReplay of the {checks['statement_month']} distribution against the trustee statement")
    print(replay[["rate_model_pct", "rate_statement_pct", "interest_model", "interest_statement", "principal_model", "principal_statement", "loss_model", "loss_statement",
                  "shortfall_model", "shortfall_statement"]].round(6).to_string())

    monthly = checks["history"]
    print(f"\nEvery statement on file, {checks['history_first']} to {checks['history_last']}: {checks['history_months']} months, each re-run from its opening position")
    print("  largest gap in any month:", ", ".join(f"{item} {'%.6f points' % gap if item == 'rate' else '$%.2f' % gap}" for item, gap in checks["history_gap"].items()))
    moved = monthly[monthly["loss_reported"].abs() > 0.005]
    if len(moved):
        print(f"  {len(moved)} months with principal written off or written back, ${checks['history_losses']:,.2f} in all:")
        print(moved.round(2).to_string())
    print("  carried forward in one run, gap at the last month:", ", ".join(f"{item} ${gap:.2f}" for item, gap in checks["carried_gap"].items()))

    print(f"\nLoan balances {checks['months_since_cutoff']} months after the cut-off date, model against the servicer")
    print(f"  {checks['loans_on_schedule']} of {checks['loans_outstanding']} loans outstanding are on their original schedule: largest gap ${checks['loan_balance_gap_largest']:.2f}; "
          f"together ${checks['loan_balance_gap_pool']:.2f}")

    sold = library.workouts(key)
    if len(sold):
        print("\nLoans liquidated at a loss: the trustee's figures, and the engine's from the dates and the sale proceeds alone")
        shown = sold.assign(sold=sold["sold"].dt.strftime("%Y-%m"))[["name", "sold", "months", "balance", "proceeds", "costs_reported", "costs_engine", "withheld_reported",
                                                                     "withheld_engine", "loss_reported", "loss_after_adjustments", "loss_engine", "loss_rule"]]
        print(rounded(shown, 0).T.to_string())
        cut = library.appraisal_reductions(key).groupby("pros_id").agg(months=("month", "size"), reported=("withheld", "sum"), rule=("rule", "sum"))
        cut["gap_pct"] = 100.0 * (cut["rule"] / cut["reported"] - 1.0)
        print("\nInterest withheld under appraisal reductions: reported, and by the engine's rule")
        print(cut.round(2).to_string())

    if args.csv:
        args.csv.mkdir(parents=True, exist_ok=True)
        for cpp, (pool, result) in runs.items():
            result.classes.to_csv(args.csv / f"{key}_classes_cpp{cpp}.csv", index=False)
            pool.pool_frame().to_csv(args.csv / f"{key}_pool_cpp{cpp}.csv", index=False)
        print(f"\nWrote cash flows to {args.csv}")


if __name__ == "__main__":
    main()
