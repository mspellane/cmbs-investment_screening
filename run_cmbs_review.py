"""Investment review of a deal on file as it stands today: a credit view, a valuation and a recommendation for every class.

    python run_cmbs_review.py bnk47 [--as-of 2026-12-28]
    python run_cmbs_review.py bnk9

Reads the deal's latest trustee statement and loan-level file, its statement history, the fund valuations, the
Treasury curve, the record of rated classes and the market panel kept under data/ and outputs/, runs the deal forward
from today under seven scenarios, and writes tables to outputs/cmbs_review/ and a PDF to reports/. The tables and
exhibits are the same for every deal (cmbs/review_page.py); the text particular to a deal is in cmbs/narrative_<deal>.py.
The PDF step needs Node with Playwright.
"""
from __future__ import annotations

import argparse
import importlib
from datetime import date

import pandas as pd

from cmbs import library
from cmbs.report import render
from cmbs.review_page import OUT, Page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("deal", choices=sorted(library.DEALS))
    parser.add_argument("--as-of", type=date.fromisoformat, default=date(2026, 12, 28), help="date of the review; prices settle two days later")
    parser.add_argument("--no-pdf", action="store_true", help="write the tables and the HTML page only")
    args = parser.parse_args()
    narrative = importlib.import_module(f"cmbs.narrative_{args.deal}")
    page = Page(args.deal, args.as_of)
    narrative.write(page)
    path = OUT / f"{args.deal}_investment_review.html"
    path.write_text(page.html())
    print(f"Wrote {path}")
    summary = pd.read_csv(page.path("classes.csv"))
    pd.set_option("display.width", 240)
    print(summary[["class", "price", "yield_pct", "spread_bp", "chance_pct", "loss_if_default_pct", "expected_loss_bp", "hurdle_bp", "margin_over_hurdle_bp", "good_use", "view",
                   "recommendation"]].round(1).to_string(index=False))
    if not args.no_pdf:
        pdf = library.ROOT / "reports" / narrative.PDF
        render(path, pdf, narrative.FOOTER)
        print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
