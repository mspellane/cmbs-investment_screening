"""Collect a deal's monthly trustee statements from the SEC and save what the engine is replayed against.

    SEC_USER_AGENT="<name> <email>" python run_cmbs_history.py bnk9 --download FOLDER
    python run_cmbs_history.py bnk9 --from FOLDER
    SEC_USER_AGENT="<name> <email>" python run_cmbs_history.py bnk9 --loan-files 2026-06 2026-12

The statements themselves (about 1.5 MB a month) stay in FOLDER, outside the repository, and are read there as pages
or as zipped pages (cmbs/filings.py). What is saved in the deal's
data folder is four compact tables, one row per class, per cash line, per loan and per loan with an interest
shortfall for every month read (history_classes.csv, history_funds.csv, history_loans.csv, history_shortfalls.csv),
plus history_liquidated.csv from the latest statement.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from cmbs import filings, library, statement

sys.path.insert(0, str(library.SAMPLES))


def download(key: str, folder: Path) -> None:
    import fetch_cmbs_public_data as edgar

    cik = int(library.load(key)[0].meta["trust_cik"])
    filings = edgar.list_filings(cik)
    monthly = filings[filings["form"] == "10-D"].sort_values("filingDate")
    for row in monthly.itertuples():
        target = folder / f"10-D_{row.reportDate}_EX-99.1.htm"
        if filings.on_file(target):
            continue
        url = edgar.exhibit_url(cik, row.accessionNumber, "EX-99.1")
        if url is None:
            print(f"  {row.reportDate}: no Exhibit 99.1")
            continue
        target.write_bytes(edgar.sec_get(url).content)
        print(f"  {row.reportDate}: saved", flush=True)


def loan_files(key: str, months: list[str]) -> None:
    """Save the loan-level file (ABS-EE, Exhibit 102) for each distribution month asked for, as loans_YYYY-MM.xml in the deal's folder."""
    import fetch_cmbs_public_data as edgar

    cik = int(library.load(key)[0].meta["trust_cik"])
    filings = edgar.list_filings(cik)
    filed = filings[filings["form"].isin(["ABS-EE", "ABS-EE/A"])].sort_values("filingDate")
    for month in months:
        rows = filed[filed["reportDate"].str.startswith(month)]
        if rows.empty:
            print(f"  {month}: no loan-level filing")
            continue
        row = rows.iloc[-1]                               # an amended filing replaces the original
        url = edgar.exhibit_url(cik, row["accessionNumber"], "EX-102")
        (library.files(key).folder / f"loans_{month}.xml").write_bytes(edgar.sec_get(url).content)
        print(f"  {month}: saved loans_{month}.xml (filed {row['filingDate']})", flush=True)


def collect(key: str, folder: Path) -> None:
    out = library.files(key).folder
    classes, funds, loans, shortfalls, unread, last = [], [], [], [], [], None
    for path in filings.pages(folder, "10-D_*_EX-99.1.htm"):
        try:
            report = statement.read(path)
        except Exception as error:                       # an older layout, or a statement filed as an image
            unread.append((path.name, str(error)[:80]))
            continue
        month = report.distribution_date.strftime("%Y-%m")
        classes.append(report.classes.reset_index().assign(month=month))
        funds.append(report.funds.rename_axis("line_item").reset_index(name="amount").assign(month=month))
        loans.append(report.loans.reset_index().assign(month=month))
        shortfalls.append(report.shortfalls.reset_index().assign(month=month))
        last = report
    if last is None:
        raise SystemExit(f"no statement in {folder} could be read")
    keep = ["month", "distribution_date", "class", "cusip", "pass_through_rate_pct", "original_balance", "beginning_balance", "principal_distribution", "interest_distribution", "prepayment_penalties", "realized_losses",
            "ending_balance", "current_credit_support_pct", "original_credit_support_pct", "is_notional", "prior_interest_shortfalls", "accrued_certificate_interest", "interest_shortfalls_paybacks", "payback_of_prior_realized_losses",
            "cumulative_interest_shortfalls"]
    pd.concat(classes)[keep].to_csv(out / "history_classes.csv", index=False)
    pd.concat(funds)[["month", "line_item", "amount"]].to_csv(out / "history_funds.csv", index=False)
    keep = ["month", "pros_id", "rate_pct", "scheduled_interest", "scheduled_principal", "beginning_balance", "ending_balance", "paid_through", "appraisal_reduction_date",
            "appraisal_reduction_amount", "cumulative_aser", "current_advances", "cumulative_advances", "servicer_advances", "defeased"]
    pd.concat(loans)[keep].to_csv(out / "history_loans.csv", index=False)
    last.liquidated.reset_index().to_csv(out / "history_liquidated.csv", index=False)
    short = pd.concat(shortfalls)
    short[["month", "pros_id"] + statement.SHORTFALL].to_csv(out / "history_shortfalls.csv", index=False)
    months = sorted({c["month"].iloc[0] for c in classes})
    print(f"{key}: {len(months)} statements read, {months[0]} to {months[-1]}; {len(unread)} not readable")
    for name, why in unread[:5]:
        print("   ", name, "|", why)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("deal", choices=sorted(library.DEALS))
    parser.add_argument("--download", metavar="FOLDER", help="fetch every monthly statement into FOLDER, then read them")
    parser.add_argument("--from", dest="source", metavar="FOLDER", help="read statements already in FOLDER")
    parser.add_argument("--loan-files", nargs="+", metavar="YYYY-MM", help="also save the loan-level file of these distribution months in the deal's folder")
    args = parser.parse_args()
    if args.loan_files:
        loan_files(args.deal, args.loan_files)
    if args.download or args.source:
        folder = Path(args.download or args.source)
        if args.download:
            folder.mkdir(parents=True, exist_ok=True)
            download(args.deal, folder)
        collect(args.deal, folder)
