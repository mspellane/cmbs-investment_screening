"""Parse a conduit prospectus Annex A-1 (HTML, as filed on EDGAR) into a loan tape.

Annex A-1 is filed as many page-sized HTML tables. Every table repeats the same
five identifying columns and then carries a different slice of the data
columns, so the tape is rebuilt by stacking pages that share a header and
joining the slices on the loan ID.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import filings

KEY = "Loan ID Number"
ID_COLS = [
    "Loan ID Number",
    "Loan / Property Flag",
    "Footnotes (for Loan and Property Information)",
    "# of Properties",
    "Property Name",
]

# Annex A-1 header -> tape column, for the fields the cash flow engine uses.
RENAME = {
    "Loan ID Number": "loan_id",
    "Property Name": "name",
    "# of Properties": "n_properties",
    "Mortgage Loan Seller": "seller",
    "General Property Type": "property_type",
    "State": "state",
    "Original Balance ($)": "original_balance",
    "Cut-off Date Balance ($)": "cutoff_balance",
    "Maturity/ARD Balance ($)": "maturity_balance",
    "Interest Rate %": "rate",
    "Administrative Fee Rate %(2)": "admin_fee_rate",
    "Net Mortgage Rate %": "net_rate",
    "Monthly Debt Service (P&I) ($)": "monthly_pi",
    "Monthly Debt Service (IO) ($)": "monthly_io",
    "Amortization Type": "amort_type",
    "ARD Loan (Yes / No)": "ard",
    "Interest Accrual Method": "accrual",
    "Original Interest-Only Period (Mos.)": "orig_io_months",
    "Remaining Interest-Only Period (Mos.)": "rem_io_months",
    "Original Term To Maturity / ARD (Mos.)": "orig_term",
    "Remaining Term To Maturity / ARD (Mos.)": "rem_term",
    "Original Amortization Term (Mos.)": "orig_amort",
    "Remaining Amortization Term (Mos.)": "rem_amort",
    "Origination Date": "origination_date",
    "Seasoning (Mos.)": "seasoning",
    "Payment Due Date": "due_day",
    "First Payment Date": "first_payment_date",
    "First P&I Payment Date": "first_pi_date",
    "Maturity Date or Anticipated Repayment Date": "maturity_date",
    "Final Maturity Date": "final_maturity_date",
    "Prepayment Provision": "prepay_provision",
    "Underwritten Net Operating Income ($)": "uw_noi",
    "Underwritten Net Cash Flow ($)": "uw_ncf",
    "Underwritten NCF DSCR (x)": "uw_ncf_dscr",
    "Underwritten NOI Debt Yield (%)": "uw_noi_debt_yield",
    "Underwritten NCF Debt Yield (%)": "uw_ncf_debt_yield",
    "Appraised Value ($)": "appraised_value",
    "Cut-off Date LTV Ratio (%)": "cutoff_ltv",
    "LTV Ratio at Maturity / ARD (%)": "maturity_ltv",
    "Pari Passu (Y/N)": "pari_passu",
    "Whole Loan Cut-off Date Balance ($)": "whole_loan_balance",
}

NUMERIC = [
    "n_properties", "original_balance", "cutoff_balance", "maturity_balance",
    "monthly_pi", "monthly_io", "orig_io_months", "rem_io_months", "orig_term",
    "rem_term", "orig_amort", "rem_amort", "seasoning", "due_day", "uw_noi",
    "uw_ncf", "uw_ncf_dscr", "appraised_value", "whole_loan_balance",
]
PERCENT = ["rate", "admin_fee_rate", "net_rate", "uw_noi_debt_yield", "uw_ncf_debt_yield", "cutoff_ltv", "maturity_ltv"]
DATES = ["origination_date", "first_payment_date", "first_pi_date", "maturity_date", "final_maturity_date"]


def _norm(text) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def _to_number(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(r"[,$%\s]", "", regex=True)
        .replace({"NAP": np.nan, "nan": np.nan, "": np.nan, "N/A": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def read_annex_tables(path: str | Path) -> pd.DataFrame:
    """Return every Annex A-1 row (loans and properties) with all columns, as text."""
    raw_tables = pd.read_html(io.BytesIO(filings.read_bytes(path)), header=None)
    by_header: dict[tuple, list[pd.DataFrame]] = {}
    for table in raw_tables:
        table = table.dropna(how="all").dropna(axis=1, how="all")
        if table.shape[0] < 2:
            continue
        header = tuple(_norm(cell) for cell in table.iloc[0])
        if header[0] != KEY:
            continue
        body = table.iloc[1:].copy()
        body.columns = header
        by_header.setdefault(header, []).append(body)

    merged: pd.DataFrame | None = None
    for header, pages in by_header.items():
        block = pd.concat(pages, ignore_index=True)
        block[KEY] = block[KEY].map(_norm)
        if block[KEY].duplicated().any():
            raise ValueError(f"duplicate loan IDs within Annex A-1 block {header[5:8]}")
        if merged is None:
            merged = block
        else:
            new_cols = [c for c in block.columns if c not in ID_COLS]
            merged = merged.merge(block[[KEY] + new_cols], on=KEY, how="outer", validate="one_to_one")
    if merged is None:
        raise ValueError(f"no Annex A-1 tables found in {path}")
    return merged


def parse_prepay_provision(text: str) -> list[tuple[str, int]]:
    """'L(24),D(90),O(6)' -> [('L', 24), ('D', 90), ('O', 6)].

    Segment codes are kept as written (L, D, O, YM1, 'YM1/D', '1%', ...).
    """
    segments = []
    for code, months in re.findall(r"([^,()]+)\((\d+)\)", _norm(text).replace(" ", "")):
        segments.append((code, int(months)))
    if not segments:
        raise ValueError(f"unparseable prepayment provision: {text!r}")
    return segments


def protected_payments(text: str, convention: str = "CPP") -> int:
    """Number of payments (from the first payment date) before voluntary prepayment is assumed.

    CPP: protected through lockout, defeasance, yield maintenance and fixed
    penalty periods, so only the open period ('O') is prepayable.
    CPY: fixed penalty periods (e.g. '1%') are prepayable too.
    CPR: nothing is protected.
    """
    segments = parse_prepay_provision(text)
    if convention == "CPR":
        return 0
    count = 0
    for code, months in segments:
        is_open = code.upper() == "O"
        is_fixed_penalty = bool(re.fullmatch(r"[\d.]+%", code))
        if is_open or (convention == "CPY" and is_fixed_penalty):
            break
        count += months
    return count


def build_loan_tape(path: str | Path) -> pd.DataFrame:
    """One row per mortgage loan with typed cash flow fields."""
    rows = read_annex_tables(path)
    loans = rows[rows["Loan / Property Flag"].map(_norm) == "Loan"].copy()
    missing = [c for c in RENAME if c not in loans.columns]
    if missing:
        raise ValueError(f"Annex A-1 is missing expected columns: {missing}")
    tape = loans[list(RENAME)].rename(columns=RENAME)
    for col in tape.columns:
        tape[col] = tape[col].map(_norm)

    tape["loan_id"] = pd.to_numeric(tape["loan_id"]).astype(int)
    for col in NUMERIC:
        tape[col] = _to_number(tape[col])
    for col in PERCENT:
        tape[col] = _to_number(tape[col]) / 100.0
    for col in DATES:
        tape[col] = pd.to_datetime(tape[col].replace({"NAP": None, "nan": None}), format="%m/%d/%Y", errors="coerce")
    tape["ard"] = tape["ard"].str.lower().eq("yes")
    tape["pari_passu"] = tape["pari_passu"].str.lower().eq("yes")
    for col in ["orig_io_months", "rem_io_months", "orig_term", "rem_term", "orig_amort", "rem_amort", "seasoning", "due_day"]:
        tape[col] = tape[col].fillna(0).astype(int)
    for convention in ("CPP", "CPY"):
        tape[f"protected_payments_{convention.lower()}"] = tape["prepay_provision"].map(
            lambda s, c=convention: protected_payments(s, c)
        )
    return tape.sort_values("loan_id").reset_index(drop=True)
