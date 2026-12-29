"""Loan tapes from the loan-level files every CMBS trust files with the SEC (Form ABS-EE, Exhibit 102).

One schema covers every deal issued since late 2016, at offering and every month after, so a tape built from it needs
no deal-specific parsing. A tape can be taken at two points: as the loans stood at securitization, to check the engine
against a prospectus, or as they stand in a monthly report, to project a seasoned deal forward from today.

A loan can appear as several notes (one per seller of a split loan) and several properties; they are added up here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree

NAMESPACE = "http://www.sec.gov/edgar/document/absee/cmbs/assetdata"
ACCRUAL = {"1": "30/360", "2": "Actual/365", "3": "Actual/360", "4": "Actual/Actual", "5": "Actual/366", "6": "Simple", "7": "78s"}
PROPERTY = {"MF": "Multifamily", "RT": "Retail", "HC": "Health Care", "IN": "Industrial", "WH": "Warehouse", "MH": "Manufactured Housing", "OF": "Office", "MU": "Mixed Use",
            "LO": "Hospitality", "SS": "Self Storage", "SE": "Securities", "CH": "Cooperative Housing", "ZZ": "Missing", "98": "Other"}
STATUS = {"0": "Current", "A": "In grace period", "B": "Under 30 days late", "1": "30 to 59 days late", "2": "60 to 89 days late", "3": "90 days or more late",
          "4": "Past maturity, paying", "5": "Past maturity, not paying"}
WHOLE = 0.985    # a trust share computed above this is a loan held whole (the coverage ratio is filed to two decimals)
SUMMED = ["originalLoanAmount", "scheduledPrincipalBalanceSecuritizationAmount", "reportPeriodBeginningScheduleLoanBalanceAmount", "reportPeriodEndScheduledLoanBalanceAmount",
          "reportPeriodEndActualBalanceAmount", "totalScheduledPrincipalInterestDueAmount", "scheduledInterestAmount", "scheduledPrincipalAmount", "unscheduledPrincipalCollectedAmount",
          "periodicPrincipalAndInterestPaymentSecuritizationAmount", "totalPrincipalInterestAdvancedOutstandingAmount", "totalTaxesInsuranceAdvancesOutstandingAmount",
          "otherExpensesAdvancedOutstandingAmount", "realizedLossToTrustAmount", "otherPrincipalAdjustmentAmount", "otherInterestAdjustmentAmount"]
PROPERTY_SUMMED = ["prop_valuationSecuritizationAmount", "prop_mostRecentValuationAmount", "prop_netCashFlowFlowSecuritizationAmount", "prop_mostRecentNetCashFlowAmount",
                   "prop_netOperatingIncomeSecuritizationAmount", "prop_mostRecentNetOperatingIncomeAmount", "prop_mostRecentDebtServiceAmount"]


def read(path: str | Path) -> pd.DataFrame:
    """One row per <assets> element: a note, or a property of a loan with several. Property fields carry a `prop_` prefix."""
    root = etree.fromstring(Path(path).read_bytes(), etree.XMLParser(resolve_entities=False, no_network=True))
    if etree.QName(root).namespace != NAMESPACE:
        raise ValueError(f"{path} is not a CMBS asset data file")
    rows = []
    for asset in root:
        row = {}
        for child in asset:
            name = etree.QName(child).localname
            if name == "property":
                for field in child:
                    row["prop_" + etree.QName(field).localname] = (field.text or "").strip() or None
            else:
                row[name] = (child.text or "").strip() or None
        rows.append(row)
    frame = pd.DataFrame(rows)
    for column in frame.columns:
        if column.endswith(("Amount", "Percentage", "percentage", "Number")) and column not in ("assetNumber", "assetTypeNumber"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        elif column.endswith("Date"):
            frame[column] = pd.to_datetime(frame[column], format="%m-%d-%Y", errors="coerce")
    frame["loan_id"] = pd.to_numeric(frame["assetNumber"].str.extract(r"^(\d+)")[0], errors="coerce").astype("Int64")
    frame["is_note"] = frame["originalLoanAmount"].notna()
    return frame


KEPT_CAPITAL = {"BWI", "MHP", "AAA", "II", "III", "IV", "LLC", "US", "USA", "NYC", "CA", "TX", "FL", "NY", "NJ", "W", "E", "N", "S", "SE", "SW", "NE", "NW"}

SMALL = {"At", "Of", "And", "The", "In", "On"}


def _name(text: str) -> str:
    """A property name filed in capitals, in ordinary capitalisation; names already in mixed case are left alone."""
    if text != text.upper():
        return text
    words = [word if word.strip(",.-") in KEPT_CAPITAL else word.title() for word in text.split()]
    return " ".join(word.lower() if k and word in SMALL else word for k, word in enumerate(words))


def _fraction(series: pd.Series) -> pd.Series:
    """Rates are filed as 0.0635 by some servicers and 6.35 by others."""
    return series.where(series < 0.25, series / 100.0)


def loans(assets: pd.DataFrame) -> pd.DataFrame:
    """One row per loan: note amounts added up, loan terms from the first note, property figures added across properties."""
    notes = assets[assets["is_note"]]
    first = notes.groupby("loan_id").first()
    out = first.copy()
    for column in SUMMED:
        if column in notes:
            out[column] = notes.groupby("loan_id")[column].sum(min_count=1)
    # property figures: the note row carries the loan's total when it has one; if not, the properties are added up
    properties = assets[~assets["is_note"]]
    for column in PROPERTY_SUMMED:
        if column not in assets:
            continue
        own = first[column] if column in first else pd.Series(np.nan, index=first.index)
        added = properties.groupby("loan_id")[column].sum(min_count=1).reindex(first.index)
        out[column] = own.where(own.notna(), added)
    out["properties"] = properties.groupby("loan_id").size().reindex(first.index).fillna(1).astype(int)
    out["notes"] = notes.groupby("loan_id").size()
    return out


def level_payment(balance: float, rate: float, months: int) -> float:
    """Monthly payment that repays `balance` over `months` at `rate` a year, on a 30/360 schedule."""
    r = rate / 12.0
    return balance * r / (1.0 - (1.0 + r) ** -months) if r > 0 else balance / months


def tape(by_loan: pd.DataFrame, first_due: tuple[int, int], basis: str = "securitization") -> pd.DataFrame:
    """The engine's loan tape with period 0 at `first_due` (year, month).

    basis "securitization": balances, rates and payments as at the cut-off date, for checking against a prospectus.
    basis "report": as they stand at the end of the report's period, for projecting forward. Loans with no balance left
    are dropped.
    """
    if basis not in ("securitization", "report"):
        raise ValueError("basis must be 'securitization' or 'report'")
    now = basis == "report"
    d = by_loan.copy()
    balance = d["reportPeriodEndScheduledLoanBalanceAmount"] if now else d["scheduledPrincipalBalanceSecuritizationAmount"]
    d = d[balance.fillna(0.0) > 0.5]
    balance = balance.loc[d.index]
    rate_now = d["reportPeriodInterestRatePercentage"] if now else d["interestRateSecuritizationPercentage"]
    rate = _fraction(rate_now.where(rate_now.fillna(0.0) > 0.0, d["originalInterestRatePercentage"]))
    # fees are a few basis points: a filed 0.09 is 0.09%, not 9%
    filed_fee = d["servicerTrusteeFeeRatePercentage"].fillna(0.0) if "servicerTrusteeFeeRatePercentage" in d else pd.Series(0.0, index=d.index)
    fee = filed_fee.where(filed_fee < 0.005, filed_fee / 100.0)
    due = first_due[0] * 12 + first_due[1] - 1                           # month index of period 0
    month = lambda dates: dates.dt.year * 12 + dates.dt.month - 1
    first_payment = month(d["firstLoanPaymentDueDate"])
    # a loan with an anticipated repayment date is taken to repay on it, as prospectuses assume
    # (monthly files drop the date itself: an unmodified loan whose maturity lies beyond its original term has one, at the end of that term)
    term_end = first_payment + d["originalTermLoanNumber"].fillna(0).astype(int) - 1
    modified = d["modifiedIndicator"].astype(str).str.lower().eq("true") if "modifiedIndicator" in d else pd.Series(False, index=d.index)
    stated = month(d["hyperAmortizingDate"]) if "hyperAmortizingDate" in d else pd.Series(np.nan, index=d.index)
    implied = term_end.where((month(d["maturityDate"]) > term_end) & ~modified)
    anticipated = stated.where(stated.notna(), implied)
    maturity = anticipated.where(anticipated.notna(), month(d["maturityDate"])).astype(int)
    repay_date = pd.to_datetime({"year": maturity // 12, "month": maturity % 12 + 1, "day": d["firstLoanPaymentDueDate"].dt.day.clip(upper=28)})
    seasoning = (due - first_payment).clip(lower=0)
    rem_term = (maturity - due + 1).clip(lower=1)                        # a loan past its maturity is due in the first period
    io_total = d["originalInterestOnlyTermNumber"].fillna(0)
    rem_io = (io_total - seasoning).clip(lower=0)
    amort_total = d["originalAmortizationTermNumber"].fillna(0)
    amortizing = (amort_total > 0) & (io_total < d["originalTermLoanNumber"])
    rem_amort = np.where(amortizing, (amort_total - (seasoning - io_total).clip(lower=0)).clip(lower=1), 0)

    # the amortising payment: the filed payment once the loan is amortising; a level payment over the amortisation term while it is still interest-only
    filed = d["totalScheduledPrincipalInterestDueAmount"] if now else d["periodicPrincipalAndInterestPaymentSecuritizationAmount"]
    computed = pd.Series([level_payment(b, r, int(n)) if n > 0 else 0.0 for b, r, n in zip(balance, rate, amort_total)], index=d.index)
    in_io = rem_io > 0
    payment = pd.Series(np.where(amortizing, np.where(in_io | filed.isna() | (filed <= 0), computed, filed), 0.0), index=d.index)

    out = pd.DataFrame({
        "loan_id": d.index.astype(int),
        "name": d["prop_propertyName"].fillna("").map(_name),
        "property_type": d["prop_propertyTypeCode"].map(PROPERTY).fillna("Other"),
        "cooperative": d["prop_propertyTypeCode"].eq("CH"),
        "original_balance": d["originalLoanAmount"],
        "cutoff_balance": balance,
        "rate": rate,
        "admin_fee_rate": fee,
        "monthly_pi": payment,
        "accrual": d["interestAccrualMethodCode"].astype(str).str.replace(".0", "", regex=False).map(ACCRUAL).fillna("Unknown"),
        "orig_term": d["originalTermLoanNumber"],
        "rem_term": rem_term.astype(int),
        "orig_io_months": io_total.astype(int),
        "rem_io_months": rem_io.astype(int),
        "orig_amort": amort_total.astype(int),
        "rem_amort": np.asarray(rem_amort, dtype=int),
        "seasoning": seasoning.astype(int),
        "first_payment_date": d["firstLoanPaymentDueDate"],
        "maturity_date": repay_date,
        "final_maturity_date": d["maturityDate"],
        "ard": anticipated.notna(),
        "lockout_end": d.get("prepaymentLockOutEndDate"),
        "yield_maintenance_end": d.get("yieldMaintenanceEndDate"),
        "premium_end": d.get("prepaymentPremiumsEndDate"),
        "uw_ncf": d["prop_netCashFlowFlowSecuritizationAmount"],
        "uw_ncf_dscr": d.get("prop_debtServiceCoverageNetCashFlowSecuritizationPercentage"),
        "appraised_value": d["prop_valuationSecuritizationAmount"],
        "defeased": d.get("prop_DefeasedStatusCode", pd.Series("", index=d.index)).isin(["F", "P"]),
    }).reset_index(drop=True)
    # call protection, in payments from the first payment date: a payment is protected if it falls due on or before the
    # last dated restriction
    first_month, due_day = month(out["first_payment_date"]), out["first_payment_date"].dt.day
    for name, columns in (("cpp", ["lockout_end", "yield_maintenance_end", "premium_end"]), ("cpy", ["lockout_end", "yield_maintenance_end"])):
        ends = pd.concat([out[c] for c in columns if out[c] is not None], axis=1).max(axis=1)
        count = month(ends) - first_month + (due_day <= ends.dt.day).astype(int)
        out[f"protected_payments_{name}"] = count.clip(lower=0).fillna(0).astype(int)
    out["maturity_balance"] = balloon(out, first_due)
    # debt yield on the balloon needs the whole loan's balance, which the file does not give; coverage and the loan's own
    # payment give the same ratio: net cash flow / balance = coverage x annual debt service / balance
    service = np.where(out["rem_amort"] > 0, 12.0 * out["monthly_pi"], out["cutoff_balance"] * out["rate"] * 365.0 / 360.0)
    out["uw_ncf_debt_yield"] = (out["uw_ncf_dscr"] * service / out["cutoff_balance"]).where(out["uw_ncf_dscr"].notna() & (out["uw_ncf_dscr"] > 0))
    # the same two figures give the trust's share of a loan split with other holders: its debt service over the whole loan's
    share = (service * out["uw_ncf_dscr"] / out["uw_ncf"]).where((out["uw_ncf"] > 0) & (out["uw_ncf_dscr"] > 0))
    out["trust_share"] = share.where(share < WHOLE, 1.0).fillna(1.0).clip(upper=1.0)
    return out


def balloon(tape_: pd.DataFrame, first_due: tuple[int, int]) -> pd.Series:
    """Balance due at maturity, from the loan engine's own schedule."""
    from .loans import project_pool

    regular = tape_[tape_["accrual"] == "Actual/360"]
    out = tape_["cutoff_balance"].astype(float).copy()
    if len(regular):
        pool = project_pool(regular, first_due)
        last = regular["rem_term"].to_numpy(int) - 1
        out.loc[regular.index] = pool.begin_balance[np.arange(len(regular)), last] - np.where(regular["rem_amort"].to_numpy() > 0, 0.0, 0.0)
        # the balloon is what is left at the start of the last period less that period's amortisation: the engine pays it as scheduled principal
        out.loc[regular.index] = pool.scheduled_principal[np.arange(len(regular)), last]
    return out
