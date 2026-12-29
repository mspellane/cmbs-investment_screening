"""The monthly trustee statement (Form 10-D, Exhibit 99.1) as tables.

Reads the layout Computershare has used as certificate administrator since late 2021: what each class was paid and
is still owed, the trust's cash collected and paid out, and the loan-level detail of delinquencies, appraisal
reductions, liquidations and the interest the trust went short of.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from lxml import html as lhtml

from . import filings

DISTRIBUTION = ["class", "cusip", "pass_through_rate_pct", "original_balance", "beginning_balance", "principal_distribution", "interest_distribution", "prepayment_penalties",
                "realized_losses", "total_distribution", "ending_balance", "current_credit_support_pct", "original_credit_support_pct"]
INTEREST = ["class", "accrual_period", "accrual_days", "prior_interest_shortfalls", "accrued_certificate_interest", "net_aggregate_prepayment_interest_shortfall",
            "distributable_certificate_interest", "interest_shortfalls_paybacks", "payback_of_prior_realized_losses", "additional_interest_distribution_amount",
            "interest_distribution_recon", "cumulative_interest_shortfalls"]
LIQUIDATED = ["beginning_balance", "appraised_value", "gross_proceeds", "fees_advances_expenses", "net_proceeds", "net_proceeds_for_distribution", "realized_loss",
              "current_adjustment", "cumulative_adjustment", "loss_with_adjustment"]
SHORTFALL = ["deferred_interest_adjustments", "deferred_interest_collected", "special_servicing_fee", "liquidation_fee", "workout_fee", "aser", "prepayment_interest_shortfall",
             "nonrecoverable_interest", "interest_on_advances", "advances_reimbursed_from_interest", "other_shortfalls", "modified_interest_reduction"]
LOAN_PART_2 = ["fiscal_noi", "recent_noi", "noi_start", "noi_end", "appraisal_reduction_date", "appraisal_reduction_amount", "cumulative_aser", "current_advances",
               "cumulative_advances", "servicer_advances", "nra_wodra_from_principal"]
NUMBER = re.compile(r"^\(?-?[\d,]*\.?\d+\)?%?$")
DATE = re.compile(r"^\d\d/\d\d/\d\d$")


@dataclass
class Statement:
    distribution_date: pd.Timestamp
    classes: pd.DataFrame          # one row per class: balances, payments, losses, interest owed
    funds: pd.Series               # cash collected and paid out, by line; a label on both sides carries its side in brackets
    loans: pd.DataFrame            # per loan: scheduled interest and principal, balances, appraisal reduction, advances
    delinquent: pd.DataFrame       # loans behind on payments
    liquidated: pd.DataFrame       # every loan liquidated to date
    shortfalls: pd.DataFrame       # per loan: what the trust's interest went short of this month, and why


def _number(text: str) -> float | None:
    text = text.strip().replace(",", "").replace("%", "").replace("$", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        return -float(text[1:-1]) if negative else float(text)
    except ValueError:
        return None


def _date(text: str):
    return pd.to_datetime(text, format="%m/%d/%y", errors="coerce") if DATE.match(text) else pd.NaT


def _tables(path: str | Path) -> dict[str, list[list[list[str]]]]:
    """Title -> the tables under it, each a list of rows of non-empty cells."""
    root = lhtml.fromstring(filings.read_bytes(path))
    out: dict[str, list] = {}
    for table in root.xpath("//table"):
        rows = []
        for tr in table.xpath(".//tr"):
            cells = [re.sub(r"\s+", " ", td.text_content().replace("\xa0", " ")).strip() for td in tr.xpath("./td|./th")]
            cells = [c for c in cells if c]
            if cells:
                rows.append(cells)
        if rows:
            out.setdefault(rows[0][0], []).append(rows)
    return out


def _rows(tables: dict, title: str) -> list[list[str]]:
    return [row for name, group in tables.items() if name.startswith(title) for table in group for row in table[1:]]


def read(path: str | Path) -> Statement:
    tables = _tables(path)
    header = " ".join(" ".join(row) for group in tables.get("Distribution Date:", []) for row in group)
    found = re.search(r"Distribution Date:\s*(\d\d/\d\d/\d\d)", header) or re.search(r"(\d\d/\d\d/\d\d)", header)
    if found is None:
        raise ValueError(f"{path}: no distribution date found; is this a Computershare statement?")
    distribution = pd.to_datetime(found.group(1), format="%m/%d/%y")

    # what each class was paid
    rows, notional = [], False
    for row in _rows(tables, "Certificate Distribution Detail"):
        if row[0].startswith("Regular SubTotal"):
            notional = True
        if len(row) >= 11 and re.match(r"^[0-9A-Z]{9}$", row[1]):
            values = [_number(v) for v in row[2:]] + [None, None]
            rows.append(dict(zip(DISTRIBUTION, [row[0].rstrip("*"), row[1]] + values[:11])) | {"is_notional": notional})
    classes = pd.DataFrame(rows).set_index("class")
    interest = []
    for row in _rows(tables, "Certificate Interest Reconciliation Detail"):
        if len(row) == len(INTEREST) and row[0] in classes.index:
            interest.append(dict(zip(INTEREST, [row[0], row[1]] + [_number(v) for v in row[2:]])))
    classes = classes.join(pd.DataFrame(interest).set_index("class"))
    classes.insert(0, "distribution_date", distribution)

    # cash in and out: label followed by an amount; a label on both sides is the collected one first
    funds: dict[str, float] = {}
    for row in _rows(tables, "Bond / Collateral Reconciliation - Cash Flows"):
        for label, amount in zip(row, row[1:]):
            if NUMBER.match(amount) and not NUMBER.match(label):
                key = label if label not in funds else f"{label} [distributed]"
                funds[key] = _number(amount)

    # loan detail, two parts
    part_1, part_2 = {}, {}
    for row in _rows(tables, "Mortgage Loan Detail (Part 1)"):
        if not re.match(r"^\d+[A-Z]?$", row[0]) or len(row) < 9:
            continue
        at = next((i for i, v in enumerate(row) if v.endswith("%")), None)      # the rate; interest, principal and adjustments follow it
        if at is None:
            continue
        dates = [v for v in row if DATE.match(v)]
        amounts = [_number(v) for v in row[at + 4:] if NUMBER.match(v)]              # the two balances, beginning then ending
        part_1[row[0]] = {"loan_number": row[1], "rate_pct": _number(row[at]), "scheduled_interest": _number(row[at + 1]), "scheduled_principal": _number(row[at + 2]),
                          "principal_adjustments": _number(row[at + 3]), "beginning_balance": amounts[-2], "ending_balance": amounts[-1],
                          "maturity_date": _date(dates[0]) if dates else pd.NaT, "paid_through": _date(dates[-1]) if dates else pd.NaT}
    for row in _rows(tables, "Mortgage Loan Detail (Part 2)"):
        if not re.match(r"^\d+[A-Z]?$", row[0]) or len(row) < 12:
            continue
        values = [(_date(v) if name.endswith(("_start", "_end", "_date")) else _number(v)) for name, v in zip(LOAN_PART_2, row[1:12])]
        part_2[row[0]] = dict(zip(LOAN_PART_2, values)) | {"defeased": len(row) > 12 and "Defeas" in row[12]}
    loans = pd.DataFrame.from_dict(part_1, orient="index").join(pd.DataFrame.from_dict(part_2, orient="index"))
    loans.index.name = "pros_id"

    delinquent = []
    for row in _rows(tables, "Delinquency Loan Detail"):
        if re.match(r"^\d+[A-Z]?$", row[0]) and len(row) >= 9 and DATE.match(row[2]):
            dates = [v for v in row[9:] if DATE.match(v)]
            delinquent.append({"pros_id": row[0], "paid_through": _date(row[2]), "months_delinquent": _number(row[3]), "status": row[4], "current_advances": _number(row[5]),
                               "outstanding_advances": _number(row[6]), "servicer_advances": _number(row[7]), "actual_balance": _number(row[8]),
                               "servicing_transfer": _date(dates[0]) if dates else pd.NaT})
    liquidated = []
    for row in _rows(tables, "Historical Liquidated Loan Detail"):
        if re.match(r"^\d+[A-Z]?$", row[0]) and len(row) >= 12:
            when = re.search(r"\d\d/\d\d/\d\d", row[1])
            liquidated.append({"pros_id": row[0], "distribution_date": _date(when.group(0)) if when else pd.NaT} | dict(zip(LIQUIDATED, [_number(v) for v in row[2:12]])))
    shortfalls = []
    for row in _rows(tables, "Interest Shortfall Detail - Collateral Level"):
        if re.match(r"^\d+[A-Z]?$", row[0]) and len(row) == 1 + len(SHORTFALL):
            shortfalls.append({"pros_id": row[0]} | dict(zip(SHORTFALL, [_number(v) for v in row[1:]])))
    frame = lambda items, columns: pd.DataFrame(items, columns=columns).set_index("pros_id")
    return Statement(distribution_date=distribution, classes=classes, funds=pd.Series(funds, dtype=float), loans=loans,
                     delinquent=frame(delinquent, ["pros_id", "paid_through", "months_delinquent", "status", "current_advances", "outstanding_advances", "servicer_advances",
                                                   "actual_balance", "servicing_transfer"]),
                     liquidated=frame(liquidated, ["pros_id", "distribution_date"] + LIQUIDATED), shortfalls=frame(shortfalls, ["pros_id"] + SHORTFALL))
