"""Prices of conduit CMBS classes from the valuations registered funds report to the SEC (Form N-PORT data sets).

Each fund reports every holding with its value at a month-end. For conduit CMBS that gives a price for thousands of
classes, most of which never trade in public view. This module names the deal and class of each holding, turns each
price into a spread over Treasuries, and compares the classes of one deal in the same month: what the market pays to
move one step down the stack.

Two approximations. A class's remaining life is taken from the deal's year and term, with the subordinate classes and
the last senior class treated as repaying together at the deal's maturity, so a spread level is good to a few basis
points, while the gap between two classes of one deal, which share that maturity, does not depend on it. And these
are valuations, mostly from pricing services, not trades.
"""
from __future__ import annotations

import csv
import io
import os
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import library

SOURCE = "https://www.sec.gov/files/dera/data/form-n-port-data-sets/{}_nport.zip"
PANEL = library.SAMPLES / "fund_marks" / "conduit_class_months.csv"
CURVE = library.SAMPLES / "rates_direct" / "treasury_month_end_2019_2026.csv"
# shelf name as funds write it -> one label
SHELVES = [("BANK5", r"\bBANK5\b"), ("BANK", r"\bBANK\b(?! OF| AUTO)"), ("BMARK", r"\bBMARK\b|\bBENCHMARK\b"), ("WFCM", r"\bWFCM\b|WELLS FARGO COMMERCIAL"),
           ("MSBAM", r"\bMSBAM\b|MORGAN STANLEY BANK OF AMERICA"), ("MSC", r"\bMSC\b|\bMSCI\b|MORGAN STANLEY CAPITAL"), ("CGCMT", r"\bCGCMT\b|CITIGROUP COMMERCIAL"),
           ("GSMS", r"\bGSMS\b|GS MORTGAGE SEC"), ("COMM", r"\bCOMM\b"), ("JPMBB", r"\bJPMBB\b"), ("JPMDB", r"\bJPMDB\b"),
           ("JPMCC", r"\bJPMCC\b|J\.?P\.? ?MORGAN CHASE COMMERCIAL"), ("CSAIL", r"\bCSAIL\b"), ("BBCMS", r"\bBBCMS\b|BARCLAYS COMMERCIAL"),
           ("UBSCM", r"\bUBSCM\b|UBS COMMERCIAL"), ("CD", r"\bCD\b(?= 20| MORTGAGE)"), ("DBJPM", r"\bDBJPM\b"), ("CFCRE", r"\bCFCRE\b"), ("WFRBS", r"\bWFRBS\b"),
           ("CCUBS", r"\bCCUBS\b"), ("BMO", r"\bBMO\b"), ("MSWF", r"\bMSWF\b"), ("3650R", r"\b3650R\b")]
# conduit series, and those that are five-year deals
SERIES = re.compile(r"\b(20[012]\d)[- ]?(BNK\d+|5YR\d+|B\d+|V\d+|5C\d+|C\d+|NXS\d+|LC\d+|P\d+|L\d+|H\d+|HR|UBS\d+|GC\d+|GS\d+|GSA\d+|CR\d+|CCRE\d+|DC\d+|JP\d+|COR\d+|CD\d+|PF\d+|RC\d+|SG\d+|[12])\b", re.I)
PLAIN_NUMBER_SHELVES = ("MSWF",)      # the only shelf whose conduit series are plain numbers
FIVE_YEAR = re.compile(r"^(5YR\d+|5C\d+|V\d+)$", re.I)
CLASS = re.compile(r"(?:CLASS|CL\.?|SER(?:IES)? 20\d\d-\w+,?)?\s*\b(A-?SB|A-?AB|A-?S|X-?[A-Z]|A-?\d[A-Z]?|[B-H])\b\s*(?:$|[,)(]|\d\.\d|\d{1,2}/\d|144A|REGD|V/R|VAR|MTG|\bFLT\b)", re.I)
TENORS = {"1 Yr": 1.0, "2 Yr": 2.0, "3 Yr": 3.0, "5 Yr": 5.0, "7 Yr": 7.0, "10 Yr": 10.0}
RATED_FINAL_YEARS = 33      # a conduit's rated final distribution date falls about this long after it is issued
STEPS = [("AS", "senior", "Junior AAA over the last senior class"), ("B", "AS", "AA over junior AAA"), ("C", "AS", "Single-A over junior AAA"), ("C", "B", "Single-A over AA")]


def fetch_quarter(quarter: str, folder: Path) -> bool:
    """Download one quarter's data set (about 450 MB), keep the conduit CMBS holdings and what describes them, delete the rest.
    The SEC asks automated requests to carry a contact string, read here from SEC_USER_AGENT."""
    if (folder / f"{quarter}_holdings.tsv").exists():
        return True
    folder.mkdir(parents=True, exist_ok=True)
    any_shelf = re.compile("|".join(pattern for _, pattern in SHELVES), re.I)
    path = folder / f"{quarter}.zip"
    request = urllib.request.Request(SOURCE.format(quarter), headers={"User-Agent": os.environ["SEC_USER_AGENT"]})
    try:
        with urllib.request.urlopen(request, timeout=900) as reply, open(path, "wb") as out:
            while block := reply.read(1 << 22):
                out.write(block)
    except urllib.error.HTTPError:
        path.unlink(missing_ok=True)
        return False
    csv.field_size_limit(1 << 30)
    with zipfile.ZipFile(path) as z:
        find = lambda part: next(n for n in z.namelist() if part in n.upper())
        keep, holdings, reports = [], set(), set()
        with z.open(find("FUND_REPORTED_HOLDING")) as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), delimiter="\t", quoting=csv.QUOTE_NONE)
            head = next(reader)
            col = {c: i for i, c in enumerate(head)}
            for row in reader:
                if len(row) < len(head) or not row[col["ASSET_CAT"]].startswith("ABS"):
                    continue
                text = row[col["ISSUER_NAME"]] + " | " + row[col["ISSUER_TITLE"]]
                if any_shelf.search(text) and SERIES.search(text):
                    keep.append(row); holdings.add(row[col["HOLDING_ID"]]); reports.add(row[col["ACCESSION_NUMBER"]])
        with open(folder / f"{quarter}_holdings.tsv", "w", newline="") as out:
            csv.writer(out, delimiter="\t").writerows([head] + keep)
        for part, key, wanted in (("DEBT_SECURITY.", "HOLDING_ID", holdings), ("SUBMISSION", "ACCESSION_NUMBER", reports)):
            with z.open(find(part)) as f, open(folder / f"{quarter}_{part.strip('.').lower()}.tsv", "w", newline="") as out:
                reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), delimiter="\t", quoting=csv.QUOTE_NONE)
                head = next(reader)
                i = head.index(key)
                writer = csv.writer(out, delimiter="\t")
                writer.writerow(head)
                writer.writerows(row for row in reader if len(row) > i and row[i] in wanted)
    path.unlink()
    return True


def _shelf(text: str) -> str | None:
    for label, pattern in SHELVES:
        if re.search(pattern, text, re.I):
            return label
    return None


def _class(title: str, series_end: int) -> str | None:
    """The class named after the series in a fund's title for the holding, without hyphens. None if the title names none."""
    tail = title[series_end:]
    found = CLASS.search(tail + " ")
    return found.group(1).upper().replace("-", "") if found else None


def read_quarter(folder: Path, quarter: str) -> pd.DataFrame:
    """One quarter's conduit holdings with report date, coupon and legal final maturity."""
    holdings = pd.read_csv(folder / f"{quarter}_holdings.tsv", sep="\t", dtype=str, quoting=3, on_bad_lines="skip")
    reports = pd.read_csv(folder / f"{quarter}_submission.tsv", sep="\t", dtype=str, quoting=3)[["ACCESSION_NUMBER", "REPORT_DATE"]]
    debt = pd.read_csv(folder / f"{quarter}_debt_security.tsv", sep="\t", dtype=str, quoting=3)[["HOLDING_ID", "MATURITY_DATE", "ANNUALIZED_RATE"]]
    out = holdings.merge(reports, on="ACCESSION_NUMBER", how="left").merge(debt, on="HOLDING_ID", how="left")
    out["quarter"] = quarter
    return out


def name_holdings(raw: pd.DataFrame) -> pd.DataFrame:
    """Deal and class of each holding. A security's deal and class are the commonest reading across every fund's title for
    its CUSIP; titles that name no class are given the class other funds name for the same CUSIP."""
    text = (raw["ISSUER_NAME"].fillna("") + " | " + raw["ISSUER_TITLE"].fillna("")).str.upper()
    rows = []
    for line in text:
        shelf, series = _shelf(line), SERIES.search(line)
        if shelf is None or series is None or (series.group(2) in "12" and shelf not in PLAIN_NUMBER_SHELVES):
            rows.append((None, None, None, None))
            continue
        # the class is named after the last mention of the series
        last = list(SERIES.finditer(line))[-1]
        rows.append((shelf, int(series.group(1)), series.group(2).upper(), _class(line, last.end())))
    named = pd.DataFrame(rows, columns=["shelf", "vintage", "series", "class_read"], index=raw.index)
    out = pd.concat([raw, named], axis=1)
    out = out[out["shelf"].notna() & out["ISSUER_CUSIP"].str.len().eq(9)].copy()
    commonest = lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None
    by_cusip = out.groupby("ISSUER_CUSIP").agg(shelf=("shelf", commonest), vintage=("vintage", commonest), series=("series", commonest), cls=("class_read", commonest))
    out = out.drop(columns=["shelf", "vintage", "series", "class_read"]).join(by_cusip, on="ISSUER_CUSIP")
    out["deal"] = out["shelf"] + " " + out["vintage"].astype(int).astype(str) + "-" + out["series"]
    out["term"] = np.where(out["series"].str.match(FIVE_YEAR) | out["shelf"].eq("BANK5"), 5, 10)
    return out[out["cls"].notna()]


def bond_yield(price: float, coupon: float, life: float) -> float:
    """Bond-equivalent yield (%) of a bullet repaying in `life` years, bought at `price`, paying `coupon` % monthly."""
    months = max(int(round(life * 12)), 1)
    flows = np.full(months, coupon / 12.0)
    flows[-1] += 100.0
    t = np.arange(1, months + 1)
    low, high = -0.02, 0.05
    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if (flows / (1.0 + mid) ** t).sum() > price else (low, mid)
    return 100.0 * 2.0 * ((1.0 + mid) ** 6 - 1.0)


def class_months(named: pd.DataFrame, curve: pd.DataFrame) -> pd.DataFrame:
    """One row per class per month-end: the median price across funds, and the spread it implies."""
    h = named.copy()
    h["balance"] = pd.to_numeric(h["BALANCE"], errors="coerce")
    h["value"] = pd.to_numeric(h["CURRENCY_VALUE"], errors="coerce")
    h = h[(h["balance"] > 0) & (h["value"] > 0) & h["CURRENCY_CODE"].eq("USD")]
    h["price"] = 100.0 * h["value"] / h["balance"]
    rate = pd.to_numeric(h["ANNUALIZED_RATE"], errors="coerce")
    h["coupon"] = np.where(rate < 0.25, 100.0 * rate, rate)          # some funds report 0.0572, others 5.72
    h["month"] = pd.to_datetime(h["REPORT_DATE"], format="%d-%b-%Y", errors="coerce").dt.to_period("M")
    h["final"] = pd.to_datetime(h["MATURITY_DATE"], format="%d-%b-%Y", errors="coerce")
    h = h[h["month"].notna()]
    g = h.groupby(["ISSUER_CUSIP", "month"]).agg(deal=("deal", "first"), shelf=("shelf", "first"), vintage=("vintage", "first"), term=("term", "first"), cls=("cls", "first"),
                                               price=("price", "median"), coupon=("coupon", "median"), funds=("price", "size"), final=("final", "median"),
                                               face=("balance", "sum")).reset_index()
    # the deal's maturity: its issue date, from the rated final distribution date, plus its term
    issued = g["final"] - pd.DateOffset(years=RATED_FINAL_YEARS)
    issued = issued.where((issued.dt.year - g["vintage"]).abs() <= 1, pd.to_datetime(g["vintage"].astype(int).astype(str) + "-07-01"))
    g["issued"] = issued.dt.to_period("M")
    g["age_years"] = ((g["month"] - g["issued"]).apply(lambda d: d.n) / 12.0)
    g["life"] = g["term"] - g["age_years"]
    kind = np.where(g["cls"].str.startswith("X"), "io", np.where(g["cls"].isin(["AS", "B", "C", "D", "E", "F", "G", "H"]), g["cls"], np.where(g["cls"].isin(["ASB", "AAB"]), "ASB", "senior")))
    g["kind"] = kind
    bullets = g[(g["kind"] != "io") & (g["kind"] != "ASB") & (g["life"] >= 1.0) & g["price"].between(20, 125) & g["coupon"].between(0.5, 12)].copy()
    bullets["yield_pct"] = [bond_yield(p, c, life) for p, c, life in zip(bullets["price"], bullets["coupon"], bullets["life"])]
    tenors = np.array(list(TENORS.values()))
    months = bullets["month"].astype(str)
    bullets = bullets[months.isin(curve.index)]
    bullets["treasury_pct"] = [float(np.interp(life, tenors, curve.loc[str(m), list(TENORS)].to_numpy(float))) for m, life in zip(bullets["month"], bullets["life"])]
    bullets["spread_bp"] = 100.0 * (bullets["yield_pct"] - bullets["treasury_pct"])
    # a deal's earlier senior classes repay before its maturity, so the life above is wrong for them: their price is kept, not a spread
    number = pd.to_numeric(bullets["cls"].str.extract(r"^A(\d)")[0], errors="coerce")
    earlier = (bullets["kind"] == "senior") & (number != number.groupby(bullets["deal"]).transform("max"))
    bullets.loc[earlier, ["yield_pct", "treasury_pct", "spread_bp"]] = np.nan
    return bullets


def last_senior(panel: pd.DataFrame) -> pd.DataFrame:
    """Of each deal's senior classes in a month, the last to be repaid: the highest-numbered one the funds report."""
    senior = panel[(panel["kind"] == "senior") & panel["spread_bp"].notna()].copy()
    senior["number"] = pd.to_numeric(senior["cls"].str.extract(r"A(\d)")[0], errors="coerce")
    senior = senior[senior["number"].notna()]
    top = senior.loc[senior.groupby(["deal", "month"])["number"].idxmax()]
    top = top[top["number"] >= top.groupby("deal")["number"].transform("max")]      # only the deal's last class, not a shorter one in a month the last is unreported
    return top


def steps(panel: pd.DataFrame) -> pd.DataFrame:
    """For each deal and month, the gap in spread between two of its classes (bp)."""
    pieces = {"senior": last_senior(panel)}
    for kind in ("AS", "B", "C"):
        pieces[kind] = panel[panel["kind"] == kind]
    rows = []
    for upper, lower, label in STEPS:
        a = pieces[upper].set_index(["deal", "month"])[["spread_bp", "vintage", "term", "life", "funds", "price"]]
        b = pieces[lower].set_index(["deal", "month"])[["spread_bp", "price"]]
        both = a.join(b, how="inner", lsuffix="", rsuffix="_lower").reset_index()
        both["step"] = label
        both["gap_bp"] = both["spread_bp"] - both["spread_bp_lower"]
        rows.append(both)
    return pd.concat(rows, ignore_index=True)


def load_panel(path: str | Path = PANEL) -> pd.DataFrame:
    panel = pd.read_csv(path)
    panel["month"] = pd.PeriodIndex(panel["month"], freq="M")
    return panel
