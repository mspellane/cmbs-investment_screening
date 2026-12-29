"""Tables a conduit prospectus prints that the engine is checked against, read from the filed HTML.

Three tables: the percentage of each class outstanding at each prepayment speed with its weighted average life, the yield
of each class at assumed prices, and the planned balance schedule of the amortising senior class. They are read from the
text of the document, so one reader serves every deal on a shelf that lays its prospectus out the same way.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd

from . import filings

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
SPEEDS = (0, 25, 50, 75, 100)


def text_of(path: str | Path) -> str:
    """The document's words with tags removed and white space collapsed."""
    raw = filings.read_text(path)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw)).replace("\xa0", " "))


def _numbers(chunk: str, count: int) -> list[str]:
    return re.findall(r"-?\d[\d,]*\.?\d*", chunk)[:count]


def decrement_tables(text: str) -> pd.DataFrame:
    """Percent of each class outstanding by date and prepayment speed, and its weighted average life."""
    rows = []
    heading = re.compile(r"Percent(?:ages?)? of the Initial Certificate Balance of the Class ([A-Z0-9-]+) Certificates at the Respective CPPs")
    starts = [(m.start(), m.group(1)) for m in heading.finditer(text)]
    for (start, name), following in zip(starts, starts[1:] + [(len(text), "")]):
        life = re.search(r"Weighted Average Life \(years\)\s*((?:[\d.]+\s*){5})", text[start:following[0]])
        if life is None:
            continue
        body = text[start:start + life.end()]
        for m in re.finditer(rf"(Closing Date|(?:{MONTHS}) \d{{4}}(?: and thereafter)?)\s*((?:\d+\s*%\s*){{5}})", body):
            rows.append([name, m.group(1)] + [v + "%" for v in _numbers(m.group(2), 5)])
        rows.append([name, "Weighted Average Life (years)"] + life.group(1).split())
    return pd.DataFrame(rows, columns=["class", "distribution_date"] + [f"cpp_{s}" for s in SPEEDS]).drop_duplicates(["class", "distribution_date"])


def yield_tables(text: str) -> pd.DataFrame:
    """Yield of each class at each assumed price and prepayment speed."""
    rows = []
    heading = re.compile(r"Pre-Tax Yield to Maturity (?:\(CBE\) )?for the Class ([A-Z0-9-]+) Certificates")
    starts = [(m.start(), m.group(1)) for m in heading.finditer(text)]
    for (start, name), following in zip(starts, starts[1:] + [(len(text), "")]):
        body = text[start:min(following[0], start + 4000)]
        for m in re.finditer(r"(\d{1,3}\.\d{4,6})\s*%?\s*((?:-?\d+\.\d+\s*%\s*){5})", body):
            rows.append([name, m.group(1) + "%"] + [v + "%" for v in _numbers(m.group(2), 5)])
    return pd.DataFrame(rows, columns=["class", "assumed_price_pct"] + [f"yield_cpp_{s}" for s in SPEEDS]).drop_duplicates(["class", "assumed_price_pct"])


def planned_balance(text: str) -> dict[str, float]:
    """Planned balance of the amortising senior class by distribution month, keyed "YYYY-MM"."""
    starts = [m.end() for m in re.finditer(r"PLANNED PRINCIPAL BALANCE SCHEDULE", text, re.I)]
    names = {name: k + 1 for k, name in enumerate(MONTHS.split("|"))}
    for start in reversed(starts):
        found = re.findall(rf"({MONTHS}) (\d{{4}})(?: and thereafter)?\s*\$?\s*([\d,]+\.\d\d)", text[start:start + 12000])
        if len(found) >= 12:
            schedule, last = {}, None
            for month, year, amount in found:
                key = int(year) * 12 + names[month]
                if last is not None and key != last + 1:
                    break                                          # the schedule is one unbroken run of months
                schedule[f"{year}-{names[month]:02d}"] = float(amount.replace(",", ""))
                last = key
            return schedule
    return {}
