"""The record of how rated CMBS classes and rated companies have performed.

Each March S&P Global Ratings files, in Exhibit 1 of its Form NRSRO, the share of the ratings outstanding at the
start of a window that had defaulted by its end. The filings of 2016 to 2026 give eleven ten-year windows, starting
at the end of each year from 2005 to 2015, for commercial mortgage-backed securities and for corporate issuers
(run_cmbs_rating_record.py builds the file from the filings).

The chance that a class defaults is taken as the average across those start years for its rating. Three things to
know about that figure. The windows overlap, so they are not eleven independent trials. A rating at the start of a
window is not a rating at issue: the classes are of every age. And the record cannot tell a senior AAA class from a
junior one.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import library

RECORD = library.SAMPLES / "rating_record" / "sp_default_record.csv"
ORDER = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C"]
MOODYS = {"Aaa": "AAA", "Aa1": "AA+", "Aa2": "AA", "Aa3": "AA-", "A1": "A+", "A2": "A", "A3": "A-", "Baa1": "BBB+", "Baa2": "BBB", "Baa3": "BBB-",
          "Ba1": "BB+", "Ba2": "BB", "Ba3": "BB-", "B1": "B+", "B2": "B", "B3": "B-"}
LETTERS = {"A": ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-"], "BBB": ["BBB+", "BBB", "BBB-"], "BB": ["BB+", "BB", "BB-"], "B": ["B+", "B", "B-"]}


@dataclass(frozen=True)
class Chance:
    rating: str
    years: int
    mean: float           # % of ratings that defaulted, averaged across start years
    low: float
    high: float
    worst_start: int      # the start year with the most defaults
    starts: tuple[int, int]


def load(path: str | Path = RECORD) -> pd.DataFrame:
    return pd.read_csv(path)


def lowest_rating(ratings: str) -> str | None:
    """The lowest of a class's ratings at issue, on the S&P scale. `ratings` is as published, e.g. "AA-sf/Aa3(sf)/AA-(sf)"."""
    found = []
    for part in ratings.split("/"):
        text = part.replace("(sf)", "").replace("sf", "").strip()
        text = MOODYS.get(text, text)
        if text in ORDER:
            found.append(text)
    return max(found, key=ORDER.index) if found else None


def by_start(record: pd.DataFrame, sector: str, years: int = 10) -> pd.DataFrame:
    """Default rate, %, by rating (rows) and start year (columns)."""
    part = record[(record["sector"] == sector) & (record["years"] == years)]
    table = part.pivot(index="rating", columns="start", values="default_pct")
    return table.reindex([r for r in ORDER if r in table.index])


def chance(record: pd.DataFrame, rating: str, sector: str = "cmbs", years: int = 10) -> Chance:
    row = by_start(record, sector, years).loc[rating].dropna()
    return Chance(rating=rating, years=years, mean=float(row.mean()), low=float(row.min()), high=float(row.max()), worst_start=int(row.idxmax()),
                  starts=(int(row.index.min()), int(row.index.max())))


def corporate_by_letter(record: pd.DataFrame, years: int = 10) -> dict[str, float]:
    """Default rate of corporate issuers by rating letter, %: each start year's ratings weighted by number outstanding,
    then averaged across start years."""
    part = record[(record["sector"] == "corporate") & (record["years"] == years)]
    out = {}
    for letter, grades in LETTERS.items():
        rows = part[part["rating"].isin(grades)]
        per_start = rows.groupby("start").apply(lambda g: (g["default_pct"] * g["outstanding"]).sum() / g["outstanding"].sum(), include_groups=False)
        out[letter] = float(per_start.mean())
    return out


def corporate_twin(record: pd.DataFrame, default_pct: float, years: int = 10) -> str:
    """The corporate rating whose issuers have defaulted about as often."""
    corporate = by_start(record, "corporate", years).mean(axis=1).dropna()
    corporate = corporate[[r for r in corporate.index if r in ORDER[:16]]]
    return str((corporate - default_pct).abs().idxmin())
