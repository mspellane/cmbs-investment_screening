"""Build the record of how rated CMBS classes and rated companies have performed, from a rating agency's SEC filings.

    SEC_USER_AGENT="<name and email>" python run_cmbs_rating_record.py FOLDER

Each March S&P Global Ratings files its annual certification on Form NRSRO. Exhibit 1 gives, for every rating, the share
of ratings outstanding at the start of a one-, three- and ten-year window that had defaulted by its end. This script
downloads Exhibit 1 of every annual filing into FOLDER (skipping those already there), reads the tables for commercial
mortgage-backed securities and for corporate issuers, and writes data/cmbs_public_samples/rating_record/sp_default_record.csv.

The filings of 2016 to 2026 give ten-year windows starting at the end of each year from 2005 to 2015. The SEC asks
automated requests to carry a contact string; it is read from the environment and never saved.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import pandas as pd

from cmbs import bnk47

CIK = 1650548       # S&P Global Ratings
OUT = bnk47.ROOT / "data" / "cmbs_public_samples" / "rating_record" / "sp_default_record.csv"
RATING = r"(AAA|AA\+|AA-|AA|A\+|A-|A|BBB\+|BBB-|BBB|BB\+|BB-|BB|B\+|B-|B|CCC\+|CCC-|CCC|CC|C)"
SECTORS = {"cmbs": r"Commercial Mortgage.Backed Securities", "corporate": r"Corporate Issuers"}


def _get(url: str) -> bytes:
    agent = os.environ.get("SEC_USER_AGENT")
    if not agent:
        raise RuntimeError("set SEC_USER_AGENT to a contact string, as the SEC requires for automated access")
    time.sleep(0.25)
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": agent}), timeout=120).read()


def annual_filings() -> list[tuple[str, str]]:
    """(filing date, accession number) of each annual certification, oldest first."""
    recent = json.loads(_get(f"https://data.sec.gov/submissions/CIK{CIK:010d}.json"))["filings"]["recent"]
    return sorted((d, a) for f, d, a in zip(recent["form"], recent["filingDate"], recent["accessionNumber"]) if f == "NRSRO-CE")


def fetch_exhibit(filed: str, accession: str, folder: Path) -> Path:
    """Exhibit 1 of one filing, as a PDF in `folder`; downloaded only if it is not there."""
    have = sorted(folder.glob(f"{filed}_*.pdf"))
    if have:
        return have[0]
    base = f"https://www.sec.gov/Archives/edgar/data/{CIK}/{accession.replace('-', '')}/"
    names = [i["name"] for i in json.loads(_get(base + "index.json"))["directory"]["item"]
             if re.search(r"ex(hibit)?[\s_\-.]*0?1[\s_\-.]", i["name"], re.I) and i["name"].lower().endswith(".pdf")]
    if not names:
        raise FileNotFoundError(f"no Exhibit 1 in filing {accession}")
    target = folder / f"{filed}_{names[0]}"
    target.write_bytes(_get(base + names[0]))
    return target


def read_tables(pdf: Path) -> list[dict]:
    """Default and paid-off shares by rating, for each sector and window in one Exhibit 1. Columns are found by position."""
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    lines = text.splitlines()
    rows = []
    for sector, pattern in SECTORS.items():
        for i, line in enumerate(lines):
            title = re.search(pattern + r".*?(\d+)[\s-]*Year Transition and Default Rates", line)
            if not title:
                continue
            window = re.search(r"(December 31, \d{4})\s+through\s+(December 31, \d{4})", " ".join(lines[i:i + 4]))
            header = next((k for k in range(i, min(i + 16, len(lines))) if re.search(r"\bDefault\b", lines[k]) and "Paid Off" in lines[k]), None)
            if header is None or window is None:
                continue        # the table of contents names each table without its figures
            centre = lambda word: lines[header].index(word) + len(word) / 2
            at = {"default_pct": centre("Default"), "paid_off_pct": centre("Paid Off")}
            for line_below in lines[header + 1:header + 32]:
                row = re.match(rf"^\s*{RATING}\s+([\d,]+)(?=\s|$)", line_below)
                if not row:
                    continue
                figures = {}
                for name, x in at.items():
                    near = [(abs(t.start() + len(t.group()) / 2 - x), t.group()) for t in re.finditer(r"\d+\.\d+%", line_below)]
                    near = [n for n in near if n[0] < 7]
                    figures[name] = float(min(near)[1].strip("%")) if near else 0.0
                rows.append({"sector": sector, "years": int(title.group(1)), "start": int(window.group(1)[-4:]), "end": int(window.group(2)[-4:]),
                             "rating": row.group(1), "outstanding": int(row.group(2).replace(",", "")), **figures})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="where the Exhibit 1 PDFs are kept or downloaded to")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for filed, accession in annual_filings():
        pdf = fetch_exhibit(filed, accession, args.folder)
        found = read_tables(pdf)
        for row in found:
            row |= {"filed": filed, "accession": accession}
        print(f"{filed} {accession}: {len({(r['sector'], r['years']) for r in found})} tables", flush=True)
        rows += found
    record = pd.DataFrame(rows).drop_duplicates(["sector", "years", "start", "rating"]).sort_values(["sector", "years", "start"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    record.to_csv(OUT, index=False)
    print(f"Wrote {OUT}: {len(record)} rows")
    print(record.groupby(["sector", "years"])["start"].agg(["min", "max", "nunique"]).to_string())


if __name__ == "__main__":
    main()
