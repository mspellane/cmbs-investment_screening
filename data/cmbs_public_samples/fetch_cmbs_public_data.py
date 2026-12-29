#!/usr/bin/env python3
"""Fetch public CMBS deal data from SEC EDGAR plus market rates.

Recipe (all steps tested 2026-12-19 against BANK 2024-BNK47, CIK 2023106):
  trust name -> CIK -> filing list -> ABS-EE EX-102 XML -> DataFrame
  latest 10-D -> EX-99.1 distribution date statement (HTML)
  rates: Treasury par curve CSV, NY Fed SOFR + SOFR averages/index JSON, FRED CSVs

Usage:
  export SEC_USER_AGENT="<Name> <email>"      # required by SEC; never hardcode it
  python3 fetch_cmbs_public_data.py --trust "BANK 2024-BNK47" --out ./out
  python3 fetch_cmbs_public_data.py --cik 2023106 --out ./out --skip-rates

Dependencies: requests, lxml, pandas only.
The SEC User-Agent is sent ONLY to sec.gov hosts; every other host gets a generic one.
"""
import argparse
import io
import os
import re
import sys
import time
import zipfile

import pandas as pd
import requests
from lxml import etree

SEC_HOSTS = ("https://www.sec.gov/", "https://data.sec.gov/", "https://efts.sec.gov/")
GENERIC_UA = "research-script/1.0"
CMBS_NS = "http://www.sec.gov/edgar/document/absee/cmbs/assetdata"
FRED_SERIES = ["DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10",
               "DGS20", "DGS30", "SOFR", "SOFR30DAYAVG", "SOFR90DAYAVG", "SOFRINDEX", "DPRIME", "DFF"]

_sec = requests.Session()
_other = requests.Session()
_other.headers.update({"User-Agent": GENERIC_UA})


def sec_get(url, **kw):
    """GET from an SEC host with the declared User-Agent, throttled to <= 4 requests/second."""
    if not url.startswith(SEC_HOSTS):
        raise ValueError("sec_get is only for SEC hosts: " + url)
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise SystemExit('Set SEC_USER_AGENT="<Name> <email>" (SEC returns 403 to undeclared clients).')
    _sec.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
    time.sleep(0.25)
    r = _sec.get(url, timeout=120, **kw)
    r.raise_for_status()
    return r


# ---------------------------------------------------------------- EDGAR ----
def find_cik(trust_name):
    """Trust name -> list of (cik, conformed name) from EDGAR company search (ABS-EE filers)."""
    r = sec_get("https://www.sec.gov/cgi-bin/browse-edgar",
                params={"action": "getcompany", "company": trust_name, "type": "ABS-EE",
                        "dateb": "", "owner": "include", "count": "40", "output": "atom"})
    root = etree.fromstring(r.content, etree.XMLParser(resolve_entities=False, no_network=True))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    hits = []
    # one match: feed has <company-info><cik>, <conformed-name>
    for ci in root.findall("a:company-info", ns):
        hits.append((int(ci.findtext("a:cik", namespaces=ns)), ci.findtext("a:conformed-name", namespaces=ns)))
    # several matches: one <entry> per company, with the CIK inside <content>/<id>/<link>
    if not hits:
        for e in root.findall("a:entry", ns):
            blob = etree.tostring(e).decode()
            m = re.search(r"CIK=(\d{10})", blob)
            if m:
                hits.append((int(m.group(1)), e.findtext("a:title", namespaces=ns)))
    return hits


def list_filings(cik):
    """CIK -> DataFrame of every filing (form, dates, accession, primary document, size)."""
    j = sec_get("https://data.sec.gov/submissions/CIK%010d.json" % int(cik)).json()
    frames = [pd.DataFrame(j["filings"]["recent"])]
    for extra in j["filings"].get("files", []):          # older pages for long-lived filers
        frames.append(pd.DataFrame(sec_get("https://data.sec.gov/submissions/" + extra["name"]).json()))
    df = pd.concat(frames, ignore_index=True)
    df.attrs["name"] = j.get("name")
    cols = ["form", "filingDate", "reportDate", "accessionNumber", "primaryDocument", "size", "items"]
    return df[cols].sort_values(["filingDate", "accessionNumber"], ascending=False).reset_index(drop=True)


def filing_documents(cik, accession):
    """Filing -> list of (sequence, description, url, type, size) parsed from the -index.htm page."""
    base = "https://www.sec.gov/Archives/edgar/data/%d/%s/" % (int(cik), accession.replace("-", ""))
    page = sec_get(base + accession + "-index.htm").text
    docs = []
    for m in re.finditer(r'<tr[^>]*>\s*<td[^>]*>(\d+)</td>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*><a href="([^"]+)">'
                         r'.*?</a>.*?</td>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(\d*)</td>', page, re.S):
        href = m.group(3).replace("/ix?doc=", "")
        docs.append({"seq": int(m.group(1)), "description": re.sub(r"\s+", " ", m.group(2)).strip(),
                     "url": "https://www.sec.gov" + href, "type": m.group(4).strip(),
                     "size": int(m.group(5) or 0)})
    return docs


def exhibit_url(cik, accession, exhibit_type):
    for d in filing_documents(cik, accession):
        if d["type"].upper() == exhibit_type.upper():
            return d["url"]
    return None


def parse_ex102(xml_bytes):
    """ABS-EE EX-102 (CMBS schema) -> DataFrame, one row per <assets> element.

    Loan/note fields are direct children of <assets>; the single nested <property> block is
    flattened with a 'prop_' prefix. Rows with no originalLoanAmount are property-only rows of a
    multi-property loan (assetNumber like '7-001' or '7.01'). Adds loan_id (leading integer of
    assetNumber = prospectus loan number) and row_type ('note' or 'property').
    """
    root = etree.fromstring(xml_bytes, etree.XMLParser(resolve_entities=False, no_network=True))
    ns = etree.QName(root).namespace
    if ns != CMBS_NS:
        raise ValueError("not a CMBS asset data file, namespace = %s" % ns)
    rows = []
    for asset in root:
        d = {}
        for c in asset:
            name = etree.QName(c).localname
            if name == "property":
                for g in c:
                    d["prop_" + etree.QName(g).localname] = (g.text or "").strip() or None
            else:
                d[name] = (c.text or "").strip() or None
        rows.append(d)
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c.endswith(("Amount", "Percentage", "percentage", "Number")) and c not in ("assetNumber", "assetTypeNumber"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        elif c.endswith("Date"):
            df[c] = pd.to_datetime(df[c], format="%m-%d-%Y", errors="coerce")
    df["loan_id"] = pd.to_numeric(df["assetNumber"].str.extract(r"^(\d+)")[0], errors="coerce")
    df["row_type"] = df["originalLoanAmount"].notna().map({True: "note", False: "property"})
    return df


def normalise_rate(s):
    """Some servicers report rates as 6.35 instead of 0.0635; bring everything to a fraction."""
    return s.where(s < 1, s / 100.0)


def pool_summary(df):
    notes = df[df.row_type == "note"]
    bal = notes["reportPeriodEndScheduledLoanBalanceAmount"]
    rate = normalise_rate(notes["reportPeriodInterestRatePercentage"])
    return {"asset_rows": len(df), "note_rows": len(notes), "property_only_rows": int((df.row_type == "property").sum()),
            "loans": int(notes.loan_id.nunique()),
            "original_balance": float(notes["originalLoanAmount"].sum()),
            "ending_scheduled_balance": float(bal.sum()),
            "wac": float((rate * bal).sum() / bal.sum()),
            "scheduled_interest": float(notes["scheduledInterestAmount"].sum()),
            "scheduled_principal": float(notes["scheduledPrincipalAmount"].sum()),
            "period_end": str(df["reportingPeriodEndDate"].dropna().max().date())}


def fetch_deal(cik, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    filings = list_filings(cik)
    filings.to_csv(os.path.join(out_dir, "filings.csv"), index=False)
    print("filings: %d  forms: %s" % (len(filings), filings.form.value_counts().to_dict()))

    absee = filings[filings.form.isin(["ABS-EE", "ABS-EE/A"])]
    if len(absee):
        acc = absee.iloc[0].accessionNumber
        url = exhibit_url(cik, acc, "EX-102")
        xml = sec_get(url).content
        with open(os.path.join(out_dir, "latest_EX-102.xml"), "wb") as f:
            f.write(xml)
        df = parse_ex102(xml)
        df.to_csv(os.path.join(out_dir, "latest_EX-102_asset_rows.csv"), index=False)
        print("ABS-EE %s  %s\n  %s" % (absee.iloc[0].filingDate, url, pool_summary(df)))

    tend = filings[filings.form == "10-D"]
    if len(tend):
        acc = tend.iloc[0].accessionNumber
        url = exhibit_url(cik, acc, "EX-99.1")
        body = sec_get(url).content
        ext = os.path.splitext(url)[1] or ".htm"
        save_filing(os.path.join(out_dir, "latest_10-D_EX-99.1" + ext), body)
        print("10-D %s  %s  (%d bytes)" % (tend.iloc[0].filingDate, url, len(body)))
        if ext.lower().startswith(".htm"):
            bonds = parse_distribution_detail(body)
            if bonds is not None:
                bonds.to_csv(os.path.join(out_dir, "latest_10-D_bonds.csv"), index=False)
                print("  bond rows: %d  ending balance (ex notional): %.2f" % (
                    len(bonds), bonds.loc[~bonds["class"].str.startswith("X"), "ending_balance"].sum()))


def save_filing(path, body):
    """Write a filed document. A web page is kept zipped, NAME.htm.zip holding NAME.htm, which is how cmbs/filings.py reads it."""
    if os.path.splitext(path)[1].lower() in (".htm", ".html"):
        member = zipfile.ZipInfo(os.path.basename(path), date_time=(1980, 1, 1, 0, 0, 0))
        member.compress_type = zipfile.ZIP_DEFLATED
        with zipfile.ZipFile(path + ".zip", "w") as archive:
            archive.writestr(member, body)
    else:
        with open(path, "wb") as f:
            f.write(body)


def parse_distribution_detail(html_bytes):
    """EX-99.1 HTML -> 'Certificate Distribution Detail' table (Computershare layout).

    Returns None if the table is not found (other trustees use different layouts or PDF-as-image).
    """
    from lxml import html as lhtml
    root = lhtml.fromstring(html_bytes)
    cols = ["class", "cusip", "pass_through_rate_pct", "original_balance", "beginning_balance",
            "principal_distribution", "interest_distribution", "prepayment_penalties", "realized_losses",
            "total_distribution", "ending_balance", "current_credit_support_pct", "original_credit_support_pct"]

    def num(s):
        s = s.replace(",", "").replace("%", "")
        if s.startswith("(") and s.endswith(")"):
            s = "-" + s[1:-1]
        try:
            return float(s)
        except ValueError:
            return None

    for tb in root.xpath("//table"):
        head = re.sub(r"\s+", " ", tb.text_content()[:3000])
        if "Certificate Distribution Detail" not in head[:200]:
            continue
        out = []
        for tr in tb.xpath(".//tr"):
            x = [re.sub(r"\s+", " ", td.text_content().replace("\xa0", " ")).strip() for td in tr.xpath("./td|./th")]
            x = [c for c in x if c]
            if len(x) >= 11 and re.match(r"^[0-9A-Z]{9}$", x[1]):
                out.append(dict(zip(cols, [x[0].rstrip("*"), x[1]] + [num(v) for v in x[2:]])))
        if out:
            return pd.DataFrame(out, columns=cols)
    return None


# ---------------------------------------------------------------- rates ----
def fetch_treasury_par_curve(year):
    url = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
           "daily-treasury-rates.csv/%d/all?type=daily_treasury_yield_curve&field_tdr_date_value=%d"
           "&page&_format=csv" % (year, year))
    r = _other.get(url, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    return df.sort_values("Date").reset_index(drop=True)


def fetch_nyfed(kind, start, end):
    """kind = 'sofr' (rate, percentiles, volume) or 'sofrai' (30/90/180-day averages and index)."""
    r = _other.get("https://markets.newyorkfed.org/api/rates/secured/%s/search.json" % kind,
                   params={"startDate": start, "endDate": end}, timeout=60)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["refRates"])
    df["effectiveDate"] = pd.to_datetime(df["effectiveDate"])
    return df.sort_values("effectiveDate").reset_index(drop=True)


def fetch_fred(series_id, tries=4):
    """Keyless FRED CSV, best effort. The host intermittently answers 403 'Access Denied', drops
    the connection or stalls for scripted clients; Accept-Encoding + browser-style Accept headers
    and retrying with a pause helped with curl (1-6 tries per series on 2026-12-19). For
    production use the keyed API (api.stlouisfed.org) or the Treasury / NY Fed sources above."""
    hdr = {"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
           "Accept-Language": "en-US,en;q=0.9", "Accept-Encoding": "gzip, deflate"}
    last = None
    for i in range(tries):
        try:
            r = _other.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": series_id},
                           headers=hdr, timeout=15)
            if r.status_code == 200 and r.text.startswith("observation_date"):
                df = pd.read_csv(io.StringIO(r.text), na_values=["."])
                df["observation_date"] = pd.to_datetime(df["observation_date"])
                return df
            last = "HTTP %d" % r.status_code
        except requests.RequestException as e:
            last = type(e).__name__
        time.sleep(4)
    raise RuntimeError("FRED %s failed after %d tries (%s)" % (series_id, tries, last))


def fetch_rates(out_dir, year, end):
    os.makedirs(out_dir, exist_ok=True)
    t = fetch_treasury_par_curve(year)
    t.to_csv(os.path.join(out_dir, "ust_par_yield_curve_%d.csv" % year), index=False)
    print("Treasury par curve %d: %d rows, last %s 10Y=%s" % (year, len(t), t.Date.iloc[-1].date(), t["10 Yr"].iloc[-1]))
    s = fetch_nyfed("sofr", "2018-04-01", end)
    s.to_csv(os.path.join(out_dir, "nyfed_sofr.csv"), index=False)
    print("NY Fed SOFR: %d rows, last %s = %s" % (len(s), s.effectiveDate.iloc[-1].date(), s.percentRate.iloc[-1]))
    a = fetch_nyfed("sofrai", "2020-03-02", end)
    a.to_csv(os.path.join(out_dir, "nyfed_sofr_averages_index.csv"), index=False)
    print("NY Fed SOFR averages: %d rows, last %s 30d=%s 90d=%s index=%s" % (
        len(a), a.effectiveDate.iloc[-1].date(), a.average30day.iloc[-1], a.average90day.iloc[-1], a["index"].iloc[-1]))
    fails = 0
    for sid in FRED_SERIES:
        if fails >= 3:
            print("  FRED: 3 series in a row failed, skipping the rest (%s...)" % sid)
            break
        try:
            f = fetch_fred(sid)
            fails = 0
            f.to_csv(os.path.join(out_dir, "fred_%s.csv" % sid), index=False)
            v = f.dropna()
            print("FRED %s: %d rows, last %s = %s" % (sid, len(f), v.observation_date.iloc[-1].date(), v.iloc[-1, 1]))
        except RuntimeError as e:
            fails += 1
            print("  " + str(e))
        time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trust", help='trust name, e.g. "BANK 2024-BNK47"')
    ap.add_argument("--cik", type=int, help="trust CIK (skips the name search)")
    ap.add_argument("--out", default="./cmbs_out")
    ap.add_argument("--year", type=int, default=pd.Timestamp.today().year, help="Treasury curve year")
    ap.add_argument("--skip-rates", action="store_true")
    ap.add_argument("--skip-deal", action="store_true")
    a = ap.parse_args()

    if not a.skip_deal:
        cik = a.cik
        if cik is None:
            if not a.trust:
                ap.error("give --trust or --cik")
            hits = find_cik(a.trust)
            print("company search:", hits)
            if len(hits) != 1:
                sys.exit("expected exactly one match; refine --trust or pass --cik")
            cik = hits[0][0]
        fetch_deal(cik, os.path.join(a.out, "edgar_CIK%d" % cik))
    if not a.skip_rates:
        fetch_rates(os.path.join(a.out, "rates"), a.year, pd.Timestamp.today().strftime("%Y-%m-%d"))


if __name__ == "__main__":
    main()
