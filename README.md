# CMBS investment screening

A loan-level cash flow engine and bond waterfall for conduit CMBS, checked against the documents and the trustee statements of two transactions; a record of how rated CMBS classes have performed and what the market pays for them; and an investment review of each transaction as it stands today.

Everything is built from public filings. The transactions are on one shelf, at the two ends of a deal's life:

- **BANK 2024-BNK47**, a $1.08bn conduit of 52 loans issued in June 2024. No loan has prepaid and nothing has been lost.
- **BANK 2017-BNK9**, a $1.05bn conduit of 45 loans issued in December 2017. It is a year from its loans' maturity, has liquidated two loans and written $21.6m off its lowest class, holds a hotel it foreclosed on, and its largest loan is an office building appraised a third below its debt.

This is an analytical exercise on public data. It is not investment advice. A companion repository, [auto_bond_investment_screening](https://github.com/mspellane/auto_bond_investment_screening), does the same for auto loan securitisations.

## Main result

**A rating on a CMBS class has meant far more risk than the same rating on a company. Whether the middle of the stack is paid for it depends on whether the next ten years include an episode like 2005 to 2008.**

- **The record.** Over ten-year windows starting 2005 to 2015, 8.4% of AA- CMBS classes and 11.3% of single-A classes defaulted. For companies with those ratings the figures are 0.0% and 0.3%. The CMBS classes have the record of companies rated BB and BB-.
- **It is not only 2008.** In the seven start years after it, 2.5% and 5.4% defaulted: lower, and still far above companies.
- **With the crisis years in the record, the first step down is not paid for.** In 2026 the AA class pays a median 46 basis points more than the junior AAA class, across 89 deals (67 basis points across 225 deals since 2019), for 7.3 points more defaults over ten years. That covers the extra losses only if a default costs less than 62% of the class, and these classes are thin. An AA conduit class pays 139 basis points over Treasuries; BB corporate bonds of the same life pay about 258.
- **Without them, it is.** On the seven later start years the AA class defaulted 2.2 points more often than AAA, and 46 basis points a year covers that even if every default takes the whole class. Its record on those years is that of companies rated BB+, not BB.
- **The reviews' calls do not depend on which record is used.** Classes B and C of the 2024 deal fail the tests of use of capital on the full record by 228 and 149 basis points, and on the later years alone by 111 and 78, because a loss that reaches either class takes all of it.

The record is S&P's own, filed with the SEC each year. The prices are 96,084 monthly valuations of 3,071 classes of 602 conduit deals that registered funds reported to the SEC, which are valuations and not trades.

## The model is checked against the documents and against real losses

| Checked against | BANK 2024-BNK47 | BANK 2017-BNK9 |
|---|---|---|
| Prospectus decrement tables, five prepayment speeds | 335 of 335 cells match | 350 of 350 cells match |
| Prospectus price and yield tables | Largest gap 0.0015 points of yield over 350 values | Largest gap 0.0006 over 550 values |
| Every monthly trustee statement on file, each re-run from its opening position | 29 months since issue: every class within $0.08 | 64 months since September 2021: every class within $0.96 |
| The same statements carried forward in one run, the engine keeping its own books | Ends within $1.42 of every class | Ends within $5.41 of every class |
| Months in which principal was written off or written back | None yet | 6 months, $21.6m: each within $0.02 |
| Servicer's loan file: balances of loans still on their original schedule | 52 of 52 loans within $0.62 after 29 months | 37 of 38 loans within $0.67 after 108 months |

The older deal is what the engine's handling of defaults is checked against:

| | Park Square, sold December 2026 | Orland Square, sold August 2023 |
|---|---|---|
| Balance, and what the property fetched | $60.0m, $49.6m | $10.2m, $6.0m |
| Principal lost: trustee | $15.1m | $6.9m ($6.6m after later recoveries) |
| Principal lost: engine, told only the dates and the sale proceeds | $15.7m | $5.8m |
| Principal lost plus interest withheld on the way: engine against trustee | +5% | -7% |
| Loss by the rule of the latest appraisal less 10% | $22.5m | $4.8m |

Interest withheld under appraisal reductions follows the engine's rule within 0.2% on each of the three loans it has applied to, over 94 loan-months. Running against these statements changed the engine in three ways, each now the rule for every deal: special servicing fees the trust has paid on a loan are repaid to it from the sale ahead of principal (on Park Square, to the cent); a later recovery restores balances that were written down; and interest already withheld counts in an appraisal reduction.

Two limits on that check. There are only two liquidations. And an appraisal proved a weak guide to either: one property fetched 106% of its last appraisal and the other 76%.

## The reviews

As of 28 December 2026, from each deal's latest trustee report, under seven scenarios, priced from fund valuations. A class is a Buy only if it passes three tests: it earns more over its life than it loses in a bad case, it pays more than corporate bonds with the same expected loss, and it yields more than it costs to finance.

### BANK 2024-BNK47

| Class | Credit view | Recommendation | Why |
|---|---|---|---|
| A-1, A-2 | Very strong | Buy | No loss in any scenario; pay 22 to 40 bp more than high-grade corporate bonds |
| A-5 | Very strong | Neutral | No loss in any scenario; pays what high-grade corporate bonds pay |
| A-S | Strong | Buy | 42 bp more than A-5. Loses 5.6% of principal in a repeat of the worst vintage; pays 36 bp more than corporate bonds with the same expected loss |
| B | Adequate | Not recommended | Written off in a repeat of the worst vintage. Expected loss of 84 bp a year against a spread of 116 |
| C | Adequate | Not recommended | Written off in a repeat of the worst vintage. Expected loss of 113 bp a year against a spread of 233 |
| X-A, X-B | Interest only | Neutral | Spreads below high-grade corporates; early liquidations cut their income |
| A-3, A-SB | Very strong | Review only | No fund reports a valuation |
| D-RR to K-RR | Adequate to Weak | Review only | Retained under the risk retention rules |

51 of 52 loans are current. One $5.0m loan is with the special servicer, appraised above its debt. One office loan, 1812 North Moore ($24.9m), earns 0.85 times its debt service against 1.55 at underwriting and supplies 38% of what repays Class A-2 in 2029.

### BANK 2017-BNK9

| Class | Credit view | Recommendation | Why |
|---|---|---|---|
| A-SB, A-4 | Very strong | Buy | Repaid within a year; no loss in any scenario; pay 32 to 38 bp more than high-grade corporate bonds |
| A-S | Very strong | Buy | 184 bp over Treasuries, 101 more than A-4, and no loss in any scenario. The risk is late repayment: its yield falls from 6.6% to 4.8% if loans extend. Valued by one fund |
| B | Very strong | Review only | No loss in any scenario, but no fund reports a valuation |
| C | Weak | Review only | Loses principal with income 15% lower; no fund valuation |
| D | Weak | Avoid | Valued at 64 cents on the dollar. Whole only if one office building fetches 94% of its last appraisal |
| E, F, G | Weak | Review only | Owed interest; G has lost $21.6m; E and F need that building to fetch more than its appraisal |
| X-A | Interest only | Review only | In its last months. The funds' valuation is more than the class is paid at the speed interest-only classes are quoted at, so it cannot be read as a yield |

The junior classes turn on one loan. Duane Morris Plaza ($105.3m, 15% of the pool) is paying, with its maturity extended to November 2029, but the building earns 75% less than underwritten and was last appraised at $70.9m. At that appraisal less 10%, Classes E, F and G are lost and Class D loses 6%.

## Read first

| File | What it is |
|---|---|
| `reports/CMBS research summary.pdf` | One page: the findings, what they mean for the two deals, and what was tested and changed |
| `reports/CMBS investment review of BANK 2024-BNK47.pdf` | The review of the newer deal: the loans today, stress scenarios, the record, prices, and a view on every class |
| `reports/CMBS investment review of BANK 2017-BNK9.pdf` | The review of the older deal, with its losses so far set against the model |
| `reports/CMBS what the record and the market say.md` | The evidence behind the main result, table by table |
| `cmbs/README.md` | The model: modules, conventions, and what is not modelled |

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                  # 116 tests, about half a minute, no network needed
python run_cmbs_tieout.py bnk9       # a deal against its prospectus, every trustee statement on file, and its liquidations (bnk47 or bnk9)
python run_cmbs_market_panel.py      # what the market pays to move down the stack, from the saved panel
python run_cmbs_review.py bnk9       # a deal today: tables in outputs/cmbs_review/ and the PDF in reports/ (bnk47 or bnk9)
python run_cmbs_memo.py              # the one-page summary
python run_cmbs_relative_value.py    # the newer deal's classes compared at issue, on its issuance prices
```

The PDF steps need Node with Playwright and its Chromium (`npm install playwright && npx playwright install chromium`); `python run_cmbs_review.py bnk9 --no-pdf` skips it.

### Adding a deal

The second deal was entered from its public filings with no deal-specific parsing, and a third on the same shelf would go the same way:

1. Describe its classes in `cmbs/deals/<deal>.json`: balances, coupons, the order of payment, any retained share. `cmbs/prospectus.py` reads the planned balance schedule and the tables to check against from the filed prospectus. A prospectus or statement kept in the repository is zipped first: `python -m cmbs.filings FOLDER`.
2. Save the loan-level file it filed at its offering (Form ABS-EE, Exhibit 102). `cmbs/absee.py` builds the loan tape from it.
3. `python run_cmbs_history.py <deal> --download FOLDER --loan-files YYYY-MM ...` collects every monthly trustee statement and the loan files for the months needed.
4. Register it in `cmbs/library.py`, run `python run_cmbs_tieout.py <deal>`, and write its narrative in `cmbs/narrative_<deal>.py`.

The engine refuses structures it has not been verified for: exchangeable classes, coupons of the pool rate less a strip, loans that are not fixed-rate Actual/360.

The record and the market panel are kept in the repository. To rebuild them from the SEC, which asks for a contact string with automated requests:

```bash
SEC_USER_AGENT="<your name and email>" python run_cmbs_rating_record.py FOLDER              # eleven annual filings
SEC_USER_AGENT="<your name and email>" python run_cmbs_market_panel.py --download FOLDER    # 28 quarterly data sets, about 450 MB each, cut down as they are read
SEC_USER_AGENT="<your name and email>" python run_cmbs_history.py bnk9 --download FOLDER    # a deal's monthly trustee statements, about 1.5 MB each, kept outside the repository
```

## Layout

| Path | Contents |
|---|---|
| `cmbs/` | The model: readers for the filings, loan engine, waterfall, credit scenarios, analytics, a deal as it stands today, the record, the market panel, the tests of use of capital, and the review |
| `cmbs/deals/` | One description per deal |
| `run_cmbs_*.py` | One script for each step, each with its usage at the top |
| `tests/` | Tie-outs to the prospectuses, the trustee statements, the loan files and the liquidations, and checks on every rule and saved result |
| `data/cmbs_public_samples/` | The public filings, rates, rating record and fund valuations the model reads. Each folder has a `SOURCE.txt` saying where and when each file was obtained. Filed web pages are kept zipped, one page to a file (`NAME.htm.zip` holds `NAME.htm`); the code reads them as they are, and unzipping one opens it in a browser |
| `data/cmbs/` | The newer deal's loan tape as parsed from its prospectus |
| `outputs/` | Saved results of the scripts |
| `reports/` | The summary, the two reviews and the evidence note |

## Data

| Source | Used for |
|---|---|
| SEC EDGAR: prospectus, Annex A-1, pooling and servicing agreement, pricing announcements | Loan terms, class terms, the order of payments, prices at issue |
| SEC EDGAR: Form 10-D and Form ABS-EE | The trustee's monthly statements (93 months across the two deals) and the servicer's loan-level files |
| SEC EDGAR: S&P Global Ratings, Form NRSRO, Exhibit 1 | How often each rating has defaulted, for CMBS classes and for companies |
| SEC Form N-PORT data sets | How registered funds value each class, for these deals and for 602 conduit deals |
| US Treasury | The Treasury curve and the high-quality corporate bond curve |
| Federal Reserve Banks of New York and St. Louis | SOFR, repo haircuts, corporate index spreads |
| KBRA conduit default and loss study, July 2025 | Historical default and loss rates of conduit loans, as reported in its press release |

## Limits

- Two transactions on one shelf are modelled. The model refuses deal structures it has not been verified for.
- The engine has been run against two real liquidations. It was within 4% of the principal lost on one and 17% low on the other; advances for taxes and insurance, and the timing of the servicer's appraisals, are the main gaps.
- The record is one agency's, for every CMBS class it rated, in overlapping windows. It gives how often classes defaulted, not how much they lost; that comes from the model. It is read at a class's rating at issue: current ratings are not in the filings used. In the older deal a class that is owed interest, or has lost credit support, is given no figure from the record.
- Four of the eleven ten-year windows start in 2005 to 2008, and the pricing conclusions for the AA class turn on them. The three-year windows used for the older deal start between 2012 and 2022 and hold no crisis at all.
- The scenarios are not forecasts, and no probability is attached to any one of them.
- Prices are fund valuations, not trades, several months old. Several classes are valued by one fund each, and funds that share a pricing service report one price: the 14 funds valuing the older deal's largest class report four.
- The public record has gaps: two of the newer deal's monthly loan-level filings are defective and are passed over, and the older deal's statements before September 2021 are in a layout the reader does not take.
- The rate at which the certificates can be financed is an assumption.
- Not modelled: nonrecoverability determinations, new advances for taxes and insurance, yield maintenance, the clean-up call. `cmbs/README.md` has the full list.
