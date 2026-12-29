# CMBS cash flow model

A loan-level cash flow engine and bond waterfall for sequential-pay conduit CMBS,
built and checked against two deals: BANK 2024-BNK47 (`bnk47`) and BANK 2017-BNK9 (`bnk9`).

```bash
python run_cmbs_tieout.py bnk9       # a deal against its prospectus, every trustee statement on file, and its liquidations
python run_cmbs_market_panel.py      # what the market pays to move down the stack
python run_cmbs_review.py bnk9       # a deal as it stands today: a view on every class
python run_cmbs_relative_value.py    # the newer deal's classes compared at issue, on its issuance prices
python -m pytest -q
```

## Modules

| File | What it does |
|---|---|
| `library.py` | The deals on file and the checks each is put through: load, base case, statement replay (one month or every month), tie-out summary, the liquidations and appraisal reductions against the engine |
| `absee.py` | Builds a loan tape from the loan-level file every trust files with the SEC (Form ABS-EE), at the offering or at any monthly report |
| `prospectus.py` | Reads the tables a prospectus prints to check against: decrement tables, yield tables, the planned balance schedule |
| `statement.py` | Reads a trustee statement (Form 10-D): classes, cash collected and paid, loans, delinquencies, liquidations, interest shortfalls |
| `annex.py` | Parses a prospectus Annex A-1 (HTML from EDGAR) into a loan tape; used for the first deal |
| `filings.py` | Opens a saved filing that is a web page, which is kept zipped (`NAME.htm.zip` holds `NAME.htm`) |
| `loans.py` | Projects each loan monthly: Actual/360 interest, amortization, balloons, administrative fees, the interest reserve, voluntary prepayment (CPP, CPY or CPR) |
| `deal.py` | Loads a deal description (classes, coupons, payment order, planned balance schedule) from JSON |
| `deals/bank_2024_bnk47.json`, `deals/bank_2017_bnk9.json` | The two deals |
| `waterfall.py` | Monthly priority of distributions: interest, principal, loss allocation and reimbursement, shortfall carry-forward |
| `analytics.py` | Weighted average life, principal window, percent outstanding, price and yield |
| `bnk47.py` | The first deal under the names earlier scripts use; a thin wrapper on `library.py` |
| `credit.py` | Credit scenarios: per-loan (or per-fraction) default, extension, lag and severity, with servicer advancing, appraisal reductions, special servicing, workout and liquidation fees; scenario builders |
| `relative_value.py` | Quotes to prices, loss-adjusted yield and loss per class per scenario, first-loss and wipe-out breakevens |
| `pricing.py` | Spread grid (matrix pricing) and model-implied value from probability-weighted scenarios |
| `today.py` | A deal at a trustee report: each loan against underwriting, each class's balance, a forward run from there, and prices from fund valuations |
| `review.py` | Scenarios from today, the rules for a credit view and a recommendation, the break-even chance of a severe loss, and what a property must fetch for a class to be whole |
| `review_page.py` | The tables, exhibits and standing notes of a review, the same for every deal |
| `narrative_bnk47.py`, `narrative_bnk9.py` | What is particular to each deal's review; every statement of fact is asserted before it is written |
| `record.py` | How often rated CMBS classes and rated companies have defaulted, from S&P's filings with the SEC |
| `capital.py` | Three tests of use of capital: paid for a bad case, pays more than corporate bonds with the same expected loss, yields more than its financing |
| `market.py` | Prices of every conduit class from fund holdings, and the gap in spread between classes of the same deal |
| `report.py`, `render_pdf.js` | Layout, charts and the PDF step for the review |
| `deals/bnk47_quotes_issuance.json` | The deal's actual issuance prices, from the prospectus fair value table |
| `grids/` | The spread grid from the deal's own June 2024 pricing |
| `deals/bnk47_scenario_weights_example.json` | The format for an investor's own scenario probabilities. Not used unless asked for |

## What it is checked against

For each deal (`run_cmbs_tieout.py <deal>`):

- The prospectus decrement and price/yield tables at 0, 25, 50, 75 and 100% CPP, and the weighted average lives.
- Every monthly trustee statement on file, each re-run from the position the statement opens with: the pool's net
  rate, each class's rate, interest, principal, loss, unpaid interest and balance. Interest reserve months included.
- The same statements carried forward in one run from the first month's opening position, on the trust's actual
  collections, the engine keeping its own balances and unpaid interest in between.
- The servicer's latest loan file: the balance of every loan still on its original schedule.

For the first deal also: the certificate summary, the A-SB schedule month by month, and the prices at issue.

For the second deal also, because it has had them (`library.workouts`, `library.appraisal_reductions`):

- Each liquidation. The engine is given the month the loan first missed a payment, the month it was sold and what
  the sale fetched, and its advances, fees, withheld interest and loss are set against the trustee's.
- Interest withheld under appraisal reductions, month by month, against net interest times the reduction as a share
  of the balance.
- Special servicing fees repaid to the trust when a loan is sold.

## A vertical retained interest

Where the sponsors keep a share of every class as one interest (BANK 2017-BNK9: 5%), the deal description gives it as
`retained_share`. The classes described are then the other certificates, and the waterfall runs on their share of every
dollar collected and lost.

## Credit scenarios

A loan outcome says when the loan defaults (a given month, or at maturity), how
long until liquidation, and the severity. Severity is on one of two bases:

- `net`: the principal loss to the trust as a share of the balance at default,
  all costs included, which is how published loss studies measure it.
- `gross`: what the property fetches. The liquidation fee, advances and
  interest on advances (at Prime, 7.25% in December 2026) come out of that first.

While a loan is in default its scheduled interest and amortization are advanced,
so the bonds keep receiving them, and special servicing fees are charged to the
trust. Four months after the first missed payment an appraisal is assumed, equal
to what the property later fetches; from then on interest is advanced only
against 90% of it (an appraisal reduction), so the junior classes go short of
interest during the workout. Interest already withheld counts in what is owed.
At liquidation the proceeds repay the fee, the advances and interest on them,
and the special servicing fees the trust has borne on the loan (which go back
to the classes as interest), then principal, then the interest that was not
advanced, which is the order the pooling and servicing agreement sets. An
extended loan pays a 1% workout fee on every payment from its original maturity.
A loan already in default when a projection starts carries in what the trustee
reports for it: advances outstanding, interest withheld so far, the appraisal
reduction in force and the fees already charged. Where a scenario is run at a
prepayment speed, as for the interest-only classes, the speed applies only to
loans the scenario leaves alone: a loan that is to default or be extended does
not prepay first, and a defeased loan does not prepay. `refinance_test` builds outcomes loan by loan from underwritten cash flow,
a debt yield hurdle and a liquidation cap rate; `uniform_default` applies the
same default share to every loan.

`run_cmbs_relative_value.py` runs as of the deal's settlement date from the cut-off pool.

## The deal today

`run_cmbs_review.py` starts from the latest trustee report instead.

- **Position.** Class balances and unpaid interest come from the distribution
  statement; each loan's balance, terms, payment status and latest property
  income come from that month's loan-level file. The loan engine starts at the
  first due date after the report, on the loans as they then stand, and the
  waterfall starts from the statement. A month whose loan-level filing does not
  add up to the certificates is passed over for the one before.
- **Loans already in default** are liquidated a year after the report at their
  latest appraisal less 10% (`LoanOutcome.proceeds`), with their workout so far
  carried in. Defeased loans are left out of every scenario.
- **Income today.** Net cash flow reported for part of a year is annualised and
  set against the underwritten figure. Cooperative housing loans and statements
  more than 18 months old are left out. The refinancing test then runs on
  today's income.
- **A buyer's view.** `today.view_from` drops the distributions already paid,
  restates each class to its outstanding balance and accrues interest from the
  start of the month before the next distribution, so every analytic works as of
  a settlement date.
- **Prices.** Each class's latest fund valuation is turned into a spread over
  Treasuries on its own date and applied to today's curve. Both steps use the
  cash flows prices are quoted on, every loan paying as scheduled
  (`project(..., as_quoted=True)`); the yield a class then earns is worked out
  scenario by scenario. A class valued above 1,000 basis points is priced for a
  loss and its last price is carried instead. An interest-only class valued at
  more than it would be paid at the quoting speed is given no price or yield at
  all. The Treasury curve includes bills, so a class with months to run is set
  against a bill and not the one-year note.
- **Views.** Fixed rules, in `review.RULES` and `review.RECOMMENDATIONS`. The
  credit view comes from the scenarios. The chance that a class defaults comes
  from the record of rated classes (`record.py`): the share of classes with its
  rating that defaulted within ten years, averaged over windows starting 2005 to
  2015, or within three years where the loans mostly fall due within three.
  A class that is owed interest, or whose credit support has fallen below its
  level at issue, is given no figure from the record. `review.use_on_later_windows`
  repeats the tests on the ten-year windows that start after 2008. Expected loss is the
  chance times what the class loses in the worst-vintage scenarios. A class is a
  Buy only if it passes the three tests in `capital.py`.

## Pricing

Three sources of a price for a class, compared side by side by the runner:

- **Quote.** A price, yield or spread per class. The default file holds the
  deal's issuance prices: the underwriters' pricing announcement gives spread,
  yield and price for the offered classes, and the prospectus gives a fair value
  for all sixteen. The model reproduces the published yields at the published
  prices to four decimals for the eight offered principal classes. The six
  retained classes were sold together at one price, so their individual prices
  are an allocation.
- **Spread grid.** Spread by pricing bucket (rating and position) and average
  life, over a benchmark curve, run through base-case cash flows. The June 2024
  grid is built from this deal's own pricing, so it reprices the deal by
  construction; its use is as a template to update with current levels or apply
  to another deal. It has no levels below single-A. Interest-only classes are
  priced at 100% CPY, an assumed convention that lands within two cents of the
  actual prices.
- **Model-implied value.** Runs only when the investor supplies scenario
  probabilities (`--weights`). Scenario cash flows weighted by those
  probabilities. At the market price this gives a loss-adjusted spread, and the
  spread given up to expected losses; discounted at the benchmark plus a
  required premium it gives a price. The default premium is the grid's AAA
  spread at the class's tenor, a floor for liquidity with no reward for credit
  risk, so for junior classes the model price sits far above the market price
  and the gap is the risk premium the market charges.

## Not yet modeled

- Nonrecoverability determinations before liquidation, and new servicing advances
  for taxes, insurance and property protection (those outstanding on a loan
  already in default are carried in).
- An appraisal that differs from the eventual sale price, or changes over the workout;
  payments a borrower makes while in default.
- Yield maintenance and prepayment premium allocation.
- Class V (excess interest after the anticipated repayment date) and Class R.
- The clean-up call.
- Any deal with exchangeable classes or "WAC minus" coupons: `load_deal` refuses these.
- Loans that are not fixed-rate Actual/360.
- Property income adjusted for leases signed but not yet paying.
- Trustee statements in the layout used before late 2021.
