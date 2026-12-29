# What the record and the market say about conduit CMBS classes

This note sets out the evidence behind the investment review of BANK 2024-BNK47: how often rated CMBS classes have defaulted, what the market pays to hold them, and whether the pay covers the risk. It is an analytical exercise on public data, not investment advice.

## Result

- **A rating on a CMBS class has meant far more risk than the same rating on a company.** Over ten-year windows starting 2005 to 2015, 8.4% of AA- CMBS classes and 11.3% of single-A classes defaulted. For companies with those ratings the figures are 0.0% and 0.3%. The CMBS classes have the record of companies rated BB and BB-.
- **It is not only the 2008 crisis.** In the seven start years after it, 2.5% of AA- classes and 5.4% of single-A classes defaulted. The latest three-year window, 2022 to 2025, is the worst of eleven for single-A classes, at 9.4%.
- **With the crisis years in the record, the first step down is not paid for.** In 2026 the AA class pays a median 46 basis points more than the junior AAA class, across 89 deals (67 basis points across 225 deals since 2019), for 7.3 points more defaults over ten years. That covers the extra losses only if a default costs less than 62% of the class. An AA conduit class pays 139 basis points over Treasuries; BB corporate bonds of the same life pay about 258.
- **Without them, it is.** On the seven start years after 2008 the AA class defaulted 2.2 points more often than AAA, which 46 basis points a year covers even if every default takes the whole class, and its record is that of companies rated BB+. Section 3 sets the two side by side.
- **The junior AAA class is the better-paid step.** It pays 40 basis points more than the last senior class. In the record 1.1% of AAA classes defaulted within ten years.

The first two rest on a rating agency's own filings with the SEC. The others rest on fund valuations, which are not trades, and on a model's view of how much a class loses when it defaults.

## The data

| Source | What it gives | Size |
|---|---|---|
| S&P Global Ratings, Form NRSRO, Exhibit 1, annual filings of 2016 to 2026 | The share of ratings outstanding at the start of a window that had defaulted by its end, for CMBS classes and for companies | Eleven ten-year windows (starting 2005 to 2015), eleven three-year and eleven one-year |
| SEC Form N-PORT data sets, 2019q4 to 2026q3 | The value each registered fund puts on each holding at a month-end | 569,110 holdings; 96,084 class-months on 3,071 classes of 602 conduit deals |
| US Treasury | Month-end par yield curves; the high-quality corporate bond curve | |

`run_cmbs_rating_record.py` and `run_cmbs_market_panel.py` rebuild both from the SEC.

## 1. How often rated classes defaulted

Share of ratings that defaulted within ten years, by rating at the start, for S&P-rated CMBS classes:

| Rating at the start | 2005 | 2006 | 2007 | 2008 | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | Average |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AAA | 0.8 | 2.1 | 3.4 | 3.3 | 0.8 | 0.4 | 0.0 | 0.0 | 0.0 | 0.3 | 0.9 | 1.1 |
| AA- | 3.4 | 15.4 | 27.1 | 29.2 | 6.5 | 1.1 | 1.6 | 0.0 | 0.7 | 3.1 | 4.6 | 8.4 |
| A | 6.2 | 19.4 | 30.4 | 30.8 | 12.0 | 5.0 | 4.2 | 2.7 | 2.6 | 3.7 | 7.7 | 11.3 |
| BBB | 17.2 | 32.9 | 44.3 | 46.6 | 23.9 | 11.6 | 8.1 | 6.4 | 3.6 | 4.1 | 6.0 | 18.6 |
| BBB- | 25.3 | 40.6 | 52.5 | 52.6 | 35.1 | 20.4 | 12.4 | 8.1 | 5.5 | 5.6 | 7.9 | 24.2 |

The same for companies, averaged over the same start years, with the company rating whose record each CMBS rating matches:

| Rating | CMBS classes | Companies | Company rating with the CMBS record |
|---|---|---|---|
| AAA | 1.1% | 0.0% | BBB |
| AA- | 8.4% | 0.0% | BB |
| A | 11.3% | 0.3% | BB- |
| BBB | 18.6% | 0.7% | B |
| BBB- | 24.2% | 2.2% | B |

Four things to know about these figures.

- **The windows overlap.** They are not eleven independent trials, and four of the eleven start in 2005 to 2008.
- **A rating at the start of a window is not a rating at issue.** The classes are of every age.
- **A default on a class includes a missed interest payment.** It is not the same event as a company's default, and the loss that follows differs.
- **AAA is one row.** The record cannot tell a senior AAA class with 30% of the pool beneath it from a junior one with 15%.

## 2. What the market pays

Median spread over Treasuries of classes of ten-year deals with eight years or more to run:

| Year | Last senior class | Junior AAA (A-S) | AA (B) | Single-A (C) | Class D |
|---|---|---|---|---|---|
| 2019 | 85 | 112 | 136 | 181 | 248 |
| 2020 | 109 | 145 | 223 | 389 | 562 |
| 2021 | 70 | 93 | 117 | 172 | 262 |
| 2022 | 126 | 183 | 218 | 312 | 428 |
| 2023 | 144 | 212 | 308 | 466 | 806 |
| 2024 | 98 | 141 | 179 | 224 | 464 |
| 2025 | 86 | 122 | 154 | 199 | 347 |
| 2026 | 77 | 111 | 139 | 198 | 371 |

Classes are named by their usual rating at issue: Class B is rated AA or AA-, and Class C single-A or A-. The record figures used here are those for AA- and A; for A- the average is 14.2%.

As a check on the method, BANK 2024-BNK47 priced its last senior class at 95 basis points over Treasuries in June 2024. The panel's median for 2024 is 98.

The gap between two classes of the same deal in the same month does not depend on how long the classes run, because they repay together. Median gap, in basis points:

| Step | 2019 to 2026 | Middle half | Deals, 2019 to 2026 | 2026 | Deals, 2026 | Bonds near par |
|---|---|---|---|---|---|---|
| Junior AAA over the last senior class | 47 | 33 to 74 | 372 | 40 | 200 | 40 |
| AA over junior AAA | 67 | 35 to 125 | 225 | 46 | 89 | 44 |
| Single-A over junior AAA | 177 | 94 to 317 | 248 | 108 | 100 | 90 |
| Single-A over AA | 123 | 64 to 216 | 260 | 85 | 80 | 67 |

The panel's 2026 runs to July.

## 3. Is the step paid for?

Set the extra spread against the extra defaults. Ten years of the extra spread is used up if a default costs the share of principal in the last column.

| Step | Extra spread, 2026 | Extra defaults over ten years | Loss on default at which the pay is used up |
|---|---|---|---|
| Junior AAA to AA | 46 bp a year | 7.3 points | 62% |
| Junior AAA to single-A | 108 bp a year | 10.2 points | 106% |
| AA to single-A | 85 bp a year | 2.9 points | more than 100% |

The record does not say how much a class lost when it defaulted. The model does, for one deal: Classes B and C of BANK 2024-BNK47 are 4.5% and 1.7% of the pool, and a loss that reaches either takes all of it. On that footing the step into the AA class is not paid for, and the step from AA to single-A is.

That comparison asks only whether the pay covers the expected loss. It leaves nothing for bearing the risk. Corporate bonds pay far more than their expected loss: BB bonds have defaulted 6.5% of the time over ten years and pay about 258 basis points at seven years. An AA conduit class, with 8.4%, pays 139.

Leaving out the four start years of 2005 to 2008 changes the answer for the AA step. On the seven later windows the AA class defaulted 2.2 points more often than AAA, and 46 basis points a year covers that even if every default takes the whole class. The step is paid for unless the decade includes an episode like the last one.

| | All eleven start years | Start years 2009 to 2015 |
|---|---|---|
| AA- classes that defaulted within ten years | 8.4% | 2.5% |
| Single-A classes | 11.3% | 5.4% |
| Extra defaults, AA- over AAA | 7.3 points | 2.2 points |
| Loss on default at which 46 basis points a year is used up | 62% | never |
| Company rating with the AA- record | BB | BB+ |
| Class B of BANK 2024-BNK47 against corporate bonds with its expected loss | 228 bp short | 111 bp short |
| Class C | 149 bp short | 78 bp short |

The last two rows are why the review's calls do not turn on the choice: a loss that reaches either class takes all of it, so each fails the tests on either record.

## What this did to the review

| Class | Before | Now | Why |
|---|---|---|---|
| A-S | Buy | Buy | Passes all three tests of use of capital. Its loss in a repeat of the worst vintage is 5.6% of principal, up from 0.9% to 2.9% before appraisal reductions were modelled |
| B | Not recommended | Not recommended | Expected loss of 84 basis points a year against a spread of 116. Corporate bonds with that expected loss pay 344 |
| C | Neutral | Not recommended | Expected loss of 113 basis points a year against a spread of 233. Corporate bonds with that expected loss pay 381 |

Two statements in the first version of the review were withdrawn. It said Class A-S earns at least as much as Class A-5 in every scenario; with appraisal reductions modelled it earns 5.46% against 5.63% when the worst vintage's defaults come early. And it judged Classes B and C against a yardstick of 13% for the chance of a repeat, which was a rough count of bad vintage years; the record replaces it.

## Limits

- The record is one agency's, for every CMBS class it rated. It is not a record of conduit classes alone, or of this deal's sponsors.
- What a class loses when it defaults comes from a model of one deal. The model's handling of losses has since been run against a second deal's real liquidations (see the README).
- Prices are fund valuations, mostly from pricing services. Mezzanine classes are held by few funds.
- A class's remaining life in the market panel is taken from its deal's year and term. Spread levels are good to a few basis points; gaps between classes of one deal do not depend on it.
- Corporate spreads are index levels of late 2026.

## Reproduce

```bash
SEC_USER_AGENT="<name and email>" python run_cmbs_rating_record.py FOLDER       # the record, from eleven filings
SEC_USER_AGENT="<name and email>" python run_cmbs_market_panel.py --download FOLDER   # the panel, from 28 quarterly data sets
python run_cmbs_market_panel.py      # the tables in section 2 and 3, from the saved panel
python run_cmbs_review.py bnk47      # the review
```
