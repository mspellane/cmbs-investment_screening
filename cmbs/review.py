"""Review of a deal as it stands today: stress scenarios, prices, and a view on each class.

Scenarios run forward from the latest trustee report. Prices come from the valuations registered funds report to the
SEC, carried to today at an unchanged spread. The chance that a class defaults comes from the record of rated CMBS
classes (cmbs.record), and whether it is a good use of capital from three tests (cmbs.capital). Views follow fixed
rules, set out in RULES and RECOMMENDATIONS, and are the same for every deal.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import analytics, capital, library, pricing, today
from . import record as rec
from .credit import LoanOutcome, refinance_test, spread_default, uniform_default
from .waterfall import WaterfallResult

# Lending terms a loan must meet to refinance at maturity, and the yield at which a failed property is sold.
MIN_DEBT_YIELD = 0.09
CAP_RATE = 0.075
# Conduit loans 1995 to the first quarter of 2025, from KBRA's default and loss study of July 2025.
HISTORY = {"default_rate": 0.169, "loss_rate": 0.044, "worst_default_rate": 0.327, "worst_loss_rate": 0.163, "worst_vintage": 2008,
           "source": "KBRA, Conduit CMBS Default and Loss Study Update, July 2025"}
BASE = "No further defaults"
TODAY = "Today's income"
MILD = (TODAY, "Income 15% lower", "Income 30% lower", "Historical average")
WORST = ("Worst vintage", "Worst vintage, early")
EARLY_YEARS = 4         # the early worst-vintage scenario spreads its defaults over this many years
SMALL_LOSS = 25.0       # % of principal: a class that keeps more than the rest of it in a worst-vintage repeat earns the second-best credit view
NO_LOSS = 0.05          # % of principal treated as no loss
MARGIN_BP = 10.0        # a class must pay this much more than corporate bonds with the same expected loss
SHORT_WINDOW = 3        # years: the record's window for a deal whose loans mostly fall due within it; ten years otherwise
DISTRESSED_BP = 1000.0  # a class valued at a spread above this is priced for a loss: its last price is carried, not its spread
LATER_START = 2009      # the first start year of the ten-year windows that leave out the 2005 to 2008 crisis years
HQM = library.SAMPLES / "rates_direct"

RULES = [
    ("Very strong", "Loses no principal in any scenario, including a repeat of the worst vintage on record."),
    ("Strong", f"Loses principal only in a repeat of the worst vintage, and keeps more than {100 - SMALL_LOSS:.0f}% of it."),
    ("Adequate", "Loses no principal at the historical average loss or with every property's income 30% lower, but most or all of it in a repeat of "
                 "the worst vintage."),
    ("Weak", "Loses principal at the historical average loss, or on today's income, or with income up to 30% lower."),
]
RECOMMENDATIONS = [
    ("Buy", "Not Weak, with a market price, and a good use of capital on all three tests: it earns more over its life than it loses in a bad case; it pays "
            f"at least {MARGIN_BP:.0f} basis points more than corporate bonds with the same expected loss; and it yields more than it costs to finance."),
    ("Neutral", "Very strong or Strong, but one of the three tests fails: safe enough to hold, and paying no more than the same risk pays elsewhere. "
                "Interest-only classes are Neutral unless they pay more than high-grade corporate bonds and keep a yield above Treasuries in every scenario."),
    ("Not recommended", "Adequate, and one of the three tests fails."),
    ("Review only", "No registered fund reports a valuation of the class, or its valuation cannot be read as a yield, or the class is retained under the risk "
                    "retention rules and is not for sale."),
]
STANDING = ("The record is read at a class's lowest rating at issue. A class that is owed interest, or whose credit support has fallen below its level at "
            "issue, is no longer what that rating described: it is given no figure from the record and cannot pass the tests of use of capital.")


@dataclass
class Review:
    key: str
    position: today.Position
    reference: str             # the senior class the junior classes are set against
    record_years: int          # the window of the default record used
    as_of: date
    settlement: date
    curve: dict
    curve_date: date
    scenarios: dict            # label -> what it assumes
    pools: pd.DataFrame        # one row per scenario
    events: dict               # label -> loans that default or extend
    runs: dict                 # label -> WaterfallResult from the buyer's settlement date
    classes: pd.DataFrame      # one row per class
    losses: pd.DataFrame       # class x scenario, % of principal outstanding
    yields: pd.DataFrame       # class x scenario, %
    lives: pd.DataFrame        # class x scenario, years
    breakeven: pd.DataFrame    # junior classes: chance of a worst-vintage repeat at which they earn no more than the reference
    record: pd.DataFrame       # the record of rated classes and companies
    hurdles: capital.Hurdles
    hurdle_month: str
    hurdle_points: dict


# ---------------------------------------------------------------------------------------------------------------
# rules

def credit_view(losses: dict) -> str:
    """`losses`: scenario -> % of the class's principal written off."""
    mild = max(losses[s] for s in (BASE,) + MILD)
    worst = max(losses[s] for s in WORST)
    if max(mild, worst) < NO_LOSS:
        return "Very strong"
    if mild < NO_LOSS:
        return "Strong" if worst < SMALL_LOSS else "Adequate"
    return "Weak"


def recommend(view: str, offered: bool, priced: bool, good_use: bool = False, margin_bp: float = float("nan"), keeps_spread: bool = True) -> str:
    """good_use: the class passes the three tests of use of capital. margin_bp and keeps_spread are for interest-only
    classes: the spread over high-grade corporate bonds, and whether the yield stays above Treasuries in every scenario."""
    if not offered or not priced:
        return "Review only"
    if view == "Interest only":
        return "Buy" if margin_bp >= MARGIN_BP and keeps_spread else "Neutral"
    if view == "Weak":
        return "Avoid"
    if good_use:
        return "Buy"
    return "Neutral" if view in ("Very strong", "Strong") else "Not recommended"


# ---------------------------------------------------------------------------------------------------------------
# what the same safety pays elsewhere

def corporate_points() -> tuple[dict, str]:
    """Spread of corporate bonds rated single-A or better over Treasuries at 2, 5 and 10 years, bp, and the month.
    From the Treasury's high-quality market curve and its own Treasury curve, both as monthly averages."""
    corporate = pd.read_csv(HQM / "treasury_hqm_par_yields.csv").set_index("month")
    treasury = pd.read_csv(HQM / "treasury_monthly_average_yields.csv").set_index("month")
    month = corporate.index[-1]
    return {float(y): 100.0 * float(corporate.loc[month, f"years_{y}"] - treasury.loc[month, f"years_{y}"]) for y in (2, 5, 10)}, month


def corporate_spread(points: dict, years: float) -> float:
    tenors = sorted(points)
    return float(np.interp(years, tenors, [points[t] for t in tenors]))


# ---------------------------------------------------------------------------------------------------------------
# scenarios

def scenario_set(position: today.Position, income_tape: pd.DataFrame) -> tuple[dict, dict]:
    """Label -> loan outcomes, and label -> one sentence on what the scenario assumes."""
    skip = position.settled
    h = HISTORY
    refi = lambda cut: refinance_test(income_tape, cut, MIN_DEBT_YIELD, CAP_RATE, skip=skip)
    average = dict(fraction=h["default_rate"], severity=h["loss_rate"] / h["default_rate"], lag_months=18, skip=skip)
    worst = dict(fraction=h["worst_default_rate"], severity=h["worst_loss_rate"] / h["worst_default_rate"], lag_months=24, skip=skip)
    outcomes = {
        BASE: [],
        TODAY: refi(0.0),
        "Income 15% lower": refi(0.15),
        "Income 30% lower": refi(0.30),
        "Historical average": uniform_default(position.tape, **average),
        "Worst vintage": uniform_default(position.tape, **worst),
        "Worst vintage, early": spread_default(position.tape, first_period=11, years=EARLY_YEARS, **worst),
    }
    terms = f"a debt yield of {100 * MIN_DEBT_YIELD:.0f}%; a property that fails is sold at a {100 * CAP_RATE:.1f}% yield on its income"
    held = len(position.known)
    sold = "" if not held else (f" The loan already in default is sold at its latest appraisal less {100 * today.APPRAISAL_HAIRCUT:.0f}%." if held == 1 else
                                f" The {held} loans already in default are sold at their latest appraisals less {100 * today.APPRAISAL_HAIRCUT:.0f}%.")
    says = {
        BASE: "Every loan pays to maturity and repays." + sold,
        TODAY: f"Each loan must refinance at maturity on the income its property reports today, at {terms}.",
        "Income 15% lower": "The same test with every property's income 15% below today's.",
        "Income 30% lower": "The same test with every property's income 30% below today's.",
        "Historical average": f"{100 * h['default_rate']:.1f}% of every loan defaults at maturity and {100 * h['loss_rate']:.1f}% of the pool is lost: the record of all conduit loans since 1995.",
        "Worst vintage": f"{100 * h['worst_default_rate']:.1f}% of every loan defaults at maturity and {100 * h['worst_loss_rate']:.1f}% of the pool is lost: the record of loans made in {h['worst_vintage']}.",
        "Worst vintage, early": f"The same defaults and losses, with the defaults coming in equal parts over the next {EARLY_YEARS} years.",
    }
    return outcomes, says


def breakeven_probability(base: WaterfallResult, stress: WaterfallResult, prices: dict, name: str, reference: str) -> float:
    """Chance of the stress at which a class, bought at its price, yields no more than the reference class. 1.0 if it never does."""
    runs = {"base": base, "stress": stress}

    def mixed_yield(which: str, p: float) -> float:
        cash, months = pricing.expected_cash(runs, {"base": 1.0 - p, "stress": p}, which)
        cost = base.deal.classes[which].balance * prices[which] / 100.0 + analytics.accrued_interest_at_settlement(base, which)
        return analytics.yield_of_cash(cash, months, cost)

    gap = lambda p: mixed_yield(name, p) - mixed_yield(reference, p)
    if gap(1.0) >= 0.0:
        return 1.0
    if gap(0.0) <= 0.0:
        return 0.0
    low, high = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if gap(mid) > 0.0 else (low, mid)
    return high


def income_fall_before_loss(position: today.Position, income_tape: pd.DataFrame, name: str, ceiling: float = 0.95) -> float | None:
    """How far every property's income must fall from today's before a class loses principal. None if it never does."""
    skip = position.settled

    def lost(cut: float) -> float:
        if position.state[name].balance <= 0.0:
            return 0.0
        _, result = today.project(position, refinance_test(income_tape, cut, MIN_DEBT_YIELD, CAP_RATE, skip=skip))
        return 100.0 * result.class_series(name, "realized_loss").sum() / position.state[name].balance

    if lost(ceiling) < NO_LOSS:
        return None
    if lost(0.0) >= NO_LOSS:
        return 0.0
    low, high = 0.0, ceiling
    while high - low > 2e-3:
        mid = 0.5 * (low + high)
        low, high = (low, mid) if lost(mid) >= NO_LOSS else (mid, high)
    return high


def proceeds_before_loss(position: today.Position, loan_id: int, name: str, lag_months: int = 18) -> float | None:
    """The least a loan's property can fetch, if the loan defaults at maturity, without a class losing principal; all
    else as with no further defaults. Dollars to the trust. None if the class loses nothing even when it fetches nothing."""
    balance = position.state[name].balance

    def lost(proceeds: float) -> float:
        outcome = LoanOutcome(loan_id=loan_id, default_at_maturity=True, lag_months=lag_months, severity_basis="gross", proceeds=proceeds)
        _, result = today.project(position, [outcome])
        return 100.0 * result.class_series(name, "realized_loss").sum() / balance

    high = 2.0 * float(position.loans.loc[loan_id, "balance"])
    if balance <= 0.0 or lost(0.0) < NO_LOSS:
        return None
    if lost(high) >= NO_LOSS:
        return float("inf")
    low = 0.0
    while high - low > 50_000.0:
        mid = 0.5 * (low + high)
        low, high = (mid, high) if lost(mid) >= NO_LOSS else (low, mid)
    return high


# ---------------------------------------------------------------------------------------------------------------
# the review

def record_window(position: today.Position) -> int:
    """Years of the default record to read: the short window where the loans mostly fall due within it."""
    loans = position.loans
    report = pd.Timestamp(year=position.report_month[0], month=position.report_month[1], day=1)
    years = (loans["maturity"] - report).dt.days / 365.25
    return SHORT_WINDOW if float((years * loans["balance"]).sum() / loans["balance"].sum()) <= SHORT_WINDOW else capital.WINDOW


def build(key: str, as_of: date, settle_days: int = 2) -> Review:
    position = today.load_position(key)
    deal = position.deal
    settlement = as_of + timedelta(days=settle_days)
    income_tape = today.current_income_tape(position.tape, position.loans)
    outcomes, says = scenario_set(position, income_tape)

    runs, io_runs, pool_rows, events = {}, {}, [], {}
    pool_now = position.pool_balance
    for label, chosen in outcomes.items():
        pool, runs[label] = today.project(position, chosen, settlement=settlement)
        _, io_runs[label] = today.project(position, chosen, settlement=settlement, cpr=deal.io_pricing["cpr"], convention=deal.io_pricing["convention"])
        loans = pool.loans
        defaulted = loans[loans["default_period"] >= 0]
        extended = loans[(loans["extension_months"] > 0) & (loans["default_period"] < 0)]
        pool_rows.append({"scenario": label, "defaulted_pct": 100.0 * defaulted["cutoff_balance"].sum() / pool_now, "extended_pct": 100.0 * extended["cutoff_balance"].sum() / pool_now,
                          "pool_loss_pct": 100.0 * today.losses_from_today(position, pool), "loans_defaulted": int(defaulted["loan_id"].nunique()),
                          "loans_extended": int(extended["loan_id"].nunique())})
        touched = loans[(loans["default_period"] >= 0) | (loans["extension_months"] > 0)].copy()
        touched["outcome"] = np.where(touched["default_period"] >= 0, "Defaults", "Extended")
        events[label] = touched[["loan_id", "name", "outcome", "loss", "default_balance"]]
    base = runs[BASE]
    flows = lambda name, label=BASE: io_runs[label] if deal.classes[name].kind == "notional" else runs[label]

    # prices: each fund valuation becomes a spread on its own date, on the cash flows prices are quoted on, and that
    # spread on the same footing prices the class today. What the buyer then earns is worked out scenario by scenario.
    _, quoted_principal = today.project(position, settlement=settlement, as_quoted=True)
    _, quoted_io = today.project(position, settlement=settlement, as_quoted=True, cpr=deal.io_pricing["cpr"], convention=deal.io_pricing["convention"])
    quoted = lambda name: quoted_io if deal.classes[name].kind == "notional" else quoted_principal
    marks = today.spreads_at_marks(key, today.fund_marks(key))
    curve, curve_date = today.treasury_curve(settlement)
    points, hurdle_month = corporate_points()
    bonds = position.classes
    senior_marks = marks.loc[[c for c in marks.index if deal.classes[c].pricing_bucket == "AAA senior"]].sort_values("tenor_at_mark")
    retained = set(deal.meta.get("retained", []))
    outstanding = lambda name: base.deal.classes[name].balance > 0.5 if deal.classes[name].kind == "principal" else sum(base.deal.classes[r].balance for r in deal.classes[name].references) > 0.5

    rows = []
    for name, spec in deal.classes.items():
        if not outstanding(name):
            continue                                                 # paid off
        view = flows(name)
        balance = view.deal.classes[name].balance if spec.kind == "principal" else sum(view.deal.classes[r].balance for r in spec.references)
        tenor = analytics.pricing_tenor(view, name)
        window = analytics.principal_window(view, name) if spec.kind == "principal" else None
        owed = float(position.state[name].unpaid_interest)
        support, support_original = float(bonds.loc[name, "current_credit_support_pct"]), float(bonds.loc[name, "original_credit_support_pct"])
        row = {"class": name, "kind": spec.kind, "ratings": spec.rating, "offered": name not in retained, "original_balance": spec.balance, "balance": balance,
               "coupon_pct": 100.0 * float(view.class_series(name, "rate")[0]), "support_original_pct": support_original, "support_pct": support,
               "interest_owed": owed, "life_years": tenor, "window": f"{window[0]} to {window[1]}" if window else "",
               "treasury_pct": 100.0 * today.interpolate(curve, tenor), "corporate_bp": corporate_spread(points, tenor)}
        # the rating at issue still describes the class if it is owed no interest and its support has not fallen
        row["rating_stands"] = owed < 1.0 and (spec.kind == "notional" or support >= support_original - 0.005)
        if name in marks.index:
            mark = marks.loc[name]
            row |= {"price_basis": "funds", "funds": int(mark["funds"]), "distinct_prices": int(mark["distinct_prices"]), "face_held": float(mark["face_held"]),
                    "mark_date": mark["mark_date"], "mark_price": float(mark["mark_price"]), "mark_spread_bp": float(mark["spread_bp"])}
            if spec.kind == "notional":
                row |= {"mark_yield_quoted_pct": 100.0 * float(mark["yield_at_mark"]), "mark_yield_no_prepayment_pct": 100.0 * float(mark["yield_at_mark_no_prepayment"])}
                if row["mark_spread_bp"] < 0.0:
                    # the funds value the class at more than it would receive at the quoting speed: the convention does not
                    # describe how it is valued, so no spread, price or yield is read from it
                    row["price_basis"] = "unread"
        elif spec.pricing_bucket.startswith("AAA") and row["offered"] and len(senior_marks):
            # no fund holds it: indicative only, at the spread of the senior classes around it
            row |= {"price_basis": "neighbours", "funds": 0, "mark_spread_bp": float(np.interp(tenor, senior_marks["tenor_at_mark"], senior_marks["spread_bp"]))}
        if "mark_spread_bp" in row and row["price_basis"] != "unread":
            row["price_carried"] = row["mark_spread_bp"] > DISTRESSED_BP
            if row["price_carried"]:
                row["price"] = row["mark_price"]
            else:
                on_convention = quoted(name)
                at = today.interpolate(curve, analytics.pricing_tenor(on_convention, name)) + row["mark_spread_bp"] / 1e4
                row["price"] = analytics.price_from_yield(on_convention, name, at)
            # what that price yields if nothing further goes wrong, and how far over Treasuries
            row["yield_pct"] = 100.0 * analytics.bond_equivalent_yield(view, name, row["price"])
            row["spread_bp"] = 100.0 * (row["yield_pct"] - row["treasury_pct"])
            row["margin_bp"] = row["spread_bp"] - row["corporate_bp"]
        rows.append(row)
    classes = pd.DataFrame(rows).set_index("class")
    prices = classes["price"].dropna().to_dict()

    principal = [c for c in classes.index if deal.classes[c].kind == "principal"]
    losses = pd.DataFrame({label: {c: 100.0 * runs[label].class_series(c, "realized_loss").sum() / base.deal.classes[c].balance for c in principal} for label in outcomes})
    lives = pd.DataFrame({label: {c: analytics.weighted_average_life(runs[label], c) for c in principal} for label in outcomes})
    yields = pd.DataFrame({label: {c: 100.0 * analytics.bond_equivalent_yield(flows(c, label), c, prices[c]) for c in prices} for label in outcomes})

    classes["view"] = [credit_view(losses.loc[c].to_dict()) if deal.classes[c].kind == "principal" else "Interest only" for c in classes.index]
    senior = [c for c in deal.senior_principal if c in classes.index]
    reference = max(senior, key=lambda c: classes.loc[c, "balance"])
    junior = [c for c in classes.index if classes.loc[c, "view"] in ("Strong", "Adequate") and c in prices and reference in prices]
    breakeven = pd.DataFrame({stress: {c: breakeven_probability(base, runs[stress], prices, c, reference) for c in junior} for stress in WORST})

    # the record of rated classes, and the three tests of use of capital
    record = rec.load()
    years = record_window(position)
    hurdles = capital.Hurdles(record, years=years)
    investment_grade = set(rec.ORDER[:rec.ORDER.index("BBB-") + 1])
    extra, recommendations = [], []
    for name, row in classes.iterrows():
        letter = rec.lowest_rating(row["ratings"])
        found = {"rating": letter}
        if letter is not None:
            past = rec.chance(record, letter, years=years)
            found |= {"chance_pct": past.mean, "chance_low_pct": past.low, "chance_high_pct": past.high, "chance_worst_start": past.worst_start,
                      "corporate_twin": rec.corporate_twin(record, past.mean, years)}
        good = False
        if row["kind"] == "principal" and name in prices and letter is not None and row["rating_stands"] and row["view"] != "Weak":
            given_default = float(losses.loc[name, list(WORST)].mean())          # what the class loses when the pool loses what the worst vintage lost
            use = hurdles.use(row["spread_bp"], row["yield_pct"], row["life_years"], found["chance_pct"], given_default, letter in investment_grade)
            good = hurdles.passes(use)
            found |= {"loss_if_default_pct": use.loss_if_default, "expected_loss_bp": use.expected_loss, "same_loss_as": use.equivalent, "hurdle_bp": use.hurdle,
                      "margin_over_hurdle_bp": use.margin, "spare_loss_pct": use.spare_loss, "earned_pct": use.earned, "bad_case_pct": use.bad_case, "covered": use.covered,
                      "funding_pct": use.funding, "carry_bp": use.carry, "haircut_pct": use.haircut, "on_own_money_pct": use.on_own_money}
        found["good_use"] = good
        extra.append(found)
        keeps = bool((yields.loc[name] > row["treasury_pct"]).all()) if name in yields.index else False
        recommendations.append(recommend(row["view"], bool(row["offered"]), row.get("price_basis") == "funds", good, row.get("margin_bp", float("nan")), keeps))
    classes = classes.join(pd.DataFrame(extra, index=classes.index))
    classes["recommendation"] = recommendations
    classes["income_fall_before_loss_pct"] = [None if deal.classes[c].kind != "principal" else (lambda x: None if x is None else 100.0 * x)(income_fall_before_loss(position, income_tape, c))
                                              for c in classes.index]
    return Review(key=key, position=position, reference=reference, record_years=years, as_of=as_of, settlement=settlement, curve=curve, curve_date=curve_date, scenarios=says,
                  pools=pd.DataFrame(pool_rows).set_index("scenario"), events=events, runs=runs, classes=classes, losses=losses, yields=yields, lives=lives, breakeven=breakeven,
                  record=record, hurdles=hurdles, hurdle_month=hurdle_month, hurdle_points=points)


def use_on_later_windows(review: Review, name: str) -> capital.Use:
    """The three tests for a class with the record read only on the ten-year windows that start after the 2005 to 2008
    crisis years, for classes and for companies alike."""
    record = review.record
    later = record[(record["years"] != capital.WINDOW) | (record["start"] >= LATER_START)]
    row = review.classes.loc[name]
    chance = float(rec.by_start(later, "cmbs").loc[row["rating"]].mean())
    investment_grade = row["rating"] in rec.ORDER[:rec.ORDER.index("BBB-") + 1]
    return capital.Hurdles(later).use(row["spread_bp"], row["yield_pct"], row["life_years"], chance, row["loss_if_default_pct"], investment_grade)


def flags(loans: pd.DataFrame) -> pd.Series:
    """What, if anything, marks a loan out for attention."""
    out = []
    for row in loans.itertuples():
        notes = []
        if row.special_servicing_since == row.special_servicing_since:
            notes.append("with the special servicer")
        if row.dscr_now == row.dscr_now and row.dscr_now < 1.0:
            notes.append("income does not cover debt service")
        elif row.dscr_now == row.dscr_now and row.dscr_now < 1.2:
            notes.append("thin coverage")
        if row.income_ratio == row.income_ratio and row.income_ratio < 0.85:
            notes.append(f"income {100 * (1 - row.income_ratio):.0f}% below underwriting")
        if row.occupancy_now == row.occupancy_now and row.occupancy_underwritten - row.occupancy_now >= 0.10:
            notes.append(f"occupancy down to {100 * row.occupancy_now:.0f}%")
        out.append("; ".join(notes))
    return pd.Series(out, index=loans.index)


def repaid_by(review: Review) -> dict:
    """For each principal class, the loans whose maturities fall in its expected repayment window in the base case."""
    base = review.runs[BASE]
    loans = review.position.loans
    out = {}
    for name in [c for c in review.position.deal.principal_classes if c in review.classes.index]:
        rows = base.classes[(base.classes["class"] == name) & (base.classes["principal_paid"] > 1.0)]
        if rows.empty:
            continue
        months = set(zip(rows["year"].astype(int), rows["month"].astype(int)))
        due = loans[[(m.year, m.month) in months for m in loans["maturity"]]]
        out[name] = due.sort_values("balance", ascending=False)
    return out
