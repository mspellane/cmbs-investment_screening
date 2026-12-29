"""The record of rated classes, the tests of use of capital, and the market panel of conduit classes."""
import numpy as np
import pandas as pd
import pytest

from cmbs import capital, market, record as rec


@pytest.fixture(scope="module")
def record():
    return rec.load()


# ---- the record ---------------------------------------------------------------------

def test_record_covers_eleven_start_years_for_each_window(record):
    spans = record.groupby(["sector", "years"])["start"].agg(["min", "max", "nunique"])
    assert (spans["nunique"] == 11).all()
    assert tuple(spans.loc[("cmbs", 10)]) == (2005, 2015, 11) and tuple(spans.loc[("cmbs", 1)]) == (2014, 2024, 11)
    assert record["default_pct"].between(0, 100).all() and (record["end"] - record["start"] == record["years"]).all()


def test_cmbs_classes_have_defaulted_far_more_often_than_companies_of_the_same_rating(record):
    cmbs, companies = rec.by_start(record, "cmbs"), rec.by_start(record, "corporate")
    # the figures printed in the 2026 filing for ratings outstanding at the end of 2015
    assert cmbs.loc["AAA", 2015] == pytest.approx(0.91) and cmbs.loc["AA-", 2015] == pytest.approx(4.60) and companies.loc["BBB-", 2015] == pytest.approx(3.44)
    # the crisis cohorts
    assert cmbs.loc["AA-", 2008] > 25 and cmbs.loc["A", 2008] > 30 and cmbs.loc["AAA", 2008] < 5
    for rating in ("AA-", "A", "A-", "BBB", "BBB-"):
        assert cmbs.loc[rating].mean() > 10 * companies.loc[rating].mean()
    aa = rec.chance(record, "AA-")
    assert aa.mean == pytest.approx(8.42, abs=0.05) and aa.low == 0.0 and aa.worst_start == 2008 and aa.starts == (2005, 2015)
    # lower ratings have defaulted more often, on average across start years
    means = cmbs.mean(axis=1).loc[["AAA", "AA", "A", "BBB", "BB", "B"]]
    assert means.is_monotonic_increasing
    # a single-A CMBS class has the record of a company rated well below investment grade
    assert rec.corporate_twin(record, rec.chance(record, "A").mean) in ("BB", "BB-", "B+")


def test_ratings_are_read_on_one_scale():
    assert rec.lowest_rating("AAAsf/Aaa(sf)/AAA(sf)") == "AAA"
    assert rec.lowest_rating("AA-sf/Aa3(sf)/AA-(sf)") == "AA-"
    assert rec.lowest_rating("BBBsf/NR/BBB+(sf)") == "BBB"          # the lowest of those given
    assert rec.lowest_rating("Asf/Aa2(sf)/AAA(sf)") == "A"
    assert rec.lowest_rating("NR/NR/NR") is None


# ---- use of capital ------------------------------------------------------------------

def test_corporate_hurdle_rises_with_expected_loss(record):
    h = capital.Hurdles(record)
    loss = h.corporate_loss
    assert loss["A"] < loss["BBB"] < loss["BB"] < loss["B"] and 20 < loss["BB"] < 80
    assert h.spread("A", 7) < h.spread("BBB", 7) < h.spread("BB", 7) < h.spread("B", 7)
    bars = [h.required(x, 7.0) for x in (0.0, 5.0, 40.0, 110.0, 400.0)]
    assert [b[0] for b in bars] == sorted(b[0] for b in bars)
    assert bars[0] == (h.high_quality(7.0), "single-A or better") and bars[2][1] == "BB" and bars[-1][1] == "single-B or worse"


def test_three_tests_of_use_of_capital(record):
    h = capital.Hurdles(record)
    # a thick class: rarely defaults, loses little when it does
    thick = h.use(spread=111.0, yield_pct=6.06, life=7.5, chance=1.1, loss_if_default=5.0, investment_grade=True)
    assert thick.expected_loss == pytest.approx(0.55) and thick.bad_case == pytest.approx(0.22 * 5.0) and thick.covered and h.passes(thick)
    assert 30 < thick.spare_loss < 70                      # it could lose far more on default and still clear the bar
    # a thin class with the same spread: defaults eight times as often and is written off when it does
    thin = h.use(spread=116.0, yield_pct=6.11, life=7.5, chance=8.4, loss_if_default=100.0, investment_grade=True)
    assert thin.expected_loss == pytest.approx(84.0) and thin.bad_case == 100.0 and not thin.covered
    assert thin.margin < -150 and thin.spare_loss < 15 and thin.carry > 0 and not h.passes(thin)
    # a safe class that pays no more than high-grade corporate bonds fails only the second test
    safe = h.use(spread=71.0, yield_pct=5.64, life=7.1, chance=1.1, loss_if_default=0.0, investment_grade=True)
    assert safe.covered and safe.carry > 0 and safe.margin < h.points["margin_needed_bp"] and not h.passes(safe)


# ---- the market panel ----------------------------------------------------------------

def test_deals_and_classes_are_named_from_fund_titles():
    raw = pd.DataFrame({
        "ISSUER_NAME": ["WELLS FARGO COMMERCIAL MORTGAGE TRUST 2019-C50", "Bank", "Bank", "BENCHMARK Mortgage Trust", "Truist Bank Auto Credit-Linked Notes", "BANK5 2025-5YR18"],
        "ISSUER_TITLE": ["WFCM 2019-C50 XA", "BANK 2017-BNK8 AS", "BANK 2017-BNK8", "Benchmark 2024-V6 Mortgage Trust, Class A-3", "Truist Bank Auto Credit-Linked Notes Series 2025-1", "BANK5 2025 5YR18 A3"],
        "ISSUER_CUSIP": ["95001XBF2", "06650AAH0", "06650AAH0", "081927AG0", "897926CB5", "06604CAC4"]})
    named = market.name_holdings(raw).set_index("ISSUER_CUSIP")
    assert "897926CB5" not in named.index                                   # a bank's auto notes are not a conduit deal
    assert named.loc["95001XBF2", ["deal", "cls", "term"]].tolist() == ["WFCM 2019-C50", "XA", 10]
    assert (named.loc["06650AAH0", "cls"] == "AS").all() and len(named.loc["06650AAH0"]) == 2      # the untitled holding takes the class other funds name
    assert named.loc["081927AG0", ["deal", "cls", "term"]].tolist() == ["BMARK 2024-V6", "A3", 5]
    assert named.loc["06604CAC4", ["shelf", "term"]].tolist() == ["BANK5", 5]


def test_bullet_yield():
    assert market.bond_yield(100.0, 6.0, 10.0) == pytest.approx(100 * 2 * (1.005 ** 6 - 1), abs=1e-4)      # at par, the coupon compounded to a bond-equivalent yield
    assert market.bond_yield(95.0, 6.0, 10.0) > market.bond_yield(100.0, 6.0, 10.0) > market.bond_yield(105.0, 6.0, 10.0)
    assert market.bond_yield(95.0, 6.0, 3.0) > market.bond_yield(95.0, 6.0, 10.0)                           # a discount is earned faster on a short bond


def test_stored_panel_and_the_steps_down_the_stack():
    panel = market.load_panel()
    assert len(panel) > 90_000 and panel["deal"].nunique() > 550 and str(panel["month"].min()) <= "2019-12" and str(panel["month"].max()) >= "2026-06"
    spreads = panel["spread_bp"].dropna()
    assert 0.6 < len(spreads) / len(panel) < 0.9                                 # earlier senior classes carry a price but no spread
    top = panel[panel["kind"].isin(["senior", "AS"])]["spread_bp"].dropna()
    assert top.between(0, 600).mean() > 0.99 and spreads.between(-100, 7000).mean() > 0.999    # distressed junior classes run to thousands of basis points
    # the panel agrees with a deal priced in public: the last senior class of new ten-year deals in 2024, against BANK 2024-BNK47's 95
    new = panel[(panel["term"] == 10) & (panel["life"] >= 8.0) & (panel["month"].dt.year == 2024)]
    assert market.last_senior(new)["spread_bp"].median() == pytest.approx(95.0, abs=12.0)
    gaps = market.steps(panel)
    gaps = gaps[(gaps["life"] >= 2.0) & gaps["gap_bp"].between(-300, 1500)]
    median = gaps.groupby("step")["gap_bp"].median()
    # every step down pays more, and the step from AA to single-A pays more than the step from junior AAA to AA
    assert (median > 20).all() and median["Single-A over junior AAA"] > median["AA over junior AAA"] > 30
    assert median["Single-A over AA"] > median["AA over junior AAA"]
    assert gaps.groupby("step")["deal"].nunique().min() > 200


def test_last_senior_is_the_highest_numbered_class_of_a_deal():
    month = pd.Period("2026-06", "M")
    panel = pd.DataFrame({"deal": ["X 2020-C1"] * 4, "month": [month] * 4, "kind": ["senior", "senior", "AS", "B"], "cls": ["A3", "A4", "AS", "B"],
                          "spread_bp": [70.0, 80.0, 120.0, 150.0], "vintage": [2020] * 4, "term": [10] * 4, "life": [4.0] * 4, "funds": [3] * 4, "price": [99.0] * 4})
    assert market.last_senior(panel)["cls"].tolist() == ["A4"]
    gaps = market.steps(panel).set_index("step")["gap_bp"]
    assert gaps["Junior AAA over the last senior class"] == 40.0 and gaps["AA over junior AAA"] == 30.0
