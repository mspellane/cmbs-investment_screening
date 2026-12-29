"""Issuance pricing tie-out, the spread grid and the model-implied value."""
import json

import numpy as np
import pandas as pd
import pytest

from cmbs import analytics, bnk47, pricing, relative_value as rv
from cmbs.credit import uniform_default

GRIDS = bnk47.ROOT / "cmbs" / "grids"
GRID_2024 = GRIDS / "spread_grid_2024-06-11_bnk47_pricing.json"
QUOTES = bnk47.ROOT / "cmbs" / "deals" / "bnk47_quotes_issuance.json"
OFFERED_PRINCIPAL = ["A-1", "A-2", "A-3", "A-SB", "A-5", "A-S", "B", "C"]


@pytest.fixture(scope="module")
def deal_and_tape():
    return bnk47.load()


@pytest.fixture(scope="module")
def base():
    return bnk47.run_base_case()[1]


@pytest.fixture(scope="module")
def io_base(deal_and_tape):
    deal, _ = deal_and_tape
    return bnk47.run_base_case(cpr=deal.io_pricing["cpr"], convention=deal.io_pricing["convention"])[1]


@pytest.fixture(scope="module")
def issuance():
    return pd.read_csv(bnk47.EDGAR_DIR / "pricing_at_issuance.csv").set_index("class")


@pytest.fixture(scope="module")
def grid():
    return pricing.SpreadGrid.load(GRID_2024)


# ---- the deal's published pricing ------------------------------------------------

def test_model_reproduces_published_yields_at_published_prices(base, issuance):
    for name in OFFERED_PRINCIPAL:
        model = 100 * analytics.bond_equivalent_yield(base, name, issuance.loc[name, "price_pct"])
        assert model == pytest.approx(issuance.loc[name, "yield_pct"], abs=0.00006), name


def test_interest_only_yield_is_close_at_the_assumed_speed(io_base, issuance):
    model = 100 * analytics.bond_equivalent_yield(io_base, "X-A", issuance.loc["X-A", "price_pct"])
    # not exact: the speed the underwriters used for the IO is not published
    assert abs(model - issuance.loc["X-A", "yield_pct"]) < 0.06


def test_prospectus_fair_values_agree_with_the_pricing_announcement(deal_and_tape, issuance):
    deal, _ = deal_and_tape
    priced = issuance.dropna(subset=["price_pct"])
    assert (priced["fair_value_price_pct"] - priced["price_pct"]).abs().max() < 0.0001
    assert issuance["fair_value"].sum() == 1_117_402_725
    retained = issuance.loc[["D-RR", "E-RR", "F-RR", "G-RR", "J-RR", "K-RR"]]
    assert retained["fair_value"].sum() == pytest.approx(56_485_879, abs=2)
    quotes = {k: v for k, v in json.loads(QUOTES.read_text()).items() if not k.startswith("_")}
    assert set(quotes) == set(deal.classes)


# ---- spread grid ------------------------------------------------------------------

def test_grid_interpolation():
    g = pricing.SpreadGrid(as_of="x", source="", buckets={"AAA": {5.0: 100.0, 10.0: 80.0}}, benchmark_points={2.0: 0.05, 10.0: 0.04})
    assert g.spread_bp("AAA", 7.5) == pytest.approx(90.0)
    assert g.spread_bp("AAA", 2.0) == 100.0 and g.spread_bp("AAA", 30.0) == 80.0  # flat beyond the ends
    assert np.isnan(g.spread_bp("BBB-", 10.0))
    assert g.benchmark_yield(6.0) == pytest.approx(0.045)


def test_treasury_grid_needs_a_curve():
    g = pricing.SpreadGrid(as_of="x", source="", buckets={"AAA senior": {10.0: 70.0}}, benchmark_points=None)   # quoted over Treasuries
    with pytest.raises(ValueError):
        g.benchmark_yield(10.0)
    assert g.benchmark_yield(10.0, {5: 0.04, 10: 0.05}) == pytest.approx(0.05)


def test_grid_reprices_the_deal_it_was_built_from(base, io_base, grid, issuance):
    gridded = pricing.grid_prices(base, grid, io_base=io_base)
    for name in OFFERED_PRINCIPAL:
        assert gridded.loc[name, "grid_price"] == pytest.approx(issuance.loc[name, "price_pct"], abs=0.002), name
    for name in ("X-A", "X-B"):
        assert gridded.loc[name, "grid_price"] == pytest.approx(issuance.loc[name, "fair_value_price_pct"], abs=0.02), name
    assert gridded.loc[["D-RR", "K-RR"], "grid_price"].isna().all()  # the grid has no level for unquoted buckets
    assert gridded.loc["A-5", "rating"].startswith("AAAsf")


def test_grid_adjustment_moves_the_price(base, grid):
    shifted = pricing.SpreadGrid(grid.as_of, grid.source, grid.buckets, grid.benchmark_points, {"B": 25.0})
    plain = pricing.grid_prices(base, grid)
    moved = pricing.grid_prices(base, shifted)
    assert moved.loc["B", "grid_spread_bp"] == plain.loc["B", "grid_spread_bp"] + 25.0
    assert moved.loc["B", "grid_price"] < plain.loc["B", "grid_price"]
    assert moved.loc["C", "grid_price"] == plain.loc["C", "grid_price"]


# ---- model-implied value ----------------------------------------------------------

@pytest.fixture(scope="module")
def scenario_results(deal_and_tape):
    deal, tape = deal_and_tape
    scenarios = {"base": [], "stress": uniform_default(tape, 0.327, 0.5, lag_months=24, default_period=36)}
    return {label: run[1] for label, run in rv.run_scenarios(deal, tape, scenarios).items()}


def _inputs(base, io_base, grid, issuance):
    gridded = pricing.grid_prices(base, grid, io_base=io_base)
    return issuance["fair_value_price_pct"], gridded["benchmark_yield"], gridded


def test_with_no_stress_the_model_agrees_with_the_market(scenario_results, base, io_base, grid, issuance):
    prices, benchmark, gridded = _inputs(base, io_base, grid, issuance)
    table = pricing.model_implied(scenario_results, {"base": 1.0}, "base", prices, benchmark, gridded["grid_spread_bp"])
    assert table["loss_cost_bp"].abs().max() < 1e-6
    assert (table["expected_spread_bp"] - table["promised_spread_bp"]).abs().max() < 1e-6
    for name in OFFERED_PRINCIPAL:  # discounting at the class's own spread gives back its price
        assert table.loc[name, "model_minus_market"] == pytest.approx(0.0, abs=0.002), name
    assert table["expected_loss_pct"].dropna().abs().max() < 1e-9


def test_expected_losses_cost_the_junior_classes_spread(scenario_results, base, io_base, grid, issuance):
    prices, benchmark, gridded = _inputs(base, io_base, grid, issuance)
    premium = pricing.liquidity_premium(grid, gridded)
    assert premium["A-SB"] == 85.0 and premium["A-S"] == 135.0 and premium["C"] == 95.0
    weights = {"base": 0.9, "stress": 0.1}
    table = pricing.model_implied(scenario_results, weights, "base", prices, benchmark, premium)
    assert table.loc["K-RR", "expected_loss_pct"] == pytest.approx(10.0)
    assert table.loc["K-RR", "probability_of_loss"] == pytest.approx(0.1)
    assert table.loc["A-5", "expected_loss_pct"] == 0.0
    assert table.loc["K-RR", "loss_cost_bp"] > table.loc["C", "loss_cost_bp"] > 1.0
    assert abs(table.loc["A-1", "loss_cost_bp"]) < 0.5
    assert table.loc["C", "expected_spread_bp"] < table.loc["C", "promised_spread_bp"]
    # a flat premium works too, and a higher one lowers every model price
    low = pricing.model_implied(scenario_results, weights, "base", prices, benchmark, 100.0)
    high = pricing.model_implied(scenario_results, weights, "base", prices, benchmark, 300.0)
    assert (high["model_price"] < low["model_price"]).all()


def test_weights_are_validated(scenario_results, base, io_base, grid, issuance):
    prices, benchmark, _ = _inputs(base, io_base, grid, issuance)
    with pytest.raises(ValueError):
        pricing.model_implied(scenario_results, {"base": 0.5, "stress": 0.4}, "base", prices, benchmark, 100.0)
    with pytest.raises(KeyError):
        pricing.model_implied(scenario_results, {"base": 0.5, "missing": 0.5}, "base", prices, benchmark, 100.0)
