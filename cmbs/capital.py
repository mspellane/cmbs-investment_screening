"""Is a class a good use of capital? Three tests beyond its credit view.

1. Paid for a bad case: what the class earns over Treasuries across its life, after expected losses, against what it
   loses in the worst one outcome in twenty.
2. Clears the market hurdle: it pays more than the same expected loss earns in corporate bonds of the same life.
   Expected loss a year is the chance of default from the record of rated classes over a window of years, times
   what the class loses when it defaults, spread over the window. The window is ten years for a deal with most of
   its life ahead and three for one near its loans' maturity. For a corporate bond it is the same record for companies
   times a fixed loss on default. The hurdle is never below high-grade corporate bonds.
3. Beats its funding cost: its yield after expected losses exceeds the rate at which it can be financed.

What a class loses when it defaults comes from the model: its loss when the pool loses what the worst vintage lost.
The record gives how often classes of a rating defaulted, not how much they lost, so the review also reports the loss
on default at which a class's margin over the hurdle would be used up.

The benchmarks are public and dated (data/cmbs_public_samples/rates_direct/benchmarks.json). The rate paid to finance
CMBS is the one input no public series gives; it is an assumption, to be replaced with a desk's own terms.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import library, record as rec

RATES = library.SAMPLES / "rates_direct"
WINDOW = 10                 # years: the window of the default record, unless a shorter one is asked for
ONE_IN = 20                 # a bad case is the worst one outcome in this many
NAMES = {"A": "single-A or better", "BBB": "BBB", "BB": "BB", "B": "single-B"}


@dataclass
class Use:
    """One class against the three tests."""
    chance: float                  # % of classes of its rating that defaulted within the window, averaged across start years
    loss_if_default: float         # % of principal, from the model
    expected_loss: float           # bp a year
    earned: float                  # % of principal earned over Treasuries across the class's life, after expected losses
    bad_case: float                # % of principal lost on average in the worst one outcome in twenty
    equivalent: str                # the corporate rating with about the same expected loss
    hurdle: float                  # bp: the spread that expected loss earns in corporate bonds of the same life
    margin: float                  # bp: the class's spread less the hurdle
    spare_loss: float | None       # % of principal: the loss on default at which the margin falls to the margin needed; None if no default is in the record
    funding: float                 # % a year
    carry: float                   # bp: yield after expected losses less the funding rate
    haircut: float                 # % of the price the buyer puts up
    on_own_money: float            # % a year earned on that money, after expected losses

    @property
    def covered(self) -> bool:
        return self.bad_case <= 0.005 or self.earned >= self.bad_case


class Hurdles:
    def __init__(self, record: pd.DataFrame | None = None, folder: Path = RATES, years: int = WINDOW):
        self.years = years
        self.points = json.loads((folder / "benchmarks.json").read_text())
        corporate = pd.read_csv(folder / "treasury_hqm_par_yields.csv").set_index("month")
        treasury = pd.read_csv(folder / "treasury_monthly_average_yields.csv").set_index("month")
        self.month = corporate.index[-1]
        self.high_quality_points = {float(y): 100.0 * float(corporate.loc[self.month, f"years_{y}"] - treasury.loc[self.month, f"years_{y}"]) for y in (2, 5, 10)}
        self.record = rec.load() if record is None else record
        severity = self.points["corporate_loss_given_default_pct"] / 100.0
        # expected loss a year on corporate bonds by rating letter, bp: defaults over the window, times the loss on default, per year
        self.corporate_loss = {letter: 100.0 * rate * severity / years for letter, rate in rec.corporate_by_letter(self.record, years).items()}

    def high_quality(self, life: float) -> float:
        """Spread of corporate bonds rated single-A or better over Treasuries at a maturity, bp. Flat beyond the ends."""
        tenors = sorted(self.high_quality_points)
        return float(np.interp(life, tenors, [self.high_quality_points[t] for t in tenors]))

    def spread(self, letter: str, life: float) -> float:
        """Spread of a rating's corporate bonds at a maturity, bp: the index level, moved to the maturity in the
        proportion that high-quality spreads move."""
        if letter == "A":
            return self.high_quality(life)
        point = self.points["corporate_spread_bp"][letter]
        return point["value"] * self.high_quality(max(life, 2.0)) / self.high_quality(point["typical_maturity_years"])

    def required(self, loss: float, life: float) -> tuple[float, str]:
        """The spread (bp) a class with this expected loss a year (bp) must beat at this life, and the corporate
        rating it is matched to."""
        letters = list(rec.LETTERS)
        at = [np.log(self.corporate_loss[k]) for k in letters]
        pays = [self.spread(k, life) for k in letters]
        if loss <= self.corporate_loss[letters[0]]:
            return pays[0], NAMES[letters[0]]
        if loss >= self.corporate_loss[letters[-1]]:          # beyond single-B: the spread rises with the square root of the loss
            return pays[-1] * (loss / self.corporate_loss[letters[-1]]) ** 0.5, "single-B or worse"
        where = float(np.log(loss))
        nearest = letters[int(np.argmin([abs(where - x) for x in at]))]
        return float(np.interp(where, at, pays)), NAMES[nearest]

    def use(self, spread: float, yield_pct: float, life: float, chance: float, loss_if_default: float, investment_grade: bool) -> Use:
        """spread, bp over Treasuries; yield_pct, %; chance, % over the window; loss_if_default, % of principal."""
        need = self.points["margin_needed_bp"]
        expected = chance * loss_if_default / self.years      # % x % / years = bp a year
        hurdle, equivalent = self.required(expected, life)
        share_of_bad_cases = min(1.0, (chance / 100.0) * ONE_IN)
        grade = "investment grade" if investment_grade else "below investment grade"
        haircut = self.points["repo_haircut_pct"][grade]["median"]
        funding = self.points["sofr_pct"]["value"] + self.points["repo_spread_over_sofr_bp"][grade] / 100.0
        carry = 100.0 * (yield_pct - funding) - expected
        spare = None
        if chance > 0.0:
            # the largest loss on default at which the class still pays `need` more than corporates with that expected loss
            low, high = 0.0, 100.0
            beats = lambda loss: spread - self.required(chance * loss / self.years, life)[0] >= need
            if not beats(0.0):
                spare = 0.0
            elif beats(100.0):
                spare = 100.0
            else:
                for _ in range(40):
                    mid = 0.5 * (low + high)
                    low, high = (mid, high) if beats(mid) else (low, mid)
                spare = low
        return Use(chance=chance, loss_if_default=loss_if_default, expected_loss=expected, earned=(spread - expected) * life / 100.0,
                   bad_case=share_of_bad_cases * loss_if_default, equivalent=equivalent, hurdle=hurdle, margin=spread - hurdle, spare_loss=spare,
                   funding=funding, carry=carry, haircut=haircut, on_own_money=yield_pct - expected / 100.0 + (carry / 100.0) * (100.0 - haircut) / haircut)

    def passes(self, use: Use) -> bool:
        return use.covered and use.margin >= self.points["margin_needed_bp"] and use.carry > 0
