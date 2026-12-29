"""Loan-level credit scenarios: default, extension, advancing and liquidation.

Each loan (or a fraction of it) is given an outcome. A loan with no outcome
performs to maturity exactly as in cmbs.loans.project_pool. A defaulted loan
stops paying; the servicer advances its scheduled interest and amortization
until liquidation, so the bonds keep receiving those amounts while special
servicing fees are charged to the trust. At liquidation the remaining balance
is recovered in part and the rest becomes a realized loss.

Once an appraisal shows the property is worth less than is owed, the interest
advance is cut back in proportion (an appraisal reduction), so the junior
classes go short of interest during the workout and not only at its end. At
liquidation the proceeds repay the liquidation fee, the advances and interest
on them, and the special servicing fees the trust has already borne on the
loan, then principal, and only then the interest that was not advanced, which
is the order the pooling and servicing agreement sets. A loan that is extended
pays a workout fee on every payment from its original maturity on.

A loan already in default when the projection starts carries in what the
trustee reports for it: advances outstanding, interest already withheld, the
appraisal reduction in force and the fees already charged.

Where a prepayment speed is given, it applies only to loans the scenario leaves
alone: one that is to default or be extended does not prepay first, and neither
does a defeased loan.

Simplifications: no nonrecoverability determinations before liquidation, and
no servicing advances for taxes, insurance or property protection beyond those
carried in.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .deal import DealSpec
from .loans import accrual_days, add_months, withholds_interest
from .waterfall import WaterfallResult, run_waterfall

NEVER = 10**6


@dataclass(frozen=True)
class LoanOutcome:
    """What happens to one loan, or to `fraction` of it.

    default_period: index of the first missed due date (0 is the first due
        date after the cut-off). None means no term default.
    default_at_maturity: the loan pays through its term and then fails to pay
        the balloon (after any extension).
    extension_months: the maturity date is pushed back by this many months,
        the loan paying as before in the meantime.
    lag_months: months from default to liquidation.
    severity and severity_basis:
        "net"   - severity is the principal loss to the trust as a share of
                  the balance at default, all costs included. This is how
                  published loss studies measure it.
        "gross" - (1 - severity) x balance at default is what the property
                  fetches. The liquidation fee, advances and interest on
                  advances come out of that before principal is recovered.
    proceeds: what the property fetches in dollars, for the whole loan, when
        that is known (a recent appraisal, say) rather than a share of the
        balance. Gross basis only; it replaces `severity`.
    advances, interest_withheld, fees_charged: for a loan already in default
        at the start, the advances outstanding, the interest not advanced so
        far and the special servicing fees the trust has already paid on it.
    appraisal_reduction: the reduction in force at the start, in dollars. It
        applies from the first period and stays the same share of the balance.
    """

    loan_id: int
    fraction: float = 1.0
    default_period: int | None = None
    default_at_maturity: bool = False
    extension_months: int = 0
    lag_months: int = 12
    severity: float = 0.0
    severity_basis: str = "net"
    proceeds: float | None = None
    advances: float = 0.0
    interest_withheld: float = 0.0
    fees_charged: float = 0.0
    appraisal_reduction: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.fraction <= 1.0:
            raise ValueError("fraction must be in (0, 1]")
        if not 0.0 <= self.severity <= 1.0:
            raise ValueError("severity must be between 0 and 1")
        if self.severity_basis not in ("net", "gross"):
            raise ValueError("severity_basis must be 'net' or 'gross'")
        if self.lag_months < 0 or self.extension_months < 0:
            raise ValueError("lag_months and extension_months cannot be negative")
        if self.default_period is not None and self.default_period < 0:
            raise ValueError("default_period cannot be negative")
        if self.proceeds is not None and (self.proceeds < 0.0 or self.severity_basis != "gross"):
            raise ValueError("proceeds must be non-negative and on the gross basis")
        if min(self.advances, self.interest_withheld, self.fees_charged) < 0.0 or (self.appraisal_reduction or 0.0) < 0.0:
            raise ValueError("amounts carried in cannot be negative")

    @property
    def defaults(self) -> bool:
        return self.default_period is not None or self.default_at_maturity


@dataclass(frozen=True)
class ServicingTerms:
    special_fee_rate: float = 0.0025         # per annum on a specially serviced balance
    special_fee_min_monthly: float = 5000.0  # per loan
    liquidation_fee_rate: float = 0.01       # of liquidation proceeds
    liquidation_fee_min: float = 25000.0
    liquidation_fee_max_rate: float = 0.03   # the minimum fee cannot exceed this share of proceeds
    advance_rate: float = 0.0725             # Prime; interest on outstanding advances
    workout_fee_rate: float = 0.01           # of every payment on an extended loan, from its original maturity on
    appraisal_reductions: bool = True        # cut interest advances once an appraisal shows a shortfall
    appraisal_lag_months: int = 4            # from the first missed payment to the appraisal (120 days)
    appraisal_advance_rate: float = 0.90     # advances continue against this share of the appraised value

    @classmethod
    def from_deal(cls, deal: DealSpec, advance_rate: float = 0.0725) -> "ServicingTerms":
        return cls(advance_rate=advance_rate, **deal.servicing)


@dataclass
class CreditCashflows:
    """Pool-level inputs for the waterfall plus a per-outcome summary."""

    due_months: list[tuple[int, int]]
    interest_available: np.ndarray   # net interest paid, advanced or recovered, after the interest reserve
    principal_available: np.ndarray  # scheduled, prepaid and recovered principal
    expenses: np.ndarray             # special servicing and workout fees, and unrecovered advances
    interest_not_advanced: np.ndarray  # interest withheld each period because of appraisal reductions
    pool_begin_balance: np.ndarray
    pool_end_balance: np.ndarray
    wac_rate: np.ndarray
    defaulted_balance: np.ndarray    # balance of loans in default at the start of each period
    loans: pd.DataFrame              # one row per loan slice with its outcome and loss

    @property
    def total_loss(self) -> float:
        return float(self.loans["loss"].sum())


def _slices(tape: pd.DataFrame, outcomes: list[LoanOutcome]) -> list[tuple[int, LoanOutcome]]:
    """Split each loan into one slice per outcome plus a performing remainder."""
    index_of = {int(loan_id): i for i, loan_id in enumerate(tape["loan_id"])}
    used: dict[int, float] = {}
    slices: list[tuple[int, LoanOutcome]] = []
    for outcome in outcomes:
        if outcome.loan_id not in index_of:
            raise KeyError(f"loan {outcome.loan_id} is not in the tape")
        used[outcome.loan_id] = used.get(outcome.loan_id, 0.0) + outcome.fraction
        if used[outcome.loan_id] > 1.0 + 1e-9:
            raise ValueError(f"outcomes for loan {outcome.loan_id} cover more than the whole loan")
        slices.append((index_of[outcome.loan_id], outcome))
    for loan_id, i in index_of.items():
        remainder = 1.0 - used.get(loan_id, 0.0)
        if remainder > 1e-9:
            slices.append((i, LoanOutcome(loan_id=loan_id, fraction=remainder)))
    return slices


def project_pool_credit(
    tape: pd.DataFrame,
    first_due: tuple[int, int],
    outcomes: list[LoanOutcome] | None = None,
    servicing: ServicingTerms | None = None,
    cpr: float = 0.0,
    convention: str = "CPP",
) -> CreditCashflows:
    unsupported = tape.loc[tape["accrual"] != "Actual/360", "loan_id"].tolist()
    if unsupported:
        raise NotImplementedError(f"only Actual/360 loans are supported; loans {unsupported} differ")
    servicing = servicing or ServicingTerms()
    slices = _slices(tape, list(outcomes or []))
    rows = np.array([i for i, _ in slices])
    spec = [o for _, o in slices]
    n = len(slices)

    scale = np.array([o.fraction for o in spec])
    rate = tape["rate"].to_numpy(float)[rows]
    fee_rate = tape["admin_fee_rate"].to_numpy(float)[rows]
    rem_io = tape["rem_io_months"].to_numpy(int)[rows]
    payment = tape["monthly_pi"].fillna(0.0).to_numpy(float)[rows] * scale
    amortizing = tape["rem_amort"].to_numpy(int)[rows] > 0
    original_maturity = tape["rem_term"].to_numpy(int)[rows]
    maturity_payment = original_maturity + np.array([o.extension_months for o in spec])
    extended = maturity_payment > original_maturity
    lag = np.array([o.lag_months for o in spec])
    severity = np.array([o.severity for o in spec])
    gross_basis = np.array([o.severity_basis == "gross" for o in spec])
    known_proceeds = np.array([np.nan if o.proceeds is None else o.proceeds * o.fraction for o in spec])

    # Period index of the first missed payment. A default at maturity misses
    # the balloon, which falls in period maturity_payment - 1.
    default_k = np.full(n, NEVER)
    for j, outcome in enumerate(spec):
        if outcome.default_at_maturity:
            default_k[j] = maturity_payment[j] - 1
        if outcome.default_period is not None:
            default_k[j] = min(default_k[j], outcome.default_period, maturity_payment[j] - 1)
    defaults = default_k < NEVER

    protected = tape[f"protected_payments_{convention.lower()}"].to_numpy(int)[rows] if convention != "CPR" else np.zeros(n, int)
    first_prepay = protected - tape["seasoning"].to_numpy(int)[rows]
    smm = 1.0 - (1.0 - cpr) ** (1.0 / 12.0)
    # Voluntary prepayment is for loans free to choose it. A loan the scenario has failing or being extended is not
    # repaying early, and a defeased loan has swapped its property for securities that pay to maturity.
    defeased = tape["defeased"].fillna(False).to_numpy(bool)[rows] if "defeased" in tape else np.zeros(n, bool)
    may_prepay = np.array([not (o.defaults or o.extension_months > 0) for o in spec]) & ~defeased

    n_periods = int(max(maturity_payment.max(), (default_k[defaults] + lag[defaults] + 1).max() if defaults.any() else 0))
    due_months = [add_months(first_due[0], first_due[1], k) for k in range(n_periods)]

    balance = tape["cutoff_balance"].to_numpy(float)[rows] * scale
    reserve = np.zeros(n)
    advances = np.array([o.advances * o.fraction for o in spec])                # outstanding advances
    advance_interest = np.zeros(n)                                              # interest accrued on advances
    unadvanced = np.array([o.interest_withheld * o.fraction for o in spec])     # interest withheld because of appraisal reductions, not yet recovered
    fees_borne = np.array([o.fees_charged * o.fraction for o in spec])          # special servicing fees the trust has paid on the loan
    fixed_reduction = np.array([np.nan if o.appraisal_reduction is None else min(o.appraisal_reduction * o.fraction / b, 1.0) if b > 0 else 0.0
                                for o, b in zip(spec, balance)])                # a reduction already in force, as a share of the balance
    withheld_total = unadvanced.copy()
    advances_at_liquidation = np.zeros(n)
    default_balance = np.zeros(n)
    recovered_total = np.zeros(n)
    loss_total = np.zeros(n)
    liquidation_k = np.full(n, -1)

    interest_available = np.zeros(n_periods)
    principal_available = np.zeros(n_periods)
    expenses = np.zeros(n_periods)
    pool_begin = np.zeros(n_periods)
    pool_end = np.zeros(n_periods)
    in_default_balance = np.zeros(n_periods)
    scheduled_interest = np.zeros(n_periods)
    withheld_interest = np.zeros(n_periods)

    for k, (year, month) in enumerate(due_months):
        payment_number = k + 1
        days = accrual_days(year, month)
        live = balance > 0.0
        pool_begin[k] = balance.sum()

        gross = balance * rate * days / 360.0
        net = gross - balance * fee_rate * days / 360.0
        withheld = balance * (rate - fee_rate) / 360.0 if withholds_interest(year, month) else np.zeros(n)
        released = reserve.copy() if month == 3 else np.zeros(n)
        reserve = reserve + withheld - released
        net_remitted = net - withheld + released

        in_default = live & (k >= default_k)
        liquidating = in_default & (k >= default_k + lag)
        performing = live & ~in_default
        newly = in_default & (default_balance == 0.0)
        default_balance = np.where(newly, balance, default_balance)
        in_default_balance[k] = balance[in_default].sum()

        in_amort = amortizing & (payment_number > rem_io)
        amort = np.where(in_amort & live, np.clip(payment - gross, 0.0, balance), 0.0)
        at_maturity = payment_number >= maturity_payment
        scheduled = np.where(performing & at_maturity, balance, amort)
        after = balance - scheduled
        prepaid = np.where(performing & may_prepay & (k >= first_prepay) & ~at_maturity, after * smm, 0.0)

        # While in default the scheduled interest and amortization are advanced. Once an appraisal is in, the
        # interest advance is cut by the share of the balance that the property, at the advance rate, does not cover.
        advance_interest = advance_interest + advances * servicing.advance_rate / 12.0
        proceeds = np.where(np.isnan(known_proceeds), (1.0 - severity) * default_balance, known_proceeds)
        in_force = ~np.isnan(fixed_reduction)
        appraised = in_default & ((k >= default_k + servicing.appraisal_lag_months) | in_force) & servicing.appraisal_reductions
        owed = balance + advances + advance_interest + unadvanced
        uncovered = np.clip((owed - servicing.appraisal_advance_rate * proceeds) / np.where(balance > 0.0, balance, 1.0), 0.0, 1.0)
        uncovered = np.where(in_force, np.nan_to_num(fixed_reduction), uncovered)
        not_advanced = np.where(appraised, net_remitted * uncovered, 0.0)
        unadvanced = unadvanced + not_advanced
        withheld_total += not_advanced
        advances = advances + np.where(in_default, net_remitted - not_advanced + amort, 0.0)
        special_fee = np.where(
            in_default,
            np.maximum(balance * servicing.special_fee_rate * days / 360.0, servicing.special_fee_min_monthly * scale),
            0.0,
        )
        # An extended loan has been through a workout: a fee on everything it pays from its original maturity on.
        paying_after_workout = performing & extended & (payment_number >= original_maturity)
        workout_fee = np.where(paying_after_workout, servicing.workout_fee_rate * (net_remitted + scheduled + prepaid), 0.0)

        fees_borne = fees_borne + special_fee
        # Liquidation: the fee, the advances and interest on them come out of the proceeds first; then the trust is
        # repaid the special servicing fees it has borne on the loan, which go back to the classes as interest; then
        # principal; then the interest that was not advanced.
        liquidation_fee = np.maximum(
            servicing.liquidation_fee_rate * proceeds,
            np.minimum(servicing.liquidation_fee_min * scale, servicing.liquidation_fee_max_rate * proceeds),
        )
        after_advances = proceeds - liquidation_fee - advances - advance_interest
        fees_repaid = np.where(liquidating & gross_basis, np.clip(after_advances, 0.0, fees_borne), 0.0)
        net_proceeds = after_advances - fees_repaid
        recovered_gross = np.clip(net_proceeds, 0.0, after)
        recovered_net = np.clip(after - severity * default_balance, 0.0, after)
        recovered = np.where(liquidating, np.where(gross_basis, recovered_gross, recovered_net), 0.0)
        interest_recovered = np.where(liquidating & gross_basis, np.clip(net_proceeds - after, 0.0, unadvanced), 0.0)
        # Advances the proceeds cannot repay come out of the rest of the pool.
        deficiency = np.where(liquidating & gross_basis, np.maximum(-net_proceeds, 0.0), 0.0)
        loss = np.where(liquidating, after - recovered, 0.0)

        recovered_total += recovered
        loss_total += loss + deficiency
        liquidation_k = np.where(liquidating, k, liquidation_k)
        advances_at_liquidation = np.where(liquidating, advances + advance_interest, advances_at_liquidation)
        fees_borne = np.where(liquidating, 0.0, fees_borne)
        advances = np.where(liquidating, 0.0, advances)
        advance_interest = np.where(liquidating, 0.0, advance_interest)
        unadvanced = np.where(liquidating, 0.0, unadvanced)
        balance = np.where(liquidating, 0.0, after - prepaid)

        principal = scheduled.sum() + prepaid.sum() + recovered.sum()
        shortfall = deficiency.sum()
        from_principal = min(principal, shortfall)
        scheduled_interest[k] = net_remitted.sum()
        withheld_interest[k] = not_advanced.sum()
        interest_available[k] = net_remitted.sum() - not_advanced.sum() + interest_recovered.sum()
        principal_available[k] = principal - from_principal
        expenses[k] = special_fee.sum() + workout_fee.sum() + (shortfall - from_principal) - fees_repaid.sum()
        pool_end[k] = balance.sum()

    # the classes accrue at the loans' rates whatever is collected: the rate comes from scheduled interest
    wac = np.divide(12.0 * scheduled_interest, pool_begin, out=np.zeros(n_periods), where=pool_begin > 0)
    cutoff = tape["cutoff_balance"].to_numpy(float)[rows] * scale
    summary = pd.DataFrame(
        {
            "loan_id": [o.loan_id for o in spec],
            "name": tape["name"].to_numpy()[rows],
            "fraction": scale,
            "cutoff_balance": cutoff,
            "extension_months": [o.extension_months for o in spec],
            "default_period": np.where(defaults, default_k, -1),
            "liquidation_period": liquidation_k,
            "default_balance": default_balance,
            "recovered": recovered_total,
            "loss": loss_total,
            "advances_at_liquidation": advances_at_liquidation,
            "interest_withheld": withheld_total,
        }
    )
    summary["loss_pct_of_default_balance"] = np.divide(
        summary["loss"], summary["default_balance"], out=np.zeros(n), where=summary["default_balance"].to_numpy() > 0
    )
    return CreditCashflows(
        due_months=due_months,
        interest_available=interest_available,
        principal_available=principal_available,
        expenses=expenses,
        interest_not_advanced=withheld_interest,
        pool_begin_balance=pool_begin,
        pool_end_balance=pool_end,
        wac_rate=wac,
        defaulted_balance=in_default_balance,
        loans=summary,
    )


def run_scenario(
    deal: DealSpec,
    tape: pd.DataFrame,
    outcomes: list[LoanOutcome] | None = None,
    servicing: ServicingTerms | None = None,
    cpr: float = 0.0,
    convention: str = "CPP",
) -> tuple[CreditCashflows, WaterfallResult]:
    """Project the pool under a credit scenario and run the bond waterfall on it."""
    servicing = servicing or ServicingTerms.from_deal(deal)
    pool = project_pool_credit(tape, deal.first_due, outcomes, servicing, cpr=cpr, convention=convention)
    result = run_waterfall(
        deal,
        pool.due_months,
        interest_available=pool.interest_available,
        principal_available=pool.principal_available,
        wac_rate=pool.wac_rate,
        pool_end_balance=pool.pool_end_balance,
        expenses=pool.expenses,
    )
    return pool, result


# ---- scenario builders ----------------------------------------------------------

def uniform_default(
    tape: pd.DataFrame,
    fraction: float,
    severity: float,
    lag_months: int = 12,
    at_maturity: bool = True,
    default_period: int | None = None,
    severity_basis: str = "net",
    skip: tuple[int, ...] = (),
) -> list[LoanOutcome]:
    """The same share of every loan defaults, either at its maturity or in a given period.

    Loans in `skip` are left out, for loans whose outcome is already known."""
    if fraction <= 0.0:
        return []
    return [
        LoanOutcome(
            loan_id=int(loan_id),
            fraction=min(fraction, 1.0),
            default_at_maturity=at_maturity and default_period is None,
            default_period=default_period,
            lag_months=lag_months,
            severity=severity,
            severity_basis=severity_basis,
        )
        for loan_id in tape["loan_id"]
        if int(loan_id) not in skip
    ]


def spread_default(
    tape: pd.DataFrame,
    fraction: float,
    severity: float,
    first_period: int,
    years: int = 4,
    lag_months: int = 12,
    severity_basis: str = "net",
    skip: tuple[int, ...] = (),
) -> list[LoanOutcome]:
    """The same share of every loan defaults, in equal parts a year apart starting at `first_period`.

    A part that would fall after a loan's maturity defaults at its maturity instead."""
    if fraction <= 0.0:
        return []
    return [
        LoanOutcome(loan_id=int(loan_id), fraction=min(fraction, 1.0) / years, default_period=first_period + 12 * year, lag_months=lag_months,
                    severity=severity, severity_basis=severity_basis)
        for loan_id in tape["loan_id"] if int(loan_id) not in skip
        for year in range(years)
    ]


def refinance_test(
    tape: pd.DataFrame,
    income_haircut: float,
    min_debt_yield: float,
    cap_rate: float,
    lag_months: int = 18,
    extension_months: int = 24,
    skip: tuple[int, ...] = (),
) -> list[LoanOutcome]:
    """Rule-based maturity outcomes from each loan's cash flow.

    The cash flow is whatever `uw_ncf_debt_yield` in the tape reflects: the
    underwritten figure from Annex A-1, or today's (cmbs.today.current_income_tape).
    Loans in `skip` are left out, for loans whose outcome is already known.

    Net cash flow is cut by `income_haircut`. A loan refinances if its debt
    yield on the balloon balance still clears `min_debt_yield`. Otherwise the
    property is valued at stressed cash flow over `cap_rate`: if that covers
    the balloon the loan is extended and then repays; if not it defaults at
    maturity and is liquidated for that value (gross basis), after the lag.

    Debt yields in Annex A-1 are on the whole-loan (pari passu) balance, so the
    test is too. Subordinate and mezzanine debt are ignored.
    """
    outcomes = []
    for row in tape.itertuples():
        if int(row.loan_id) in skip:
            continue
        balloon_share = row.maturity_balance / row.cutoff_balance
        debt_yield = row.uw_ncf_debt_yield * (1.0 - income_haircut) / balloon_share
        if debt_yield >= min_debt_yield:
            continue
        value_to_balloon = debt_yield / cap_rate
        if value_to_balloon >= 1.0:
            outcomes.append(LoanOutcome(loan_id=int(row.loan_id), extension_months=extension_months))
        else:
            outcomes.append(
                LoanOutcome(
                    loan_id=int(row.loan_id),
                    default_at_maturity=True,
                    lag_months=lag_months,
                    severity=1.0 - value_to_balloon,
                    severity_basis="gross",
                )
            )
    return outcomes


def scale_fraction(outcomes: list[LoanOutcome], fraction: float) -> list[LoanOutcome]:
    """Apply a set of whole-loan outcomes to only a share of each loan."""
    return [replace(o, fraction=o.fraction * fraction) for o in outcomes] if fraction > 0 else []
