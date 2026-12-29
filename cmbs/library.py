"""The deals on file: where each one's public documents sit, and the checks every deal is put through.

A deal is entered once, as a description of its classes (cmbs/deals/*.json) and a folder of what it filed with the SEC.
The same functions then load it, run it under its prospectus assumptions, replay a trustee statement, and report how
closely the engine reproduces the published tables.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import absee, statement
from .deal import DealSpec, load_deal
from .loans import PoolCashflows, accrual_days, project_pool, withholds_interest
from .waterfall import ClassState, WaterfallResult, initial_state, run_waterfall

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "cmbs_public_samples"
DATE_COLUMNS = ["origination_date", "first_payment_date", "first_pi_date", "maturity_date", "final_maturity_date"]


@dataclass(frozen=True)
class Files:
    """Monthly loan-level files sit in the folder as loans_YYYY-MM.xml, by distribution month; the statement history
    as history_*.csv (run_cmbs_history.py writes both)."""
    key: str
    folder: Path
    deal_file: Path
    offering_loans: str            # loan-level file at the offering (ABS-EE, Exhibit 102)
    latest_statement: str          # the latest trustee statement (10-D, Exhibit 99.1)
    prospectus: str | None = None  # where Annex A-1 is read for the loan tape instead of the offering loan file
    tape_cache: Path | None = None

    def path(self, name: str) -> Path:
        return self.folder / name


DEALS = {
    "bnk47": Files(key="bnk47", folder=SAMPLES / "edgar_BANK-2024-BNK47_CIK2023106", deal_file=Path(__file__).resolve().parent / "deals" / "bank_2024_bnk47.json",
                   offering_loans="ABS-EE-A_2024-06-13_final_offering_EX-102.xml",
                   latest_statement="10-D_2026-12-01_latest_EX-99.1.htm", prospectus="424B2_2024-06-13_final_prospectus.htm",
                   tape_cache=ROOT / "data" / "cmbs" / "bank_2024_bnk47" / "loan_tape.csv"),
    "bnk9": Files(key="bnk9", folder=SAMPLES / "edgar_BANK-2017-BNK9_CIK1721373", deal_file=Path(__file__).resolve().parent / "deals" / "bank_2017_bnk9.json",
                  offering_loans="ABS-EE_2017-11-29_offering_EX-102.xml",
                  latest_statement="10-D_2026-12-28_latest_EX-99.1.htm"),
}


def files(key: str) -> Files:
    if key not in DEALS:
        raise KeyError(f"no deal {key!r} on file; there are {sorted(DEALS)}")
    return DEALS[key]


@lru_cache(maxsize=None)
def _tape(key: str) -> pd.DataFrame:
    """The loans as they stood at the cut-off date: from Annex A-1 where the prospectus is on file, else from the offering loan file."""
    f = files(key)
    if f.prospectus is None:
        return absee.tape(absee.loans(absee.read(f.path(f.offering_loans))), load_deal(f.deal_file).first_due, "securitization")
    if f.tape_cache is not None and f.tape_cache.exists():
        return pd.read_csv(f.tape_cache, parse_dates=DATE_COLUMNS)                 # the 17 MB prospectus is parsed only when this is missing
    from .annex import build_loan_tape

    tape = build_loan_tape(f.path(f.prospectus))
    if f.tape_cache is not None:
        f.tape_cache.parent.mkdir(parents=True, exist_ok=True)
        tape.to_csv(f.tape_cache, index=False)
    return tape


def _with_share(tape: pd.DataFrame) -> pd.DataFrame:
    """Annex A-1 gives the whole loan's balance where the trust holds part of a loan."""
    if "trust_share" not in tape:
        tape = tape.assign(trust_share=np.where(tape["pari_passu"].fillna(False), tape["cutoff_balance"] / tape["whole_loan_balance"], 1.0))
    return tape


def load(key: str) -> tuple[DealSpec, pd.DataFrame]:
    return load_deal(files(key).deal_file), _with_share(_tape(key).copy())


def run_base_case(key: str, cpr: float = 0.0, convention: str = "CPP") -> tuple[PoolCashflows, WaterfallResult]:
    """Project the pool and run the waterfall under the prospectus structuring assumptions."""
    deal, tape = load(key)
    pool = project_pool(tape, deal.first_due, cpr=cpr, convention=convention)
    result = run_waterfall(deal, pool.due_months, interest_available=pool.net_interest_remitted.sum(axis=0), principal_available=pool.principal.sum(axis=0),
                           wac_rate=pool.wac_rate(), pool_end_balance=pool.end_balance.sum(axis=0))
    return pool, result


# ---------------------------------------------------------------------------------------------------------------
# replaying what the trustee reported

FROM_PRINCIPAL = ("Non-Recoverable Advances", "Workout Delayed Reimbursement Amounts")   # advances written off are repaid out of principal collections
COMPARED = {"rate": ("rate", "pass_through_rate_pct", 100.0), "interest": ("interest_paid", "interest_distribution", 1.0), "principal": ("principal_paid", "principal_distribution", 1.0),
            "loss": ("realized_loss", "realized_losses", 1.0), "shortfall": ("interest_shortfall", "cumulative_interest_shortfalls", 1.0),
            "end_balance": ("end_balance", "ending_balance", 1.0)}


def _fees(key: str) -> pd.Series:
    return load(key)[1].set_index("loan_id")["admin_fee_rate"]


def month_inputs(fees: pd.Series, funds: pd.Series, loans: pd.DataFrame) -> dict:
    """What the waterfall needs for one month, from the statement's cash lines and loan table.

    The pool's net rate is twelve times the month's net interest over the opening balance, after the day of interest
    held back in January and February and released in March, which restates Actual/360 interest to 30/360."""
    get = lambda line: float(funds.get(line, 0.0))
    live = loans[loans["beginning_balance"] > 0.0]
    loan_id = pd.Index(live.index.astype(str)).str.extract(r"^(\d+)")[0].astype(int).to_numpy()
    rate = live["rate_pct"].to_numpy(float) / 100.0
    net = live["scheduled_interest"].to_numpy(float) * (1.0 - fees.reindex(loan_id).to_numpy(float) / rate)
    reserve = get("Interest Reserve Withdrawal") - get("Interest Reserve Deposit")
    from_principal = sum(get(line) for line in FROM_PRINCIPAL)
    return {"wac": 12.0 * (net.sum() + reserve) / live["beginning_balance"].sum(),
            "interest": get("Total Interest Collected") - get("Total Fees") - get("Interest Reserve Deposit"),
            "principal": get("Total Principal Collected") - from_principal,
            "expenses": get("Total Expenses/Reimbursements") - from_principal,
            "pool_end": float(loans["ending_balance"].sum())}


def opening_state(deal: DealSpec, classes: pd.DataFrame) -> dict[str, ClassState]:
    """Each class as the statement shows it before the month's distribution. A subordinate class is paid no principal
    while a class ahead of it is outstanding, so if it stands below its original balance it has lost the difference."""
    state = initial_state(deal)
    ordered = list(deal.principal_classes)
    for name, spec in deal.classes.items():
        row = classes.loc[name]
        state[name].unpaid_interest = float(row["prior_interest_shortfalls"])
        if spec.kind == "principal":
            state[name].balance = float(row["beginning_balance"])
            ahead_outstanding = any(float(classes.loc[c, "beginning_balance"]) > 0.0 for c in ordered[:ordered.index(name)])
            if name in deal.subordinate and ahead_outstanding:
                state[name].unreimbursed_loss = max(0.0, spec.balance - state[name].balance)
    return state


def _compare(deal: DealSpec, model: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    actual = actual.loc[list(deal.classes)]
    out = {}
    for label, (ours, theirs, scale) in COMPARED.items():
        out[f"{label}_model"] = scale * model[ours]
        out[f"{label}_statement"] = actual[theirs]
    frame = pd.DataFrame(out)
    return frame.rename(columns={"rate_model": "rate_model_pct", "rate_statement": "rate_statement_pct"})


def replay_statement(key: str, path: str | Path | None = None) -> pd.DataFrame:
    """Re-run one actual distribution and compare each class with the trustee statement.

    The statement gives each class's position before the distribution, the trust's collections, fees and expenses, and
    the loans' balances. The engine works out the pool's net rate, each class's rate and accrual, who is paid what, who
    goes short, and where a loss lands."""
    f = files(key)
    deal, _ = load(key)
    report = statement.read(f.path(f.latest_statement) if path is None else path)
    m = month_inputs(_fees(key), report.funds, report.loans)
    result = run_waterfall(deal, [(int(report.distribution_date.year), int(report.distribution_date.month))], interest_available=np.array([m["interest"]]),
                           principal_available=np.array([m["principal"]]), wac_rate=np.array([m["wac"]]), pool_end_balance=np.array([m["pool_end"]]),
                           expenses=np.array([m["expenses"]]), state=opening_state(deal, report.classes), round_cents=True)
    return _compare(deal, result.classes.set_index("class"), report.classes)


def history(key: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The saved monthly statement tables: classes, cash lines (one column a line) and loans."""
    folder = files(key).folder
    classes = pd.read_csv(folder / "history_classes.csv")
    funds = pd.read_csv(folder / "history_funds.csv").pivot(index="month", columns="line_item", values="amount").fillna(0.0)
    loans = pd.read_csv(folder / "history_loans.csv", dtype={"pros_id": str})
    return classes, funds, loans


def fees_borne(key: str, month: str) -> pd.Series:
    """Special servicing fees the trust has paid on each loan in the statements on file up to `month`, net of any repaid."""
    path = files(key).folder / "history_shortfalls.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    rows = pd.read_csv(path, dtype={"pros_id": str})
    rows = rows[rows["month"] <= month]
    loan_id = rows["pros_id"].str.extract(r"^(\d+)")[0].astype(int)
    return rows.groupby(loan_id.to_numpy())["special_servicing_fee"].sum()


def replay_history(key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every month on file, twice over.

    Month by month: each distribution is re-run from the position the statement opens with, so a miss in one month
    cannot hide in the next. Carried: one run from the first month's opening position through to the last, on the
    trust's actual collections, with the engine keeping its own books in between.

    Returns the largest gap to the trustee in each month by item (dollars; the rate in percentage points), and the
    carried run's classes at the last month against the trustee's."""
    deal, _ = load(key)
    fees = _fees(key)
    classes, funds, loans = history(key)
    months = sorted(funds.index)
    inputs = {m: month_inputs(fees, funds.loc[m], loans[loans["month"] == m].set_index("pros_id")) for m in months}
    tables = {m: classes[classes["month"] == m].set_index("class") for m in months}
    when = [(int(m[:4]), int(m[5:7])) for m in months]
    array = lambda item: np.array([inputs[m][item] for m in months])

    rows = []
    for m, ym in zip(months, when):
        i = inputs[m]
        result = run_waterfall(deal, [ym], interest_available=np.array([i["interest"]]), principal_available=np.array([i["principal"]]), wac_rate=np.array([i["wac"]]),
                               pool_end_balance=np.array([i["pool_end"]]), expenses=np.array([i["expenses"]]), state=opening_state(deal, tables[m]), round_cents=True)
        compared = _compare(deal, result.classes.set_index("class"), tables[m])
        row = {"month": m, "loss_reported": float(tables[m].loc[list(deal.principal_classes), "realized_losses"].sum())}
        for label in COMPARED:
            suffix = "_pct" if label == "rate" else ""
            row[label] = float((compared[f"{label}_model{suffix}"] - compared[f"{label}_statement{suffix}"]).abs().max())
        rows.append(row)
    carried = run_waterfall(deal, when, interest_available=array("interest"), principal_available=array("principal"), wac_rate=array("wac"),
                            pool_end_balance=array("pool_end"), expenses=array("expenses"), state=opening_state(deal, tables[months[0]]), round_cents=True)
    last = carried.classes[carried.classes["period"] == len(months) - 1].set_index("class")
    final = _compare(deal, last, tables[months[-1]])
    final["loss_model"] = carried.classes.groupby("class")["realized_loss"].sum()
    final["loss_statement"] = classes.groupby("class")["realized_losses"].sum()
    return pd.DataFrame(rows).set_index("month"), final


MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def tie_out_summary(key: str, cpps: tuple[int, ...] = (0, 25, 50, 75, 100)) -> dict:
    """How closely the engine reproduces the deal's prospectus tables and its trustee statements, in a few numbers."""
    from . import analytics

    f = files(key)
    deal, _ = load(key)
    pct = lambda text: float(str(text).strip().rstrip("%"))
    runs = {cpp: run_base_case(key, cpr=cpp / 100.0) for cpp in cpps}
    decrement = pd.read_csv(f.path("prospectus_decrement_tables.csv"))
    life_rows = decrement[decrement["distribution_date"].str.startswith("Weighted Average Life")]
    dated = decrement[decrement["distribution_date"].str.split().str[0].isin(MONTH_NAMES)]
    yields = pd.read_csv(f.path("prospectus_price_yield_tables.csv"))
    life_gap = yield_gap = 0.0
    cells = mismatched = 0
    for cpp in cpps:
        result = runs[cpp][1]
        for _, row in life_rows.iterrows():
            life_gap = max(life_gap, abs(analytics.weighted_average_life(result, row["class"]) - float(row[f"cpp_{cpp}"])))
        for _, row in dated.iterrows():
            name, year = row["distribution_date"].split()[:2]
            model = analytics.percent_outstanding(result, row["class"], month=MONTH_NAMES.index(name) + 1).get(int(year), 0.0)
            cells += 1
            mismatched += round(model) != pct(row[f"cpp_{cpp}"])
        for _, row in yields.iterrows():
            model = 100 * analytics.bond_equivalent_yield(result, row["class"], pct(row["assumed_price_pct"]))
            yield_gap = max(yield_gap, abs(model - pct(row[f"yield_cpp_{cpp}"])))

    replay = replay_statement(key)
    monthly, carried = replay_history(key)
    gaps = monthly.drop(columns="loss_reported")
    _, _, loans = history(key)
    latest = loans[loans["month"] == monthly.index[-1]]
    k = (int(monthly.index[-1][:4]) - deal.first_due[0]) * 12 + (int(monthly.index[-1][5:7]) - deal.first_due[1])
    pool = runs[0][0]
    reported = latest.groupby(latest["pros_id"].str.extract(r"^(\d+)")[0].astype(int).to_numpy())["ending_balance"].sum()
    modelled = pd.Series(pool.end_balance[:, k], index=pool.loan_ids)
    both = pd.DataFrame({"reported": reported, "modelled": modelled}).dropna()
    on_schedule = both[(both["reported"] > 0.0) & ((both["reported"] - both["modelled"]).abs() < 0.001 * both["reported"])]
    balance_gap = (on_schedule["reported"] - on_schedule["modelled"]).abs()
    losses = monthly.loc[monthly["loss_reported"].abs() > 0.005, "loss_reported"]
    return {
        "runs": runs, "replay": replay, "history": monthly, "carried": carried,
        "life_gap_years": life_gap, "life_values": len(life_rows) * len(cpps),
        "decrement_cells": cells, "decrement_matched": cells - mismatched,
        "yield_gap_points": yield_gap, "yield_values": len(yields) * len(cpps),
        "statement_month": monthly.index[-1],
        "statement_interest_gap": float((replay["interest_model"] - replay["interest_statement"]).abs().max()),
        "statement_principal_gap": float((replay["principal_model"] - replay["principal_statement"]).abs().max()),
        "months_since_cutoff": int(k) + 1,
        "loans_on_schedule": int(len(on_schedule)), "loans_outstanding": int((both["reported"] > 0.0).sum()),
        "loan_balance_gap_largest": float(balance_gap.max()), "loan_balance_gap_pool": float(abs(on_schedule["reported"].sum() - on_schedule["modelled"].sum())),
        "history_months": int(len(monthly)), "history_first": monthly.index[0], "history_last": monthly.index[-1],
        "history_gap": {item: float(gaps[item].max()) for item in gaps.columns},
        "history_loss_months": int(len(losses)), "history_losses": float(losses.sum()),
        "carried_gap": {item: float((carried[f"{item}_model"] - carried[f"{item}_statement"]).abs().max()) for item in ("interest", "principal", "loss", "shortfall", "end_balance")},
    }


# ---------------------------------------------------------------------------------------------------------------
# the loans that went wrong

def workouts(key: str, haircut: float = 0.10) -> pd.DataFrame:
    """Each loan the trust has liquidated at a loss, as the trustee reported it and as the engine works it out.

    The engine is given only the month the loan first missed a payment, the month it was sold and what the sale
    fetched. From its own advancing, appraisal reduction and fee rules it arrives at the advances and costs repaid out
    of the proceeds, the interest withheld on the way, and the loss. A third figure is the loss the review's rule for
    a loan in special servicing would have given the month before: the latest appraisal less `haircut`."""
    from .credit import LoanOutcome, ServicingTerms, project_pool_credit

    deal, tape = load(key)
    folder = files(key).folder
    sold = pd.read_csv(folder / "history_liquidated.csv", dtype={"pros_id": str}, parse_dates=["distribution_date"])
    sold = sold[(sold["gross_proceeds"] > 0.0) & (sold["realized_loss"] > 0.0)]
    _, _, loans = history(key)
    loans["paid_through"] = pd.to_datetime(loans["paid_through"])
    terms = ServicingTerms.from_deal(deal)
    index = lambda when: (when.year - deal.first_due[0]) * 12 + (when.month - deal.first_due[1])
    by_loan = tape.set_index("loan_id")
    rows = []
    for row in sold.itertuples():
        loan_id = int(row.pros_id)
        past = loans[(loans["pros_id"] == row.pros_id) & (loans["month"] < row.distribution_date.strftime("%Y-%m"))].sort_values("month")
        behind = past[past["cumulative_advances"] > 0.0]
        missed = behind["paid_through"].iloc[0] + pd.DateOffset(months=1)
        before = past.iloc[-1]
        start, end = index(missed), index(row.distribution_date)

        def run(proceeds: float) -> pd.Series:
            outcome = LoanOutcome(loan_id=loan_id, default_period=start, lag_months=end - start, severity_basis="gross", proceeds=proceeds)
            return project_pool_credit(tape, deal.first_due, [outcome], terms).loans.query("default_period >= 0").iloc[0]

        given = run(float(row.gross_proceeds))
        trust_share = float(by_loan.loc[loan_id, "trust_share"]) if "trust_share" in by_loan else 1.0
        by_rule = float(row.appraised_value) * trust_share * (1.0 - haircut)
        rows.append({"loan_id": loan_id, "name": by_loan.loc[loan_id, "name"], "sold": row.distribution_date, "first_missed": missed, "months": end - start,
                     "balance": float(row.beginning_balance), "appraisal": float(row.appraised_value), "trust_share": trust_share, "proceeds": float(row.gross_proceeds),
                     "costs_reported": float(row.fees_advances_expenses), "costs_engine": float(row.gross_proceeds - given["recovered"]),
                     "advances_reported": float(before["cumulative_advances"] + before["servicer_advances"]), "advances_engine": float(given["advances_at_liquidation"]),
                     "tax_and_insurance_advances_reported": float(before["servicer_advances"]),
                     "withheld_reported": float(before["cumulative_aser"]), "withheld_engine": float(given["interest_withheld"]),
                     "loss_reported": float(row.realized_loss), "loss_after_adjustments": float(row.loss_with_adjustment), "loss_engine": float(given["loss"]),
                     "proceeds_rule": by_rule, "loss_rule": float(run(by_rule)["loss"])})
    columns = ["loan_id", "name", "sold", "first_missed", "months", "balance", "appraisal", "trust_share", "proceeds", "costs_reported", "costs_engine", "advances_reported",
               "advances_engine", "tax_and_insurance_advances_reported", "withheld_reported", "withheld_engine", "loss_reported", "loss_after_adjustments", "loss_engine", "proceeds_rule", "loss_rule"]
    return pd.DataFrame(rows, columns=columns).set_index("loan_id")


def appraisal_reductions(key: str) -> pd.DataFrame:
    """Months in which a loan's interest advance was cut back: the amount the trustee reported against the engine's rule,
    the month's net interest times the reduction as a share of the balance."""
    fees = _fees(key)
    _, _, loans = history(key)
    loans = loans.sort_values(["pros_id", "month"])
    loans["withheld"] = loans.groupby("pros_id")["cumulative_aser"].diff()
    cut = loans[(loans["withheld"] > 0.0) & (loans["appraisal_reduction_amount"] > 0.0)].copy()
    loan_id = cut["pros_id"].str.extract(r"^(\d+)")[0].astype(int)
    net = cut["scheduled_interest"] * (1.0 - fees.reindex(loan_id).to_numpy(float) / (cut["rate_pct"] / 100.0))
    cut["rule"] = net * cut["appraisal_reduction_amount"] / cut["beginning_balance"]
    return cut[["month", "pros_id", "beginning_balance", "appraisal_reduction_amount", "withheld", "rule"]]
