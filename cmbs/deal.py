"""Declarative description of a sequential-pay conduit CMBS deal.

The waterfall engine reads everything deal-specific from a DealSpec: the class
table, coupon rules, which classes the interest-only strips reference, the
planned-balance class and the order of payment. Features the engine has not
been verified against a prospectus for are rejected at load time.

A deal whose sponsor keeps a vertical slice (an "RR Interest" that takes a fixed
share of every dollar collected and every dollar lost) gives that share as
`retained_share`. The classes described here are then the other certificates,
and the waterfall runs on their share of the pool.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

COUPON_TYPES = {"fixed", "wac_cap", "wac", "wac_strip"}
UNSUPPORTED_FEATURES = ("exchangeable_classes", "wac_minus_strip", "yield_maintenance_groups")


@dataclass(frozen=True)
class ClassSpec:
    name: str
    kind: str                     # "principal" or "notional"
    balance: float                # initial certificate balance or notional amount
    coupon_type: str              # fixed | wac_cap | wac | wac_strip
    rate: float | None = None     # fixed rate, or the cap for wac_cap
    references: tuple[str, ...] = ()  # notional classes: the principal classes they track
    rating: str = ""              # expected ratings at issuance, as published
    pricing_bucket: str = ""      # row of a spread grid this class is priced off


@dataclass(frozen=True)
class DealSpec:
    name: str
    classes: dict[str, ClassSpec]
    senior_interest: tuple[str, ...]      # paid pro rata, first
    senior_principal: tuple[str, ...]     # sequential order of the senior principal classes
    planned_class: str | None             # paid to its planned balance ahead of the sequence
    planned_balance: dict[str, float]     # "YYYY-MM" of distribution -> planned balance
    subordinate: tuple[str, ...]          # paid sequentially after the senior classes
    first_due: tuple[int, int]            # (year, month) of the first due date after the cut-off
    settlement: str                       # ISO date
    accrual_start: str                    # ISO date from which accrued interest is paid at settlement
    assumed_distribution_day: int = 15
    retained_share: float = 0.0           # share of the pool held as a vertical slice outside these classes
    servicing: dict = field(default_factory=dict)  # special servicing and liquidation fee terms
    io_pricing: dict = field(default_factory=dict)  # prepayment speed at which interest-only classes are quoted
    meta: dict = field(default_factory=dict)

    @property
    def principal_classes(self) -> tuple[str, ...]:
        """All principal classes in order of seniority for loss allocation (senior first)."""
        return self.senior_principal + self.subordinate

    def planned_balance_for(self, year: int, month: int) -> float:
        """Planned balance for a distribution month; zero after the schedule ends."""
        key = f"{year:04d}-{month:02d}"
        if key in self.planned_balance:
            return self.planned_balance[key]
        first = min(self.planned_balance)
        return self.planned_balance[first] if key < first else 0.0


def load_deal(path: str | Path) -> DealSpec:
    raw = json.loads(Path(path).read_text())
    for feature in UNSUPPORTED_FEATURES:
        if raw.get(feature):
            raise NotImplementedError(
                f"deal {raw.get('name')!r} uses {feature}, which this engine has not been verified for"
            )

    classes: dict[str, ClassSpec] = {}
    for item in raw["classes"]:
        spec = ClassSpec(
            name=item["name"],
            kind=item["kind"],
            balance=float(item["balance"]),
            coupon_type=item["coupon_type"],
            rate=item.get("rate"),
            references=tuple(item.get("references", ())),
            rating=item.get("rating", ""),
            pricing_bucket=item.get("pricing_bucket", ""),
        )
        if spec.coupon_type not in COUPON_TYPES:
            raise ValueError(f"class {spec.name}: unknown coupon type {spec.coupon_type!r}")
        if spec.kind not in ("principal", "notional"):
            raise ValueError(f"class {spec.name}: unknown kind {spec.kind!r}")
        if spec.coupon_type in ("fixed", "wac_cap") and spec.rate is None:
            raise ValueError(f"class {spec.name}: coupon type {spec.coupon_type} needs a rate")
        if (spec.kind == "notional") != (spec.coupon_type == "wac_strip"):
            raise ValueError(f"class {spec.name}: notional classes must be wac_strip and vice versa")
        classes[spec.name] = spec

    waterfall = raw["waterfall"]
    deal = DealSpec(
        name=raw["name"],
        classes=classes,
        senior_interest=tuple(waterfall["senior_interest"]),
        senior_principal=tuple(waterfall["senior_principal"]),
        planned_class=waterfall.get("planned_class"),
        planned_balance=dict(raw.get("planned_balance", {})),
        subordinate=tuple(waterfall["subordinate"]),
        first_due=tuple(raw["first_due"]),
        settlement=raw["settlement"],
        accrual_start=raw["accrual_start"],
        assumed_distribution_day=raw.get("assumed_distribution_day", 15),
        retained_share=float(raw.get("retained_share", 0.0)),
        servicing=dict(raw.get("servicing", {})),
        io_pricing=dict(raw.get("io_pricing", {})),
        meta=raw.get("meta", {}),
    )
    _validate(deal)
    return deal


def _validate(deal: DealSpec) -> None:
    if not 0.0 <= deal.retained_share < 1.0:
        raise ValueError("retained_share must be at least 0 and below 1")
    principal = [c.name for c in deal.classes.values() if c.kind == "principal"]
    notional = [c.name for c in deal.classes.values() if c.kind == "notional"]
    ordered = list(deal.principal_classes)
    if sorted(ordered) != sorted(principal):
        raise ValueError("every principal class must appear exactly once in senior_principal or subordinate")
    expected_senior = sorted(list(deal.senior_principal) + notional)
    if sorted(deal.senior_interest) != expected_senior:
        raise ValueError("senior_interest must be the senior principal classes plus all notional classes")
    if deal.planned_class is not None:
        if deal.planned_class not in deal.senior_principal:
            raise ValueError("planned_class must be a senior principal class")
        if not deal.planned_balance:
            raise ValueError("planned_class given without a planned_balance schedule")
    for name in notional:
        spec = deal.classes[name]
        if not spec.references or any(r not in principal for r in spec.references):
            raise ValueError(f"class {name}: references must be principal classes")
        initial = sum(deal.classes[r].balance for r in spec.references)
        if abs(initial - spec.balance) > 0.5:
            raise ValueError(f"class {name}: notional {spec.balance} != referenced balances {initial}")
