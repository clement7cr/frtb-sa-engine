"""Static data of the simulated universe, trades, and book generation.

The equity names are fictional (sector-labelled) single names plus two broad European
indices; only their MAR21 bucket matters for the capital calculation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CURRENCIES = ("EUR", "USD")


@dataclass(frozen=True)
class EquitySpec:
    name: str
    bucket: int
    spot: float
    dividend: float
    atm_vol: float
    skew: float
    multiplier: float
    sector: str


EQUITIES: tuple[EquitySpec, ...] = (
    EquitySpec("SX5E", 12, 4900.0, 0.030, 0.17, -0.20, 10.0, "index, large cap advanced"),
    EquitySpec("CAC", 12, 7400.0, 0.032, 0.18, -0.22, 10.0, "index, large cap advanced"),
    EquitySpec("BANK_A", 8, 60.0, 0.050, 0.28, -0.15, 100.0, "financials, large cap advanced"),
    EquitySpec("BANK_B", 8, 45.0, 0.055, 0.30, -0.15, 100.0, "financials, large cap advanced"),
    EquitySpec("ENERGY_A", 7, 55.0, 0.050, 0.26, -0.12, 100.0, "energy, large cap advanced"),
    EquitySpec("TELECOM_A", 6, 12.0, 0.060, 0.24, -0.10, 100.0, "telecoms, large cap advanced"),
    EquitySpec("RETAIL_A", 5, 80.0, 0.030, 0.25, -0.12, 100.0, "consumer, large cap advanced"),
    EquitySpec("SMALLCAP_A", 10, 25.0, 0.020, 0.38, -0.10, 100.0, "small cap advanced"),
)
EQ_INDEX = {e.name: i for i, e in enumerate(EQUITIES)}
CCY_INDEX = {c: i for i, c in enumerate(CURRENCIES)}


@dataclass
class Trade:
    trade_id: str
    kind: str  # eq_option | eq_forward | eq_stock | irs | swaption
    params: dict[str, float]
    desk: str
    description: str
    booked_day: int = 0

    @property
    def equity(self) -> str | None:
        return EQUITIES[int(self.params["eq"])].name if "eq" in self.params else None

    @property
    def currency(self) -> str:
        return CURRENCIES[int(self.params.get("ccy", 0))]


@dataclass
class Book:
    trades: list[Trade] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.trades)

    def ids(self) -> list[str]:
        return [t.trade_id for t in self.trades]

    def copy(self) -> Book:
        return Book(list(self.trades))


class TradeFactory:
    """Generates realistic random trades; ids are unique across the whole simulation."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.counter = 0

    def _id(self, prefix: str) -> str:
        self.counter += 1
        return f"{prefix}-{self.counter:04d}"

    # --------------------------------------------------------------------- equities
    def eq_option(self, spot: dict[str, float], time: float, day: int, name: str | None = None) -> Trade:
        rng = self.rng
        spec = EQUITIES[EQ_INDEX[name]] if name else EQUITIES[int(rng.integers(len(EQUITIES)))]
        s0 = spot[spec.name]
        is_index = spec.bucket in (12, 13)
        strike = s0 * rng.uniform(0.8, 1.2)
        strike = round(strike / (25.0 if is_index else 0.5)) * (25.0 if is_index else 0.5)
        maturity = time + float(rng.choice([0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]))
        is_call = float(rng.random() < 0.5)
        qty = float(rng.choice([-1, 1]) * round(rng.uniform(100, 1500 if is_index else 800)))
        kind = "Call" if is_call else "Put"
        return Trade(
            self._id("EQD"),
            "eq_option",
            {"eq": EQ_INDEX[spec.name], "strike": strike, "maturity": maturity, "is_call": is_call,
             "mult": spec.multiplier, "qty": qty},
            "EQD",
            f"{spec.name} {kind} K={strike:g} exp={maturity - time:.2f}y",
            day,
        )

    def eq_stock(self, day: int) -> Trade:
        spec = EQUITIES[int(self.rng.integers(2, len(EQUITIES)))]  # single names only
        qty = float(self.rng.choice([-1, 1]) * round(self.rng.uniform(1e4, 2e5), -3))
        return Trade(self._id("EQC"), "eq_stock", {"eq": EQ_INDEX[spec.name], "qty": qty}, "EQD", f"{spec.name} shares", day)

    def eq_forward(self, name: str, qty: float, spot: dict[str, float], rate: float, time: float, day: int) -> Trade:
        spec = EQUITIES[EQ_INDEX[name]]
        maturity = time + 1.0
        strike = round(spot[name] * np.exp((rate - spec.dividend) * 1.0), 2)
        return Trade(
            self._id("EQH"),
            "eq_forward",
            {"eq": EQ_INDEX[name], "strike": strike, "maturity": maturity, "mult": spec.multiplier, "qty": qty},
            "EQD",
            f"{name} forward 1y (delta hedge)",
            day,
        )

    # --------------------------------------------------------------------- rates
    def irs(self, par_rate_fn, time: float, day: int, ccy: str | None = None, maturity: float | None = None,
            notional: float | None = None, receive: float | None = None, tag: str = "") -> Trade:
        rng = self.rng
        ccy = ccy or ("EUR" if rng.random() < 0.7 else "USD")
        tenor = maturity if maturity is not None else float(rng.choice([2, 3, 5, 7, 10, 15, 20, 30]))
        mat = time + tenor
        fixed = par_rate_fn(ccy, mat) + (0.0 if tag else rng.uniform(-0.005, 0.005))
        fixed = round(fixed, 5)
        notional = notional if notional is not None else float(round(rng.uniform(10e6, 100e6), -6))
        receive = receive if receive is not None else float(rng.choice([-1.0, 1.0]))
        side = "Rec" if receive > 0 else "Pay"
        return Trade(
            self._id("RAT"),
            "irs",
            {"ccy": CCY_INDEX[ccy], "maturity": mat, "fixed": fixed, "receive": receive, "notional": notional},
            "RATES",
            f"{ccy} IRS {side} {fixed:.3%} {tenor:g}y{tag}",
            day,
        )

    def swaption(self, fwd_rate_fn, time: float, day: int, ccy: str | None = None) -> Trade:
        rng = self.rng
        ccy = ccy or ("EUR" if rng.random() < 0.7 else "USD")
        expiry = float(rng.choice([0.5, 1.0, 2.0, 3.0, 5.0]))
        tenor = float(rng.choice([2, 5, 10]))
        atm = fwd_rate_fn(ccy, time + expiry, tenor)
        strike = round(atm + rng.uniform(-0.005, 0.005), 4)
        payer = float(rng.random() < 0.5)
        notional = float(rng.choice([-1, 1]) * round(rng.uniform(20e6, 150e6), -6))
        kind = "Payer" if payer else "Receiver"
        side = "long" if notional > 0 else "short"
        return Trade(
            self._id("RAT"),
            "swaption",
            {"ccy": CCY_INDEX[ccy], "expiry": time + expiry, "tenor": tenor, "strike": strike, "payer": payer,
             "notional": notional},
            "RATES",
            f"{ccy} {kind} {expiry:g}y x {tenor:g}y K={strike:.2%} ({side})",
            day,
        )
