"""Initial book and daily trade flow."""

from __future__ import annotations

import numpy as np

from ..instruments.pricers import _underlying, irs_value
from ..market.market import Market, zero_rate
from .book import CCY_INDEX, EQUITIES, Book, TradeFactory


def par_rate(m: Market, ccy: str, maturity: float) -> float:
    base = {"ccy": CCY_INDEX[ccy], "maturity": maturity, "receive": 1.0, "notional": 1.0}
    v0 = float(irs_value({**base, "fixed": 0.0}, m))
    v1 = float(irs_value({**base, "fixed": 1.0}, m))
    return -v0 / (v1 - v0)


def forward_swap_rate(m: Market, ccy: str, expiry: float, tenor: float) -> float:
    p = {"ccy": CCY_INDEX[ccy], "expiry": expiry, "tenor": tenor}
    return float(_underlying(p, m)[0])


def _spot_dict(m: Market) -> dict[str, float]:
    return {e.name: float(m.spot[i]) for i, e in enumerate(EQUITIES)}


def initial_book(m: Market, factory: TradeFactory, n_eq_options: int = 45, n_stocks: int = 6,
                 n_swaps: int = 18, n_swaptions: int = 14) -> Book:
    t = float(m.time)
    spot = _spot_dict(m)
    book = Book()
    for _ in range(n_eq_options):
        book.trades.append(factory.eq_option(spot, t, 0))
    for _ in range(n_stocks):
        book.trades.append(factory.eq_stock(0))

    def pr(ccy: str, mat: float) -> float:
        return par_rate(m, ccy, mat)

    def fw(ccy: str, expiry: float, tenor: float) -> float:
        return forward_swap_rate(m, ccy, expiry, tenor)

    for _ in range(n_swaps):
        book.trades.append(factory.irs(pr, t, 0))
    for _ in range(n_swaptions):
        book.trades.append(factory.swaption(fw, t, 0))
    return book


def add_delta_hedges(book: Book, m: Market, factory: TradeFactory, cash_delta: dict[str, float], day: int) -> None:
    """One 1-year forward per equity name, sized to neutralise the cash delta (MAR21 definition)."""
    t = float(m.time)
    spot = _spot_dict(m)
    r = float(zero_rate(m, 0, 1.0))
    for e in EQUITIES:
        cd = cash_delta.get(e.name, 0.0)
        if abs(cd) < 1.0:
            continue
        unit = e.multiplier * spot[e.name] * np.exp(-e.dividend * 1.0)  # cash delta of one forward
        qty = float(-round(cd / unit))
        if qty != 0:
            book.trades.append(factory.eq_forward(e.name, qty, spot, r, t, day))


def daily_flow(book: Book, m: Market, factory: TradeFactory, rng: np.random.Generator, day: int,
               p_new: float = 0.35) -> list[str]:
    """Random new trades of the day; returns the ids added."""
    added = []
    t = float(m.time)
    spot = _spot_dict(m)
    while rng.random() < p_new:
        u = rng.random()
        if u < 0.45:
            tr = factory.eq_option(spot, t, day)
        elif u < 0.75:
            tr = factory.irs(lambda c, mat: par_rate(m, c, mat), t, day)
        else:
            tr = factory.swaption(lambda c, e, n: forward_swap_rate(m, c, e, n), t, day)
        book.trades.append(tr)
        added.append(tr.trade_id)
        p_new *= 0.6
    return added
