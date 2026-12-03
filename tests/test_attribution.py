"""Integrated gradients, day explain and hedge optimisation on small cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from frtb_sa.attribution.explain import explain_day, integrated_gradients
from frtb_sa.attribution.optimizer import naive_hedges, optimise_hedges
from frtb_sa.capital.engine import CapitalEngine
from frtb_sa.capital.inputs import net_vector, trade_matrix, universe_from
from frtb_sa.regulation.risk_factors import validate_sensitivities

COLS = ["TradeID", "RiskType", "Qualifier", "Bucket", "Label1", "Label2", "Amount"]


def _df(rows):
    return validate_sensitivities(pd.DataFrame(rows, columns=COLS))


@pytest.fixture(scope="module")
def delta_book():
    old = _df(
        [
            ("A", "GIRR_DELTA", "EUR", "EUR", "5", "", 3e8),
            ("A", "GIRR_DELTA", "EUR", "EUR", "10", "", -1e8),
            ("B", "EQ_DELTA", "SX5E", "12", "", "", 4e6),
        ]
    )
    new = pd.concat([old, _df([("C", "EQ_DELTA", "BANK_A", "8", "", "", -3e6), ("C", "GIRR_DELTA", "EUR", "EUR", "10", "", 2e8)])])
    universe = universe_from(new)
    return old, new, universe, CapitalEngine(universe)


def test_integrated_gradients_are_complete_on_smooth_path(delta_book):
    old, new, u, eng = delta_book
    a, b = net_vector(old, u), net_vector(new, u)
    attr, jump = integrated_gradients(eng, a, b)
    assert attr.sum() + jump == pytest.approx(float(eng.capital(b) - eng.capital(a)), rel=1e-12)
    assert abs(jump) < 1e-6 * float(eng.capital(b))  # delta-only capital is continuous


def test_explain_day_trade_attribution_adds_up(delta_book):
    old, new, u, eng = delta_book
    x_prev, x_mid = net_vector(old, u), net_vector(new, u)
    tx_mid, ids_mid = trade_matrix(new, u)
    tx_prev, ids_prev = trade_matrix(old, u)
    ex = explain_day(eng, x_prev, x_mid, x_mid, tx_mid, tx_prev, ids_mid, ids_prev)
    assert list(ex.by_trade.index) == ["C"]  # only the new trade moves the capital
    assert ex.by_trade.sum() == pytest.approx(ex.position_effect, rel=1e-6)
    assert ex.market_effect == pytest.approx(0.0, abs=1e-6)


def test_optimiser_beats_textbook_hedge():
    book = _df(
        [
            ("A", "EQ_DELTA", "SX5E", "12", "", "", 5e6),
            ("A", "EQ_DELTA", "CAC", "12", "", "", -2e6),
            ("B", "GIRR_DELTA", "EUR", "EUR", "2", "", 4e8),
            ("B", "GIRR_DELTA", "EUR", "EUR", "30", "", -3e8),
        ]
    )
    hedge = _df(
        [
            ("H1", "EQ_DELTA", "SX5E", "12", "", "", 1.0),
            ("H2", "GIRR_DELTA", "EUR", "EUR", "10", "", 1.0),
            ("H3", "GIRR_DELTA", "EUR", "EUR", "2", "", 1.0),
            ("H3", "GIRR_DELTA", "EUR", "EUR", "30", "", 0.0),
        ]
    )
    u = universe_from(pd.concat([book, hedge]))
    eng = CapitalEngine(u)
    x = net_vector(book, u)
    hx, ids = trade_matrix(hedge, u)
    keys = u.slot_keys
    targets = [
        (ids.index("H1"), np.array([k.risk_type == "EQ_DELTA" and k.qualifier == "SX5E" for k in keys])),
        (ids.index("H2"), np.array([k.risk_type == "GIRR_DELTA" for k in keys])),
    ]
    naive = float(eng.capital(x + naive_hedges(x, hx, targets) @ hx))
    res = optimise_hedges(eng, x, hx, np.zeros(3), steps=1500, scale=np.array([1e6, 1e8, 1e8]))
    assert res.capital_after < naive < res.capital_before
