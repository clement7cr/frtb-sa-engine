"""Pricers and AAD sensitivities against finite differences and closed-form identities."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from frtb_sa.instruments.pricers import (
    _underlying,
    eq_option_implied_vol,
    eq_option_value,
    irs_value,
    swaption_value,
)
from frtb_sa.market.simulate import simulate_market
from frtb_sa.portfolio.book import EQ_INDEX, Book, Trade
from frtb_sa.portfolio.generate import par_rate
from frtb_sa.sensitivities.sbm import sensitivities, trade_values


@pytest.fixture(scope="module")
def market():
    return simulate_market(2, np.random.default_rng(0)).markets[0]


def _opt(eq="SX5E", strike=5000.0, maturity=1.3, call=1.0, qty=100.0):
    return Trade("OPT", "eq_option", {"eq": EQ_INDEX[eq], "strike": strike, "maturity": maturity, "is_call": call,
                                      "mult": 10.0, "qty": qty}, "EQD", "test option")


def _p(trade):
    return {k: jnp.asarray(v) for k, v in trade.params.items()}


def test_put_call_parity(market):
    c, p = _opt(call=1.0), _opt(call=0.0)
    vol = eq_option_implied_vol(_p(c), market)
    diff = float(eq_option_value(_p(c), market, vol) - eq_option_value(_p(p), market, vol))
    s, k, t = float(market.spot[0]), 5000.0, 1.3
    r = float(jnp.interp(t, jnp.asarray([0.25, 0.5, 1, 2, 3, 5, 10, 15, 20, 30.0]), market.zero[0]))
    q = float(market.eq_div[0])
    assert diff == pytest.approx(100 * 10 * (s * np.exp(-q * t) - k * np.exp(-r * t)), rel=1e-10)


def test_swap_at_par_is_worth_zero_and_swaption_parity(market):
    k = par_rate(market, "EUR", 10.0)
    swap = {"ccy": 0, "maturity": 10.0, "fixed": k, "receive": 1.0, "notional": 1e6}
    assert float(irs_value(swap, market)) == pytest.approx(0.0, abs=1e-6)
    base = {"ccy": 0, "expiry": 2.0, "tenor": 5.0, "strike": 0.025, "notional": 1e6}
    payer = float(swaption_value({**base, "payer": 1.0}, market))
    receiver = float(swaption_value({**base, "payer": 0.0}, market))
    fwd, annuity, _ = _underlying(base, market)
    assert payer - receiver == pytest.approx(1e6 * float(annuity) * (float(fwd) - 0.025), rel=1e-9)


def _row(df, rt, **kw):
    sel = df[df.RiskType == rt]
    for k, v in kw.items():
        sel = sel[sel[k] == v]
    return float(sel.Amount.sum())


def test_girr_delta_matches_one_bp_bump(market):
    swap = Trade("SWP", "irs", {"ccy": 0, "maturity": 7.0, "fixed": 0.03, "receive": 1.0, "notional": 1e8}, "RATES", "")
    sens = sensitivities(Book([swap]), market)
    v0 = float(trade_values(Book([swap]), market).iloc[0])
    for k, ten in ((5, "5"), (6, "10")):  # the 7y flows map to the 5y and 10y vertices
        bumped = market._replace(zero=market.zero.at[0, k].add(1e-4))
        fd = (float(trade_values(Book([swap]), bumped).iloc[0]) - v0) / 1e-4  # MAR21 definition
        assert _row(sens, "GIRR_DELTA", Label1=ten) == pytest.approx(fd, rel=1e-3)


def test_equity_delta_matches_mar21_definition(market):
    opt = _opt()
    sens = sensitivities(Book([opt]), market)
    v0 = float(trade_values(Book([opt]), market).iloc[0])
    up = float(trade_values(Book([opt]), market._replace(spot=market.spot.at[0].multiply(1.01))).iloc[0])
    dn = float(trade_values(Book([opt]), market._replace(spot=market.spot.at[0].multiply(0.99))).iloc[0])
    central = (up - dn) / 0.02
    assert _row(sens, "EQ_DELTA", Qualifier="SX5E") == pytest.approx(central, rel=1e-3)
    one_sided = (up - v0) / 0.01  # literal MAR21 one-sided bump: differs by a gamma term
    assert _row(sens, "EQ_DELTA", Qualifier="SX5E") == pytest.approx(one_sided, rel=0.05)


def test_vega_is_vega_times_implied_vol_and_maps_to_two_vertices(market):
    opt = _opt(maturity=2.0)  # between the 1y and 3y vertices
    sens = sensitivities(Book([opt]), market)
    vol = eq_option_implied_vol(_p(opt), market)
    bs_vega = float((eq_option_value(_p(opt), market, vol + 1e-5) - eq_option_value(_p(opt), market, vol - 1e-5)) / 2e-5)
    rows = sens[sens.RiskType == "EQ_VEGA"]
    assert set(rows.Label1) == {"1", "3"}
    assert rows.Amount.sum() == pytest.approx(bs_vega * float(vol), rel=1e-4)


def test_curvature_sign_long_and_short_option(market):
    long_opt, short_opt = _opt(qty=100.0), _opt(qty=-100.0)
    s_long = sensitivities(Book([long_opt]), market)
    s_short = sensitivities(Book([short_opt]), market)
    up_long = _row(s_long, "EQ_CURV", Label1="UP")
    assert up_long < 0  # long convexity: no curvature charge
    assert _row(s_short, "EQ_CURV", Label1="UP") == pytest.approx(-up_long, rel=1e-10)
    # CVR+ = -(V(S(1+RW)) - V(S) - RW * delta), RW = 15% for bucket 12
    v0 = float(trade_values(Book([long_opt]), market).iloc[0])
    vu = float(trade_values(Book([long_opt]), market._replace(spot=market.spot.at[0].multiply(1.15))).iloc[0])
    delta = _row(s_long, "EQ_DELTA", Qualifier="SX5E")
    assert up_long == pytest.approx(-(vu - v0 - 0.15 * delta), rel=1e-10)


def test_fx_delta_equals_eur_value_of_usd_trade(market):
    swap = Trade("USD", "irs", {"ccy": 1, "maturity": 5.0, "fixed": 0.05, "receive": 1.0, "notional": 1e8}, "RATES", "")
    sens = sensitivities(Book([swap]), market)
    v = float(trade_values(Book([swap]), market).iloc[0])
    assert _row(sens, "FX_DELTA") == pytest.approx(v, rel=1e-10)  # linear in the FX rate
