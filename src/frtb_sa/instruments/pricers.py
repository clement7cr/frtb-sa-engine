"""JAX pricers. Each returns the *position* value in EUR for one trade.

Trade parameters are passed as a dict of scalars so that a whole instrument type can be
priced (and differentiated) in one ``jax.vmap`` call.

======================  ==============================================================
eq_option               Black-Scholes, continuous dividend, vol from the ATM term
                        structure + sticky-moneyness skew
eq_forward              S e^{-q tau} - K DF(tau)
eq_stock                n S
irs                     annual fixed leg vs floating leg at par, single curve
swaption                European, physically settled, Bachelier (normal vol)
======================  ==============================================================
"""

from __future__ import annotations

import jax.numpy as jnp
from jax.scipy.stats import norm

from ..market.market import Market, discount, eq_vol, swaption_vol, zero_rate

MAX_PAYMENTS = 32


# ----------------------------------------------------------------------------- equities
def eq_option_implied_vol(p: dict, m: Market) -> jnp.ndarray:
    tau = jnp.maximum(p["maturity"] - m.time, 1e-6)
    return eq_vol(m, p["eq"], tau, p["strike"] / m.spot[p["eq"]])


def eq_option_value(p: dict, m: Market, vol: jnp.ndarray | None = None) -> jnp.ndarray:
    tau = jnp.maximum(p["maturity"] - m.time, 1e-6)
    s = m.spot[p["eq"]]
    k = p["strike"]
    sigma = eq_option_implied_vol(p, m) if vol is None else vol
    r = zero_rate(m, 0, tau)  # equities are EUR-denominated (currency index 0)
    q = m.eq_div[p["eq"]]
    sd = sigma * jnp.sqrt(tau)
    d1 = (jnp.log(s / k) + (r - q + 0.5 * sigma**2) * tau) / sd
    d2 = d1 - sd
    call = s * jnp.exp(-q * tau) * norm.cdf(d1) - k * jnp.exp(-r * tau) * norm.cdf(d2)
    put = k * jnp.exp(-r * tau) * norm.cdf(-d2) - s * jnp.exp(-q * tau) * norm.cdf(-d1)
    unit = jnp.where(p["is_call"] > 0.5, call, put)
    return p["qty"] * p["mult"] * unit


def eq_forward_value(p: dict, m: Market) -> jnp.ndarray:
    tau = jnp.maximum(p["maturity"] - m.time, 0.0)
    s = m.spot[p["eq"]]
    q = m.eq_div[p["eq"]]
    return p["qty"] * p["mult"] * (s * jnp.exp(-q * tau) - p["strike"] * discount(m, 0, tau))


def eq_stock_value(p: dict, m: Market) -> jnp.ndarray:
    return p["qty"] * m.spot[p["eq"]]


# ----------------------------------------------------------------------------- rates
def irs_value(p: dict, m: Market) -> jnp.ndarray:
    """Receiver value = N [K sum DF(t_i) - (1 - DF(T_n))];  payer = - receiver."""
    times = p["maturity"] - jnp.arange(MAX_PAYMENTS, dtype=jnp.float64) - m.time
    alive = times > 1e-9
    dfs = discount(m, p["ccy"], jnp.where(alive, times, 0.0))
    annuity = jnp.sum(jnp.where(alive, dfs, 0.0))
    df_end = discount(m, p["ccy"], jnp.maximum(p["maturity"] - m.time, 0.0))
    receiver = p["fixed"] * annuity - (1.0 - df_end)
    return p["notional"] * p["receive"] * receiver * m.fx[p["ccy"]]


def _underlying(p: dict, m: Market) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Forward swap rate, annuity and time to expiry of the swaption's underlying."""
    t0 = p["expiry"] - m.time
    pay = t0 + 1.0 + jnp.arange(MAX_PAYMENTS, dtype=jnp.float64)
    alive = jnp.arange(MAX_PAYMENTS) < p["tenor"]
    annuity = jnp.sum(jnp.where(alive, discount(m, p["ccy"], jnp.where(alive, pay, 1.0)), 0.0))
    df0 = discount(m, p["ccy"], t0)
    dfn = discount(m, p["ccy"], t0 + p["tenor"])
    return (df0 - dfn) / annuity, annuity, t0


def swaption_implied_vol(p: dict, m: Market) -> jnp.ndarray:
    t0 = jnp.maximum(p["expiry"] - m.time, 1e-6)
    return swaption_vol(m, p["ccy"], t0, p["tenor"])


def swaption_value(p: dict, m: Market, vol: jnp.ndarray | None = None) -> jnp.ndarray:
    fwd, annuity, t0 = _underlying(p, m)
    t0 = jnp.maximum(t0, 1e-6)
    sigma = swaption_implied_vol(p, m) if vol is None else vol
    sd = sigma * jnp.sqrt(t0)
    d = (fwd - p["strike"]) / sd
    payer = (fwd - p["strike"]) * norm.cdf(d) + sd * norm.pdf(d)
    receiver = (p["strike"] - fwd) * norm.cdf(-d) + sd * norm.pdf(d)
    unit = jnp.where(p["payer"] > 0.5, payer, receiver)
    return p["notional"] * annuity * unit * m.fx[p["ccy"]]


PRICERS = {
    "eq_option": eq_option_value,
    "eq_forward": eq_forward_value,
    "eq_stock": eq_stock_value,
    "irs": irs_value,
    "swaption": swaption_value,
}
IMPLIED_VOL = {"eq_option": eq_option_implied_vol, "swaption": swaption_implied_vol}
HAS_OPTIONALITY = {"eq_option", "swaption"}
