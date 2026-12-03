"""Market data as a JAX pytree, laid out on the FRTB vertices.

Placing the market data exactly on the MAR21 vertices (GIRR tenors, vega option and
underlying maturities) means that the gradient of a price with respect to the market
*is* the regulatory sensitivity: linear interpolation automatically splits a sensitivity
between the two neighbouring vertices, which is the mapping MAR21 asks for.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..regulation.params import GIRR_TENORS, GIRR_VEGA_UNDERLYING_MATURITIES, VEGA_OPTION_MATURITIES

TENORS = jnp.asarray(GIRR_TENORS)
VEGA_EXPIRIES = jnp.asarray(VEGA_OPTION_MATURITIES)
VEGA_UNDERLYINGS = jnp.asarray(GIRR_VEGA_UNDERLYING_MATURITIES)


class Market(NamedTuple):
    """All arrays are risk factors except ``eq_skew`` and ``eq_div`` (static here)."""

    time: jnp.ndarray  # scalar, years since start
    zero: jnp.ndarray  # (n_ccy, 10) continuously-compounded zero rates on GIRR tenors
    fx: jnp.ndarray  # (n_ccy,) EUR per unit of currency (EUR = 1)
    spot: jnp.ndarray  # (n_eq,)
    eq_atm: jnp.ndarray  # (n_eq, 5) ATM implied vol on the vega option-maturity vertices
    eq_skew: jnp.ndarray  # (n_eq,)
    eq_div: jnp.ndarray  # (n_eq,)
    swpt_vol: jnp.ndarray  # (n_ccy, 5, 5) normal vol on (option maturity x underlying maturity)


def discount(m: Market, ccy: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
    """DF(t) for currency index ``ccy``; t may be an array (times from today)."""
    z = jnp.interp(t, TENORS, m.zero[ccy])
    return jnp.exp(-z * t)


def zero_rate(m: Market, ccy: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
    return jnp.interp(t, TENORS, m.zero[ccy])


def eq_vol(m: Market, eq: jnp.ndarray, t: jnp.ndarray, moneyness: jnp.ndarray) -> jnp.ndarray:
    atm = jnp.interp(t, VEGA_EXPIRIES, m.eq_atm[eq])
    z = jnp.log(moneyness) / jnp.sqrt(jnp.maximum(t, 1e-6))
    return jnp.maximum(atm + m.eq_skew[eq] * z, 0.03)


def swaption_vol(m: Market, ccy: jnp.ndarray, expiry: jnp.ndarray, tenor: jnp.ndarray) -> jnp.ndarray:
    grid = m.swpt_vol[ccy]  # (5 expiries, 5 underlying maturities)
    by_expiry = jnp.stack([jnp.interp(tenor, VEGA_UNDERLYINGS, grid[i]) for i in range(grid.shape[0])])
    return jnp.interp(expiry, VEGA_EXPIRIES, by_expiry)


def to_numpy(m: Market) -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in m._asdict().items()}
