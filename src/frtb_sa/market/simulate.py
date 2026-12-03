"""Daily market path: equities, implied vols, EUR / USD curves, swaption vols, EUR/USD.

Deliberately simple dynamics (the subject of this project is the capital calculation,
not the market model), with one genuine stress day so that the capital explain has a
large market-driven move to decompose.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from ..portfolio.book import CURRENCIES, EQUITIES
from ..regulation.params import GIRR_TENORS
from .market import Market

ONE_DAY = 1.0 / 252.0
NS_TAU = 2.0
NS_INIT = {"EUR": (0.029, -0.009, 0.005), "USD": (0.043, -0.006, 0.004)}
SWPT_VOL_INIT = {"EUR": 0.0085, "USD": 0.0105}


def nelson_siegel(t: np.ndarray, b0: float, b1: float, b2: float, tau: float = NS_TAU) -> np.ndarray:
    x = np.asarray(t) / tau
    load = (1 - np.exp(-x)) / x
    return b0 + b1 * load + b2 * (load - np.exp(-x))


def _swaption_grid(level: float) -> np.ndarray:
    """Normal vols on (option maturity x underlying maturity): humped in expiry, flat-ish in tenor."""
    exp = np.array([0.5, 1, 3, 5, 10])
    und = np.array([0.5, 1, 3, 5, 10])
    hump = 1.0 + 0.10 * np.exp(-((np.log(exp) - np.log(2.0)) ** 2))
    tilt = 1.0 - 0.03 * np.log(und)
    return level * hump[:, None] * tilt[None, :]


def _atm_term(level: float, slope: float) -> np.ndarray:
    exp = np.array([0.5, 1, 3, 5, 10])
    return np.maximum(level + slope * np.log(exp), 0.06)


@dataclass
class MarketPath:
    markets: list[Market]
    stress_day: int


def simulate_market(n_days: int, rng: np.random.Generator, stress_day: int | None = None) -> MarketPath:
    n_eq = len(EQUITIES)
    stress_day = stress_day if stress_day is not None else int(n_days * 0.45)
    spots = np.array([e.spot for e in EQUITIES])
    atm = np.array([e.atm_vol for e in EQUITIES])
    slope = np.full(n_eq, 0.006)
    ns = {c: np.array(NS_INIT[c]) for c in CURRENCIES}
    swpt = dict(SWPT_VOL_INIT)
    fx_usd = 0.92
    idx_vol = np.array([0.011 if e.bucket in (12, 13) else 0.017 for e in EQUITIES])
    beta = np.array([1.0 if e.bucket in (12, 13) else 1.1 for e in EQUITIES])

    markets = []
    for day in range(n_days + 1):
        if day > 0:
            common = rng.standard_normal()
            idio = rng.standard_normal(n_eq)
            ret = idx_vol * (0.85 * beta * common + np.sqrt(1 - 0.85**2) * idio)
            vol_jump = 0.0
            rate_jump = 0.0
            if day == stress_day:
                ret = -0.055 * beta + 0.01 * rng.standard_normal(n_eq)
                vol_jump, rate_jump = 0.07, -0.0012
            spots = spots * np.exp(ret)
            atm = np.maximum(atm - 0.5 * ret + 0.003 * rng.standard_normal(n_eq) + vol_jump, 0.08)
            slope = slope + 0.2 * ret - 0.2 * vol_jump + 0.0015 * rng.standard_normal(n_eq)
            for c in CURRENCIES:
                ns[c] = ns[c] + np.array([4e-4, 5e-4, 6e-4]) * rng.standard_normal(3)
                ns[c][0] += rate_jump
                swpt[c] = max(swpt[c] * np.exp(0.02 * rng.standard_normal() + (0.15 if day == stress_day else 0.0)), 0.003)
            fx_usd *= np.exp(0.005 * rng.standard_normal())

        zero = np.stack([nelson_siegel(np.array(GIRR_TENORS), *ns[c]) for c in CURRENCIES])
        markets.append(
            Market(
                time=jnp.asarray(day * ONE_DAY),
                zero=jnp.asarray(zero),
                fx=jnp.asarray([1.0, fx_usd]),
                spot=jnp.asarray(spots),
                eq_atm=jnp.asarray(np.stack([_atm_term(a, s) for a, s in zip(atm, slope, strict=True)])),
                eq_skew=jnp.asarray([e.skew for e in EQUITIES]),
                eq_div=jnp.asarray([e.dividend for e in EQUITIES]),
                swpt_vol=jnp.asarray(np.stack([_swaption_grid(swpt[c]) for c in CURRENCIES])),
            )
        )
    return MarketPath(markets=markets, stress_day=stress_day)
