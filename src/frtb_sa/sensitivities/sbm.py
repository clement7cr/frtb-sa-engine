"""MAR21 sensitivities by adjoint algorithmic differentiation (AAD) with JAX.

One reverse-mode pass of ``jax.grad`` per trade returns the derivative of its value with
respect to *every* market input at once. Because the market is stored on the regulatory
vertices, these derivatives map one-to-one to MAR21 risk factors:

=============  ==============================================================  ===========
Risk type      MAR21 definition                                                 Here
=============  ==============================================================  ===========
GIRR delta     (V(r_t + 1bp) - V(r_t)) / 0.0001                                dV/dr_t
EQ delta       (V(1.01 S) - V(S)) / 0.01                                        S dV/dS
FX delta       (V(1.01 FX) - V(FX)) / 0.01                                      FX dV/dFX
Vega           vega x implied vol of the option                                dV/dsigma_k x sigma_impl
Curvature      CVR+/- = -(V(x +/- RW) - V(x) -/+ RW s_delta)                    full revaluation
=============  ==============================================================  ===========

The regulatory formulas are one-sided finite differences; AAD returns their exact limit
(the difference is a second-order term, e.g. 0.5% x gamma for the equity delta).
Curvature shocks: equity spot shifted by +/- the delta risk weight (relative, MAR21.98),
each currency curve shifted in parallel by +/- 1.7% (MAR21.99). The smile moves with the
spot (sticky moneyness), consistently with the delta.
"""

from __future__ import annotations

from collections import defaultdict
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from ..instruments.pricers import HAS_OPTIONALITY, IMPLIED_VOL, PRICERS
from ..market.market import Market
from ..portfolio.book import CURRENCIES, EQUITIES, Book, Trade
from ..regulation.params import (
    EQ_SPOT_RW,
    GIRR_TENORS,
    GIRR_VEGA_UNDERLYING_MATURITIES,
    VEGA_OPTION_MATURITIES,
    RegulatoryConfig,
)
from ..regulation.risk_factors import COLUMNS

jax.config.update("jax_enable_x64", True)
TINY = 1e-6  # EUR; smaller sensitivities are dropped


def _fmt(x: float) -> str:
    return f"{x:g}"


@cache
def _vmapped(kind: str):
    price = PRICERS[kind]
    value = jax.jit(jax.vmap(price, in_axes=(0, None)))
    grad = jax.jit(jax.vmap(jax.grad(price, argnums=1), in_axes=(0, None)))
    ivol = jax.jit(jax.vmap(IMPLIED_VOL[kind], in_axes=(0, None))) if kind in IMPLIED_VOL else None
    return value, grad, ivol


def _stack(trades: list[Trade]) -> dict[str, jnp.ndarray]:
    keys = trades[0].params.keys()
    out = {}
    for k in keys:
        arr = np.array([t.params[k] for t in trades])
        out[k] = jnp.asarray(arr.astype(np.int32) if k in ("eq", "ccy") else arr.astype(np.float64))
    return out


def _shift_spot(m: Market, eq: int, rel: float) -> Market:
    return m._replace(spot=m.spot.at[eq].multiply(1.0 + rel))


def _shift_curve(m: Market, ccy: int, shift: float) -> Market:
    return m._replace(zero=m.zero.at[ccy].add(shift))


def trade_values(book: Book, m: Market) -> pd.Series:
    out = {}
    by_kind = defaultdict(list)
    for t in book.trades:
        by_kind[t.kind].append(t)
    for kind, trades in by_kind.items():
        value, _, _ = _vmapped(kind)
        vals = np.asarray(value(_stack(trades), m))
        out.update({t.trade_id: float(v) for t, v in zip(trades, vals, strict=True)})
    return pd.Series(out)[book.ids()]


def sensitivities(book: Book, m: Market, reg: RegulatoryConfig | None = None) -> pd.DataFrame:
    """CRIF-style table of MAR21 sensitivities for every trade of the book."""
    reg = reg or RegulatoryConfig()
    rows: list[tuple] = []
    by_kind: dict[str, list[Trade]] = defaultdict(list)
    for t in book.trades:
        by_kind[t.kind].append(t)

    fx = np.asarray(m.fx)
    spot = np.asarray(m.spot)
    for kind, trades in by_kind.items():
        value_fn, grad_fn, ivol_fn = _vmapped(kind)
        params = _stack(trades)
        g = grad_fn(params, m)
        g_zero, g_fx, g_spot = np.asarray(g.zero), np.asarray(g.fx), np.asarray(g.spot)
        g_atm, g_swpt = np.asarray(g.eq_atm), np.asarray(g.swpt_vol)
        ivol = np.asarray(ivol_fn(params, m)) if ivol_fn else None
        base = np.asarray(value_fn(params, m))

        for i, t in enumerate(trades):
            tid = t.trade_id
            for c, ccy in enumerate(CURRENCIES):
                for k, ten in enumerate(GIRR_TENORS):
                    if abs(g_zero[i, c, k]) * 1e-4 > TINY:
                        rows.append((tid, "GIRR_DELTA", ccy, ccy, _fmt(ten), "", g_zero[i, c, k]))
                if ccy != reg.reporting_currency and abs(g_fx[i, c] * fx[c]) > TINY:
                    rows.append((tid, "FX_DELTA", ccy, ccy, "", "", g_fx[i, c] * fx[c]))
            for e, spec in enumerate(EQUITIES):
                if abs(g_spot[i, e] * spot[e]) > TINY:
                    rows.append((tid, "EQ_DELTA", spec.name, str(spec.bucket), "", "", g_spot[i, e] * spot[e]))
                if ivol is not None:
                    for j, mat in enumerate(VEGA_OPTION_MATURITIES):
                        amt = g_atm[i, e, j] * ivol[i]
                        if abs(amt) > TINY:
                            rows.append((tid, "EQ_VEGA", spec.name, str(spec.bucket), _fmt(mat), "", amt))
            if kind == "swaption":
                for c, ccy in enumerate(CURRENCIES):
                    for j, om in enumerate(VEGA_OPTION_MATURITIES):
                        for u, um in enumerate(GIRR_VEGA_UNDERLYING_MATURITIES):
                            amt = g_swpt[i, c, j, u] * ivol[i]
                            if abs(amt) > TINY:
                                rows.append((tid, "GIRR_VEGA", ccy, ccy, _fmt(om), _fmt(um), amt))

        # ---- curvature: instruments with optionality only (banks may opt to include all) --
        if kind in HAS_OPTIONALITY:
            for e, spec in enumerate(EQUITIES):
                uses = [i for i in range(len(trades)) if abs(g_spot[i, e]) > 0]
                if not uses:
                    continue
                rw = EQ_SPOT_RW[spec.bucket]
                up = np.asarray(value_fn(params, _shift_spot(m, e, rw)))
                dn = np.asarray(value_fn(params, _shift_spot(m, e, -rw)))
                for i in uses:
                    s = g_spot[i, e] * spot[e]
                    cvr_up = -(up[i] - base[i] - rw * s)
                    cvr_dn = -(dn[i] - base[i] + rw * s)
                    rows.append((trades[i].trade_id, "EQ_CURV", spec.name, str(spec.bucket), "UP", "", cvr_up))
                    rows.append((trades[i].trade_id, "EQ_CURV", spec.name, str(spec.bucket), "DOWN", "", cvr_dn))
            for c, ccy in enumerate(CURRENCIES):
                uses = [i for i in range(len(trades)) if np.abs(g_zero[i, c]).sum() > 0]
                if not uses:
                    continue
                rw = reg.girr_curvature_rw(ccy)
                up = np.asarray(value_fn(params, _shift_curve(m, c, rw)))
                dn = np.asarray(value_fn(params, _shift_curve(m, c, -rw)))
                for i in uses:
                    s = g_zero[i, c].sum()
                    cvr_up = -(up[i] - base[i] - rw * s)
                    cvr_dn = -(dn[i] - base[i] + rw * s)
                    rows.append((trades[i].trade_id, "GIRR_CURV", ccy, ccy, "UP", "", cvr_up))
                    rows.append((trades[i].trade_id, "GIRR_CURV", ccy, ccy, "DOWN", "", cvr_dn))

    df = pd.DataFrame(rows, columns=COLUMNS)
    df["Amount"] = df["Amount"].astype(float)
    return df
