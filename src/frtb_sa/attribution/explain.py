"""Explaining a day-over-day change in capital with integrated gradients.

For two input vectors a (yesterday) and b (today), the fundamental theorem of calculus
along the straight path x(alpha) = a + alpha (b - a) gives

    C(b) - C(a) = sum_j (b_j - a_j) * integral_0^1 dC/dx_j (x(alpha)) d alpha

so each risk factor (or each trade) receives an attribution and the attributions add up
to the change. This is the Aumann-Shapley cost allocation, known in machine learning as
*integrated gradients*.

Caveat, and a genuine property of the regulation: the SBM capital is *not* continuous.
In the curvature charge, each bucket keeps the sum of CVR of the scenario (up or down)
with the larger K_b; when the two K_b cross, S_b jumps from sum(CVR+) to sum(CVR-) and,
through the cross-bucket term, so does the capital. A jump has no gradient, so no
gradient-based method can assign it to a risk factor. We report it separately as the
"formula jump" residual = (C(b) - C(a)) - sum(attributions).

The daily change is first split, as a desk would, into

    position effect = C(book_t, market_{t-1}) - C(book_{t-1}, market_{t-1})   (new / closed trades)
    market effect   = C(book_t, market_t)     - C(book_t, market_{t-1})       (market moves)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..capital.engine import CapitalEngine


def integrated_gradients(engine: CapitalEngine, a: np.ndarray, b: np.ndarray, n_steps: int = 1024) -> tuple[np.ndarray, float]:
    """Attribution per slot, and the signed residual (C(b) - C(a)) - sum(attr)."""
    alphas = (np.arange(n_steps) + 0.5) / n_steps  # midpoint rule
    path = a[None, :] + alphas[:, None] * (b - a)[None, :]
    grads = np.asarray(engine.batch_grad(path))
    attr = (b - a) * grads.mean(axis=0)
    delta = float(engine.capital(b) - engine.capital(a))
    return attr, delta - float(attr.sum())


@dataclass
class DailyExplain:
    capital_before: float
    capital_after: float
    position_effect: float
    market_effect: float
    by_risk_type: pd.DataFrame  # rows risk type, cols position / market
    by_trade: pd.Series  # position-effect attribution per trade (new / closed trades)
    formula_jump: float  # part of the change caused by discontinuities of the regulatory formula


def explain_day(
    engine: CapitalEngine,
    x_prev: np.ndarray,
    x_mid: np.ndarray,
    x_now: np.ndarray,
    trade_x_mid: np.ndarray,
    trade_x_prev: np.ndarray,
    trade_ids_mid: list[str],
    trade_ids_prev: list[str],
) -> DailyExplain:
    """x_prev: old book / old market; x_mid: new book / old market; x_now: new book / new market."""
    attr_pos, jump_pos = integrated_gradients(engine, x_prev, x_mid)
    attr_mkt, jump_mkt = integrated_gradients(engine, x_mid, x_now)
    types = np.array([k.risk_type for k in engine.universe.slot_keys])
    by_type = pd.DataFrame(
        {"position": pd.Series(attr_pos).groupby(types).sum(), "market": pd.Series(attr_mkt).groupby(types).sum()}
    )
    # trade-level split of the position effect: the path from x_prev to x_mid only moves
    # the sensitivities of trades that were added or removed
    path_grad = attr_pos / np.where(np.abs(x_mid - x_prev) > 0, x_mid - x_prev, 1.0)
    prev = dict(zip(trade_ids_prev, trade_x_prev, strict=True))
    by_trade = {}
    for tid, row in zip(trade_ids_mid, trade_x_mid, strict=True):
        d = row - prev.pop(tid, np.zeros_like(row))
        if np.any(d):
            by_trade[tid] = float(d @ path_grad)
    for tid, row in prev.items():  # closed trades
        by_trade[tid] = float(-row @ path_grad)
    c_prev, c_mid, c_now = (float(engine.capital(v)) for v in (x_prev, x_mid, x_now))
    return DailyExplain(
        capital_before=c_prev,
        capital_after=c_now,
        position_effect=c_mid - c_prev,
        market_effect=c_now - c_mid,
        by_risk_type=by_type,
        by_trade=pd.Series(by_trade, dtype=float).sort_values(key=np.abs, ascending=False),
        formula_jump=jump_pos + jump_mkt,
    )
