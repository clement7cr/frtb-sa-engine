"""Capital-optimal hedging by gradient descent through the capital formula.

Given candidate hedge instruments with per-unit sensitivity vectors H (n_hedges x n_slots),
choose amounts h to minimise the annual economic cost

    f(h) = hurdle * C(x + H^T h)  +  sum_j cost_j |h_j|

i.e. the cost of holding the regulatory capital for one year (hurdle rate, e.g. 10%) plus
the one-off transaction cost of the hedges (bid-ask). C is the SBM capital, differentiable
almost everywhere, so f is minimised with Adam on jax.grad(f). |h| is smoothed as
sqrt(h^2 + eps^2) near zero.

The result is compared with the textbook hedge: neutralise each equity's cash delta with
forwards and each currency's parallel DV01 with a 10Y swap.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..capital.engine import CapitalEngine


@dataclass
class HedgeResult:
    amounts: np.ndarray
    capital_before: float
    capital_after: float
    transaction_cost: float
    history: np.ndarray  # objective per iteration


def optimise_hedges(
    engine: CapitalEngine,
    x: np.ndarray,
    hedge_sens: np.ndarray,
    unit_cost: np.ndarray,
    hurdle: float = 0.10,
    steps: int = 3000,
    lr: float = 0.05,
    scale: np.ndarray | None = None,
    smooth: float = 1e-3,
) -> HedgeResult:
    """Adam on the scaled amounts u = h / scale (keeps every variable of order one)."""
    scale = np.ones(hedge_sens.shape[0]) if scale is None else scale
    hs = jnp.asarray(hedge_sens * scale[:, None])  # sensitivities per unit of u
    cost = jnp.asarray(unit_cost * scale)
    x0 = jnp.asarray(x)
    norm = float(engine.capital(x0)) * hurdle  # objective scaled to ~1

    def objective(u: jnp.ndarray) -> jnp.ndarray:
        cap = engine._capital(x0 + u @ hs)
        tc = jnp.sum(cost * jnp.sqrt(u**2 + smooth**2))
        return (hurdle * cap + tc) / norm

    value_and_grad = jax.jit(jax.value_and_grad(objective))
    u = jnp.zeros(hs.shape[0])
    m = jnp.zeros_like(u)
    v = jnp.zeros_like(u)
    b1, b2, eps = 0.9, 0.999, 1e-8
    hist = []
    best_u, best_f = u, np.inf
    for t in range(1, steps + 1):
        f, g = value_and_grad(u)
        hist.append(float(f))
        if float(f) < best_f:
            best_f, best_u = float(f), u
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g**2
        step = lr * (m / (1 - b1**t)) / (jnp.sqrt(v / (1 - b2**t)) + eps)
        u = u - step * (0.999 ** (t / 10))  # mild learning-rate decay
    h = np.asarray(best_u) * scale
    x_new = x + h @ hedge_sens
    return HedgeResult(
        amounts=h,
        capital_before=float(engine.capital(x)),
        capital_after=float(engine.capital(x_new)),
        transaction_cost=float(np.sum(unit_cost * np.abs(h))),
        history=np.array(hist),
    )


def naive_hedges(x: np.ndarray, hedge_sens: np.ndarray, targets: list[tuple[int, np.ndarray]]) -> np.ndarray:
    """Textbook hedge: for each (hedge index, mask of slots), cancel the summed exposure.

    Each mask selects the slots a hedge is meant to neutralise (an equity's delta, a
    currency's GIRR deltas); the amount sets their sum to zero.
    """
    h = np.zeros(hedge_sens.shape[0])
    x = x.copy()
    for j, mask in targets:  # sequential: a forward also adds EUR rate delta, hedged afterwards
        exposure = x[mask].sum()
        unit = hedge_sens[j, mask].sum()
        if abs(unit) > 0:
            h[j] = -exposure / unit
            x = x + h[j] * hedge_sens[j]
    return h
