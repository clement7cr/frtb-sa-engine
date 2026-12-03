"""Euler (marginal-contribution) allocation of the SBM capital.

The capital C is positively homogeneous of degree 1 in the sensitivities:
C(lambda x) = lambda C(x) for lambda > 0 (risk weights are linear, every aggregation is
a square root of a quadratic form, max(), min() and psi() are scale-invariant). Euler's
theorem for homogeneous functions then gives an *exact* additive decomposition:

    C(x) = sum_j x_j dC/dx_j

Because every trade's sensitivities are linear in its quantity (x = sum_i q_i s_i), the
same identity holds per trade: C = sum_i q_i dC/dq_i = sum_i (x_i . grad C).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..capital.engine import CapitalEngine


def factor_contributions(engine: CapitalEngine, x: np.ndarray) -> pd.Series:
    """Contribution of every input slot (risk factor / curvature side)."""
    grad = np.asarray(engine.grad(x))
    names = [f"{k.risk_type}|{k.bucket}|{k.qualifier}|{k.label1}|{k.label2}" for k in engine.universe.slot_keys]
    return pd.Series(grad * x, index=names)


def trade_contributions(engine: CapitalEngine, trade_x: np.ndarray, trade_ids: list[str]) -> pd.Series:
    """Contribution of every trade: X_i . grad C(sum_i X_i)."""
    grad = np.asarray(engine.grad(trade_x.sum(axis=0)))
    return pd.Series(trade_x @ grad, index=trade_ids)


def by_risk_type(engine: CapitalEngine, x: np.ndarray) -> pd.Series:
    grad = np.asarray(engine.grad(x))
    types = [k.risk_type for k in engine.universe.slot_keys]
    return pd.Series(grad * x).groupby(np.array(types)).sum()


def by_bucket(engine: CapitalEngine, x: np.ndarray) -> pd.Series:
    grad = np.asarray(engine.grad(x))
    keys = [f"{k.risk_type} / {k.bucket}" for k in engine.universe.slot_keys]
    return pd.Series(grad * x).groupby(np.array(keys)).sum()
