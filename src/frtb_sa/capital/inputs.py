"""From a sensitivity table to the dense inputs of the capital engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..regulation.params import RegulatoryConfig
from ..regulation.risk_factors import FactorKey, key_of, validate_sensitivities
from .structure import Universe, build_universe


def keys_of(sens: pd.DataFrame) -> list[FactorKey]:
    return [key_of(r) for _, r in sens.iterrows()]


def universe_from(sens: pd.DataFrame, reg: RegulatoryConfig | None = None) -> Universe:
    return build_universe(keys_of(validate_sensitivities(sens)), reg)


def net_vector(sens: pd.DataFrame, universe: Universe) -> np.ndarray:
    """Net sensitivity per slot (sensitivities to the same factor are netted, MAR21.4(1))."""
    idx = universe.index()
    x = np.zeros(universe.n_slots)
    for key, amount in zip(keys_of(sens), sens["Amount"].to_numpy(), strict=True):
        x[idx[key]] += amount
    return x


def trade_matrix(sens: pd.DataFrame, universe: Universe) -> tuple[np.ndarray, list[str]]:
    """X[i, slot] = sensitivity of trade i; the portfolio input is X.sum(axis=0)."""
    idx = universe.index()
    trades = list(dict.fromkeys(sens["TradeID"]))
    t_idx = {t: i for i, t in enumerate(trades)}
    x = np.zeros((len(trades), universe.n_slots))
    for key, tid, amount in zip(keys_of(sens), sens["TradeID"], sens["Amount"].to_numpy(), strict=True):
        x[t_idx[tid], idx[key]] += amount
    return x, trades
