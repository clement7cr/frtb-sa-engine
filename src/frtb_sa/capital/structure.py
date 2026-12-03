"""Translate a list of risk factors into the matrices used by the capital engine.

For every (risk class, measure) block we build, once:

* the risk weight of each factor (delta / vega);
* a one-hot matrix B (factors x buckets);
* the intra-bucket correlation matrix rho (zero across buckets, one on the diagonal);
* the inter-bucket correlation matrix gamma (zero on the diagonal);

for each of the three correlation scenarios of MAR21.6. Curvature correlations are the
squares of the delta correlations (MAR21.100-21.101), and the scenario is applied to the
squared value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..regulation.params import (
    EQ_OTHER_SECTOR_BUCKET,
    EQ_SPOT_RW,
    FX_GAMMA,
    GIRR_GAMMA,
    GIRR_TENORS,
    LIQUIDITY_HORIZON,
    SCENARIOS,
    RegulatoryConfig,
    eq_delta_rho,
    eq_gamma,
    eq_vega_rho,
    eq_vega_rw,
    girr_delta_rho,
    girr_vega_rho,
    scenario_correlation,
    vega_rw,
)
from ..regulation.risk_factors import FactorKey


@dataclass
class Block:
    """One (risk class, measure) aggregation block."""

    name: str  # e.g. "GIRR_DELTA"
    measure: str  # delta | vega | curvature
    factors: list[FactorKey]  # delta/vega: one per factor; curvature: one per factor (UP/DOWN slots below)
    slots: np.ndarray  # delta/vega: (n_f,) index in input vector; curvature: (n_f, 2) [up, down]
    rw: np.ndarray  # (n_f,) risk weights (ones for curvature)
    buckets: list[str]
    onehot: np.ndarray  # (n_f, n_b)
    abs_sum_bucket: np.ndarray  # (n_b,) bool, equity bucket 11 treatment
    rho: dict[str, np.ndarray]  # scenario -> (n_f, n_f)
    gamma: dict[str, np.ndarray]  # scenario -> (n_b, n_b)


def _years(label: str) -> float:
    return float(label)


def _factor_rw(f: FactorKey, reg: RegulatoryConfig) -> float:
    if f.risk_type == "GIRR_DELTA":
        rws = reg.girr_delta_rw(f.bucket)
        return rws[list(GIRR_TENORS).index(_years(f.label1))]
    if f.risk_type == "GIRR_VEGA":
        return vega_rw(LIQUIDITY_HORIZON["GIRR"])
    if f.risk_type == "EQ_DELTA":
        return EQ_SPOT_RW[int(f.bucket)]
    if f.risk_type == "EQ_VEGA":
        return eq_vega_rw(int(f.bucket))
    if f.risk_type == "FX_DELTA":
        return reg.fx_rw(f.qualifier)
    return 1.0  # curvature: risk weight is already inside the CVR


def _base_rho(fk: FactorKey, fl: FactorKey) -> float:
    """Medium-scenario correlation between two factors of the same bucket."""
    t = fk.risk_type
    if t == "GIRR_DELTA":
        return girr_delta_rho(_years(fk.label1), _years(fl.label1))
    if t == "GIRR_VEGA":
        return girr_vega_rho(_years(fk.label1), _years(fk.label2), _years(fl.label1), _years(fl.label2))
    if t == "EQ_DELTA":
        return eq_delta_rho(int(fk.bucket), fk.qualifier, fl.qualifier)
    if t == "EQ_VEGA":
        return eq_vega_rho(int(fk.bucket), fk.qualifier, _years(fk.label1), fl.qualifier, _years(fl.label1))
    if t == "EQ_CURV":
        return eq_delta_rho(int(fk.bucket), fk.qualifier, fl.qualifier) ** 2
    if t in ("GIRR_CURV", "FX_DELTA"):
        return 1.0  # a single factor per bucket
    raise ValueError(t)


def _base_gamma(risk_type: str, b: str, c: str) -> float:
    cls = risk_type.split("_")[0]
    curv = risk_type.endswith("CURV")
    if cls == "GIRR":
        g = GIRR_GAMMA
    elif cls == "FX":
        g = FX_GAMMA
    else:
        g = eq_gamma(int(b), int(c))
    return g * g if curv else g


def build_block(name: str, factors: list[FactorKey], slots: np.ndarray, reg: RegulatoryConfig) -> Block:
    buckets = sorted({f.bucket for f in factors}, key=lambda s: (len(s), s))
    b_index = {b: i for i, b in enumerate(buckets)}
    n_f, n_b = len(factors), len(buckets)
    onehot = np.zeros((n_f, n_b))
    for k, f in enumerate(factors):
        onehot[k, b_index[f.bucket]] = 1.0
    base_rho = np.eye(n_f)
    for k in range(n_f):
        for l in range(k + 1, n_f):
            if factors[k].bucket == factors[l].bucket:
                base_rho[k, l] = base_rho[l, k] = _base_rho(factors[k], factors[l])
    base_gamma = np.zeros((n_b, n_b))
    for i in range(n_b):
        for j in range(n_b):
            if i != j:
                base_gamma[i, j] = _base_gamma(name, buckets[i], buckets[j])
    rho, gamma = {}, {}
    vec = np.vectorize(scenario_correlation, excluded={"scenario"})
    for s in SCENARIOS:
        r = vec(base_rho, scenario=s)
        np.fill_diagonal(r, 1.0)
        rho[s] = np.where(onehot @ onehot.T > 0, r, 0.0)  # zero across buckets
        g = vec(base_gamma, scenario=s) if n_b > 1 else base_gamma.copy()
        np.fill_diagonal(g, 0.0)
        gamma[s] = g
    abs_sum = np.array(
        [name.startswith("EQ_") and b.isdigit() and int(b) == EQ_OTHER_SECTOR_BUCKET for b in buckets], dtype=bool
    )
    measure = "curvature" if name.endswith("CURV") else ("vega" if name.endswith("VEGA") else "delta")
    return Block(
        name=name,
        measure=measure,
        factors=factors,
        slots=slots,
        rw=np.array([_factor_rw(f, reg) for f in factors]),
        buckets=buckets,
        onehot=onehot,
        abs_sum_bucket=abs_sum,
        rho=rho,
        gamma=gamma,
    )


@dataclass
class Universe:
    """All risk factors of a portfolio and their position in the input vector x."""

    slot_keys: list[FactorKey]  # one entry per element of x (curvature: label1 = UP / DOWN)
    blocks: list[Block]

    @property
    def n_slots(self) -> int:
        return len(self.slot_keys)

    def index(self) -> dict[FactorKey, int]:
        return {k: i for i, k in enumerate(self.slot_keys)}


def build_universe(keys: list[FactorKey], reg: RegulatoryConfig | None = None) -> Universe:
    reg = reg or RegulatoryConfig()
    slot_keys = sorted(set(keys))
    idx = {k: i for i, k in enumerate(slot_keys)}
    blocks = []
    for rt in sorted({k.risk_type for k in slot_keys}):
        ks = [k for k in slot_keys if k.risk_type == rt]
        if rt == "EQ_CURV" and any(k.bucket == "11" for k in ks):
            raise NotImplementedError("equity curvature in the 'other sector' bucket 11 is not supported")
        if rt.endswith("CURV"):
            # one factor per (bucket, qualifier); two slots: UP and DOWN
            factors = sorted({FactorKey(rt, k.bucket, k.qualifier) for k in ks})
            slots = np.array(
                [
                    [idx.get(FactorKey(rt, f.bucket, f.qualifier, "UP"), -1), idx.get(FactorKey(rt, f.bucket, f.qualifier, "DOWN"), -1)]
                    for f in factors
                ]
            )
            if (slots < 0).any():
                raise ValueError(f"{rt}: every curvature factor needs both UP and DOWN")
        else:
            factors = ks
            slots = np.array([idx[k] for k in ks])
        blocks.append(build_block(rt, factors, slots, reg))
    return Universe(slot_keys=slot_keys, blocks=blocks)
