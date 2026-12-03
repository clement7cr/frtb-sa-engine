"""Independent, deliberately naive NumPy implementation of the SBM capital.

It works directly on the net sensitivity table with explicit loops, re-derives every
risk weight and correlation from the scalar functions of :mod:`frtb_sa.regulation.params`,
and shares no code with the vectorised JAX engine. The test suite checks that both
implementations agree on random portfolios: two independent implementations of a
regulatory formula agreeing is the standard way to validate a capital calculator.
"""

from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

from ..regulation.params import (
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


def _rw(rt: str, bucket: str, qual: str, l1: str, reg: RegulatoryConfig) -> float:
    if rt == "GIRR_DELTA":
        return reg.girr_delta_rw(bucket)[GIRR_TENORS.index(float(l1))]
    if rt == "GIRR_VEGA":
        return vega_rw(LIQUIDITY_HORIZON["GIRR"])
    if rt == "EQ_DELTA":
        return EQ_SPOT_RW[int(bucket)]
    if rt == "EQ_VEGA":
        return eq_vega_rw(int(bucket))
    if rt == "FX_DELTA":
        return reg.fx_rw(qual)
    raise ValueError(rt)


def _rho(rt: str, bucket: str, a: tuple, b: tuple) -> float:
    (qa, l1a, l2a), (qb, l1b, l2b) = a, b
    if a == b:
        return 1.0
    if rt == "GIRR_DELTA":
        return girr_delta_rho(float(l1a), float(l1b))
    if rt == "GIRR_VEGA":
        return girr_vega_rho(float(l1a), float(l2a), float(l1b), float(l2b))
    if rt == "EQ_DELTA":
        return eq_delta_rho(int(bucket), qa, qb)
    if rt == "EQ_VEGA":
        return eq_vega_rho(int(bucket), qa, float(l1a), qb, float(l1b))
    if rt == "EQ_CURV":
        return eq_delta_rho(int(bucket), qa, qb) ** 2
    return 1.0


def _gamma(rt: str, b: str, c: str) -> float:
    if rt.startswith("GIRR"):
        g = GIRR_GAMMA
    elif rt.startswith("FX"):
        g = FX_GAMMA
    else:
        g = eq_gamma(int(b), int(c))
    return g * g if rt.endswith("CURV") else g


def _delta_vega(rt: str, rows: pd.DataFrame, scen: str, reg: RegulatoryConfig) -> float:
    ws: dict[str, dict[tuple, float]] = defaultdict(dict)
    for r in rows.itertuples():
        key = (r.Qualifier, r.Label1, r.Label2)
        ws[r.Bucket][key] = ws[r.Bucket].get(key, 0.0) + _rw(rt, r.Bucket, r.Qualifier, r.Label1, reg) * r.Amount
    kb, sb = {}, {}
    for b, d in ws.items():
        keys = list(d)
        if rt.startswith("EQ") and int(b) == 11:
            kb[b] = sum(abs(v) for v in d.values())
        else:
            tot = 0.0
            for k in keys:
                for l in keys:
                    rho = 1.0 if k == l else scenario_correlation(_rho(rt, b, k, l), scen)
                    tot += rho * d[k] * d[l]
            kb[b] = math.sqrt(max(tot, 0.0))
        sb[b] = sum(d.values())

    def total(s: dict[str, float]) -> float:
        t = sum(v * v for v in kb.values())
        for b in kb:
            for c in kb:
                if b != c:
                    t += scenario_correlation(_gamma(rt, b, c), scen) * s[b] * s[c]
        return t

    t = total(sb)
    if t < 0:
        t = total({b: max(min(sb[b], kb[b]), -kb[b]) for b in kb})
    return math.sqrt(max(t, 0.0))


def _curvature(rt: str, rows: pd.DataFrame, scen: str) -> float:
    cvr: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: {"UP": {}, "DOWN": {}})
    for r in rows.itertuples():
        side = cvr[r.Bucket][r.Label1]
        side[r.Qualifier] = side.get(r.Qualifier, 0.0) + r.Amount
    psi = lambda x, y: 0.0 if (x < 0 and y < 0) else 1.0  # noqa: E731
    kb, sb = {}, {}
    for b, sides in cvr.items():
        res = {}
        for side in ("UP", "DOWN"):
            d = sides[side]
            t = 0.0
            for k in d:
                t += max(d[k], 0.0) ** 2
                for l in d:
                    if k != l:
                        rho = scenario_correlation(_rho(rt, b, (k, "", ""), (l, "", "")), scen)
                        t += rho * d[k] * d[l] * psi(d[k], d[l])
            res[side] = (math.sqrt(max(t, 0.0)), sum(d.values()))
        (k_up, s_up), (k_dn, s_dn) = res["UP"], res["DOWN"]
        up = k_up > k_dn or (k_up == k_dn and s_up > s_dn)
        kb[b], sb[b] = (k_up, s_up) if up else (k_dn, s_dn)
    t = sum(v * v for v in kb.values())
    for b in kb:
        for c in kb:
            if b != c:
                t += scenario_correlation(_gamma(rt, b, c), scen) * sb[b] * sb[c] * psi(sb[b], sb[c])
    return math.sqrt(max(t, 0.0))


def reference_capital(sens: pd.DataFrame, reg: RegulatoryConfig | None = None) -> dict:
    """Capital from a (trade-level or net) sensitivity table. Returns totals per scenario."""
    reg = reg or RegulatoryConfig()
    totals = {}
    charges = {}
    for scen in SCENARIOS:
        charges[scen] = {}
        for rt, rows in sens.groupby("RiskType"):
            if rt.endswith("CURV"):
                charges[scen][rt] = _curvature(rt, rows, scen)
            else:
                charges[scen][rt] = _delta_vega(rt, rows, scen, reg)
        totals[scen] = sum(charges[scen].values())
    binding = max(totals, key=totals.get)
    return {"charges": charges, "totals": totals, "capital": totals[binding], "binding_scenario": binding}
