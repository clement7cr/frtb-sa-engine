"""Differentiable FRTB-SA sensitivities-based capital (MAR21.4 - MAR21.7), in JAX.

Delta and vega (MAR21.4), for each bucket b:

    WS_k = RW_k * s_k
    K_b  = sqrt( max(0, sum_k WS_k^2 + sum_{k != l} rho_kl WS_k WS_l) )
    S_b  = sum_k WS_k
    charge = sqrt( sum_b K_b^2 + sum_{b != c} gamma_bc S_b S_c )
    if the term under the root is negative: S_b <- max(min(S_b, K_b), -K_b)   (alternative)

Curvature (MAR21.5), CVR given per factor for the up and down shocks:

    K_b^+/- = sqrt( max(0, sum_k max(CVR_k,0)^2 + sum_{k != l} rho_kl CVR_k CVR_l psi(CVR_k, CVR_l)) )
    K_b = max(K_b^+, K_b^-), S_b = sum_k CVR_k of the selected side
    charge = sqrt( max(0, sum_b K_b^2 + sum_{b != c} gamma_bc S_b S_c psi(S_b, S_c)) )
    psi(x, y) = 0 if x < 0 and y < 0, else 1

Total (MAR21.7): for each correlation scenario, sum all charges of all risk classes; the
capital requirement is the largest of the three scenario totals.

Everything is written with jax.numpy, so ``jax.grad`` of the capital with respect to the
input sensitivities gives the marginal capital of each risk factor (and of each trade).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..regulation.params import SCENARIOS
from .structure import Block, Universe

jax.config.update("jax_enable_x64", True)


def _safe_sqrt(x: jnp.ndarray) -> jnp.ndarray:
    """sqrt(max(x, 0)) with a zero (not NaN) gradient at and below zero."""
    pos = x > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


def _psi(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    return 1.0 - ((a < 0) & (b < 0)).astype(a.dtype)


def _delta_vega_charge(x: jnp.ndarray, blk: dict, scenario: str) -> tuple[jnp.ndarray, jnp.ndarray]:
    ws = blk["rw"] * x[blk["slots"]]
    rho, gamma, onehot = blk["rho"][scenario], blk["gamma"][scenario], blk["onehot"]
    kb2 = jnp.einsum("kb,kl,lb->b", onehot, rho * jnp.outer(ws, ws), onehot)
    kb = _safe_sqrt(kb2)
    kb = jnp.where(blk["abs_sum"], onehot.T @ jnp.abs(ws), kb)  # equity "other sector" bucket
    sb = onehot.T @ ws
    total = jnp.sum(kb**2) + sb @ gamma @ sb
    sb_alt = jnp.clip(sb, -kb, kb)
    total_alt = jnp.sum(kb**2) + sb_alt @ gamma @ sb_alt
    total = jnp.where(total >= 0, total, total_alt)
    return _safe_sqrt(total), kb


def _curvature_charge(x: jnp.ndarray, blk: dict, scenario: str) -> tuple[jnp.ndarray, jnp.ndarray]:
    up, dn = x[blk["slots"][:, 0]], x[blk["slots"][:, 1]]
    rho, gamma, onehot = blk["rho"][scenario], blk["gamma"][scenario], blk["onehot"]

    def side(c: jnp.ndarray) -> jnp.ndarray:
        # diagonal of (rho * c c^T * psi) is max(c, 0)^2 because psi(c, c) = 0 when c < 0
        m = rho * jnp.outer(c, c) * _psi(c[:, None], c[None, :])
        return _safe_sqrt(jnp.einsum("kb,kl,lb->b", onehot, m, onehot))

    k_up, k_dn = side(up), side(dn)
    s_up, s_dn = onehot.T @ up, onehot.T @ dn
    choose_up = (k_up > k_dn) | ((k_up == k_dn) & (s_up > s_dn))
    kb = jnp.where(choose_up, k_up, k_dn)
    sb = jnp.where(choose_up, s_up, s_dn)
    total = jnp.sum(kb**2) + jnp.sum(gamma * jnp.outer(sb, sb) * _psi(sb[:, None], sb[None, :]))
    return _safe_sqrt(total), kb


def _block_arrays(blk: Block) -> dict:
    return {
        "slots": jnp.asarray(blk.slots),
        "rw": jnp.asarray(blk.rw),
        "onehot": jnp.asarray(blk.onehot),
        "abs_sum": jnp.asarray(blk.abs_sum_bucket),
        "rho": {s: jnp.asarray(blk.rho[s]) for s in SCENARIOS},
        "gamma": {s: jnp.asarray(blk.gamma[s]) for s in SCENARIOS},
        "measure": blk.measure,
    }


@dataclass
class CapitalEngine:
    """Compiled capital function for a fixed universe of risk factors."""

    universe: Universe

    def __post_init__(self) -> None:
        self._blocks = [(b.name, _block_arrays(b)) for b in self.universe.blocks]
        self.capital: Callable[[jnp.ndarray], jnp.ndarray] = jax.jit(self._capital)
        self.breakdown_fn = jax.jit(self._breakdown)
        self.grad: Callable[[jnp.ndarray], jnp.ndarray] = jax.jit(jax.grad(self._capital))
        self.batch_capital = jax.jit(jax.vmap(self._capital))
        self.batch_grad = jax.jit(jax.vmap(jax.grad(self._capital)))

    # ----- core ------------------------------------------------------------------------
    def _charges(self, x: jnp.ndarray, scenario: str) -> dict[str, jnp.ndarray]:
        out = {}
        for name, blk in self._blocks:
            fn = _curvature_charge if blk["measure"] == "curvature" else _delta_vega_charge
            out[name] = fn(x, blk, scenario)[0]
        return out

    def _scenario_totals(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.stack([sum(self._charges(x, s).values()) for s in SCENARIOS])

    def _capital(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.max(self._scenario_totals(x))

    def _breakdown(self, x: jnp.ndarray) -> dict:
        return {s: self._charges(x, s) for s in SCENARIOS}

    # ----- convenience -----------------------------------------------------------------
    def breakdown(self, x: np.ndarray) -> dict:
        """Charges per scenario and block, plus the binding scenario."""
        raw = self.breakdown_fn(jnp.asarray(x))
        table = {s: {k: float(v) for k, v in raw[s].items()} for s in SCENARIOS}
        totals = {s: sum(table[s].values()) for s in SCENARIOS}
        binding = max(totals, key=totals.get)
        return {"by_scenario": table, "totals": totals, "binding_scenario": binding, "capital": totals[binding]}

    def bucket_charges(self, x: np.ndarray, scenario: str) -> dict[str, dict[str, float]]:
        xj = jnp.asarray(x)
        out = {}
        for blk, (name, arr) in zip(self.universe.blocks, self._blocks, strict=True):
            fn = _curvature_charge if arr["measure"] == "curvature" else _delta_vega_charge
            kb = np.asarray(fn(xj, arr, scenario)[1])
            out[name] = dict(zip(blk.buckets, kb.tolist(), strict=True))
        return out
