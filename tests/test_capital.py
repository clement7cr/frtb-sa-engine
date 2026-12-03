"""Capital engine: hand-computed cases, regulatory edge cases, properties, cross-check."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from frtb_sa.attribution.euler import trade_contributions
from frtb_sa.capital.engine import CapitalEngine
from frtb_sa.capital.inputs import net_vector, trade_matrix, universe_from
from frtb_sa.capital.reference import reference_capital
from frtb_sa.regulation.risk_factors import validate_sensitivities

COLS = ["TradeID", "RiskType", "Qualifier", "Bucket", "Label1", "Label2", "Amount"]


def _df(rows):
    return validate_sensitivities(pd.DataFrame(rows, columns=COLS))


def _capital(df):
    u = universe_from(df)
    eng = CapitalEngine(u)
    return eng, net_vector(df, u)


def test_equity_delta_by_hand():
    """Worked example of docs/METHODOLOGY_FR.md (medium scenario)."""
    df = _df(
        [
            ("A", "EQ_DELTA", "SX5E", "12", "", "", 3.5e6),
            ("B", "EQ_DELTA", "BANK_A", "8", "", "", 2.0e6),
            ("C", "EQ_DELTA", "BANK_B", "8", "", "", -1.2e6),
        ]
    )
    eng, x = _capital(df)
    ws_idx, ws_a, ws_b = 0.15 * 3.5e6, 0.5 * 2.0e6, 0.5 * -1.2e6
    k8 = math.sqrt(ws_a**2 + ws_b**2 + 2 * 0.25 * ws_a * ws_b)
    k12 = ws_idx
    expected = math.sqrt(k8**2 + k12**2 + 2 * 0.45 * (ws_a + ws_b) * ws_idx)
    assert eng.breakdown(x)["by_scenario"]["medium"]["EQ_DELTA"] == pytest.approx(expected, rel=1e-12)
    assert expected == pytest.approx(1_234_757, abs=1)


def test_alternative_specification_when_sum_is_negative():
    """MAR21.4(5)(b): if the term under the root is negative, S_b = max(min(S_b, K_b), -K_b).

    With MAR21 parameters this branch needs strongly offsetting buckets and weak
    intra-bucket correlation, so it is tested on a synthetic block: two buckets of three
    uncorrelated factors, gamma = 95%.
    """
    import jax.numpy as jnp

    from frtb_sa.capital.engine import _delta_vega_charge

    onehot = np.kron(np.eye(2), np.ones((3, 1)))
    blk = {
        "slots": jnp.arange(6),
        "rw": jnp.ones(6),
        "onehot": jnp.asarray(onehot),
        "abs_sum": jnp.zeros(2, dtype=bool),
        "rho": {"medium": jnp.eye(6)},
        "gamma": {"medium": jnp.asarray([[0.0, 0.95], [0.95, 0.0]])},
    }
    x = jnp.asarray([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    k = math.sqrt(3.0)
    assert 2 * k**2 + 2 * 0.95 * 3.0 * -3.0 < 0  # standard formula would be negative
    expected = math.sqrt(2 * k**2 + 2 * 0.95 * k * -k)  # S_b capped at +/- K_b
    charge, _ = _delta_vega_charge(x, blk, "medium")
    assert float(charge) == pytest.approx(expected, rel=1e-12)


def test_other_sector_bucket_is_simple_sum_of_absolutes():
    df = _df([("A", "EQ_DELTA", "P", "11", "", "", 1e6), ("B", "EQ_DELTA", "Q", "11", "", "", -1e6)])
    eng, x = _capital(df)
    assert eng.capital(x) == pytest.approx(0.70 * 2e6)  # no netting inside bucket 11


def test_curvature_psi_and_side_selection():
    # both CVR negative on one side -> psi kills their cross term; long-convexity side gives 0
    df = _df(
        [
            ("A", "EQ_CURV", "P", "8", "UP", "", 3e5),
            ("A", "EQ_CURV", "P", "8", "DOWN", "", -1e5),
            ("B", "EQ_CURV", "Q", "8", "UP", "", 2e5),
            ("B", "EQ_CURV", "Q", "8", "DOWN", "", -4e5),
        ]
    )
    eng, x = _capital(df)
    rho = 0.25**2  # curvature correlation = square of delta correlation
    k_up = math.sqrt(3e5**2 + 2e5**2 + 2 * rho * 3e5 * 2e5)
    k_dn = 0.0  # max(CVR,0)^2 = 0 and psi(-,-) = 0
    assert eng.breakdown(x)["by_scenario"]["medium"]["EQ_CURV"] == pytest.approx(max(k_up, k_dn), rel=1e-12)


def _random_portfolio(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(6):
        tid = f"T{t}"
        for ccy in ("EUR", "USD"):
            for ten in ("0.25", "2", "5", "10", "30"):
                if rng.random() < 0.6:
                    rows.append((tid, "GIRR_DELTA", ccy, ccy, ten, "", rng.normal() * 1e8))
            for om in ("0.5", "3"):
                for um in ("1", "10"):
                    if rng.random() < 0.4:
                        rows.append((tid, "GIRR_VEGA", ccy, ccy, om, um, rng.normal() * 1e6))
            if rng.random() < 0.5:
                rows += [(tid, "GIRR_CURV", ccy, ccy, "UP", "", rng.normal() * 2e5),
                         (tid, "GIRR_CURV", ccy, ccy, "DOWN", "", rng.normal() * 2e5)]
        for name, b in (("SX5E", "12"), ("CAC", "12"), ("BANK_A", "8"), ("BANK_B", "8"), ("OIL", "7"), ("MISC", "11"), ("EMIDX", "13")):
            if rng.random() < 0.6:
                rows.append((tid, "EQ_DELTA", name, b, "", "", rng.normal() * 3e6))
            for om in ("0.5", "1", "5"):
                if rng.random() < 0.3:
                    rows.append((tid, "EQ_VEGA", name, b, om, "", rng.normal() * 1e6))
            if b != "11" and rng.random() < 0.4:
                rows += [(tid, "EQ_CURV", name, b, "UP", "", rng.normal() * 3e5),
                         (tid, "EQ_CURV", name, b, "DOWN", "", rng.normal() * 3e5)]
        if rng.random() < 0.5:
            rows.append((tid, "FX_DELTA", "USD", "USD", "", "", rng.normal() * 2e6))
    return _df(rows)


@pytest.mark.parametrize("seed", range(8))
def test_jax_engine_matches_independent_reference(seed):
    df = _random_portfolio(seed)
    eng, x = _capital(df)
    bd = eng.breakdown(x)
    ref = reference_capital(df)
    for scen in ("low", "medium", "high"):
        for rt, v in ref["charges"][scen].items():
            assert bd["by_scenario"][scen][rt] == pytest.approx(v, rel=1e-10, abs=1e-6)
    assert bd["capital"] == pytest.approx(ref["capital"], rel=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_positive_homogeneity_and_euler(seed):
    df = _random_portfolio(seed)
    eng, x = _capital(df)
    c = float(eng.capital(x))
    assert float(eng.capital(2.5 * x)) == pytest.approx(2.5 * c, rel=1e-12)
    grad = np.asarray(eng.grad(x))
    assert float(grad @ x) == pytest.approx(c, rel=1e-10)  # Euler, factor level
    u = universe_from(df)
    tx, ids = trade_matrix(df, u)
    assert trade_contributions(eng, tx, ids).sum() == pytest.approx(c, rel=1e-10)  # Euler, trade level


def test_sample_file_capital():
    path = Path(__file__).parents[1] / "examples" / "sample_sensitivities.csv"
    df = validate_sensitivities(pd.read_csv(path, dtype={"Bucket": str, "Label1": str, "Label2": str}))
    eng, x = _capital(df)
    assert float(eng.capital(x)) == pytest.approx(reference_capital(df)["capital"], rel=1e-12)
    assert eng.breakdown(x)["binding_scenario"] == "low"


def test_rejects_unknown_risk_type():
    with pytest.raises(ValueError):
        _df([("A", "CSR_DELTA", "X", "1", "", "", 1.0)])
