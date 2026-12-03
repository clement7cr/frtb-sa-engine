"""End-to-end smoke test on a short horizon."""

from __future__ import annotations

import pytest

from frtb_sa.pipeline import RunConfig, run


@pytest.fixture(scope="module")
def result():
    return run(RunConfig(seed=3, n_days=6, big_trade_day=4, optimiser_steps=200))


def test_daily_capital_is_explained(result):
    d = result.daily.dropna()
    change = result.daily["capital"].diff().dropna()
    assert (d["position_effect"] + d["market_effect"]).to_numpy() == pytest.approx(change.to_numpy(), rel=1e-9)
    for ex in result.explains.values():
        total = ex.by_risk_type.to_numpy().sum() + ex.formula_jump
        assert total == pytest.approx(ex.capital_after - ex.capital_before, rel=1e-9, abs=1e-3)


def test_euler_and_big_trade(result):
    assert result.euler_trades.sum() == pytest.approx(result.final_breakdown["capital"], rel=1e-9)
    ex = result.explains[result.config.big_trade_day]
    assert result.big_trade_id in ex.by_trade.index
    assert ex.by_trade[result.big_trade_id] > 0  # selling puts consumes capital


def test_hedging_reduces_capital(result):
    hr = result.hedge_result
    assert hr.capital_after < hr.capital_before
