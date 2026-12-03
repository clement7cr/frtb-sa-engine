"""Regulatory parameters against values stated in MAR21."""

from __future__ import annotations

import math

import pytest

from frtb_sa.regulation.params import (
    EQ_SPOT_RW,
    RegulatoryConfig,
    eq_gamma,
    eq_vega_rw,
    girr_delta_rho,
    girr_vega_rho,
    scenario_correlation,
    vega_rw,
)


def test_girr_risk_weights_and_sqrt2_reduction():
    reg = RegulatoryConfig()
    assert reg.girr_delta_rw("EUR")[0] == pytest.approx(0.017 / math.sqrt(2))
    assert reg.girr_delta_rw("BRL")[0] == pytest.approx(0.017)  # not a specified currency
    assert RegulatoryConfig(girr_sqrt2_reduction=False).girr_delta_rw("EUR")[5] == pytest.approx(0.011)
    assert reg.girr_curvature_rw("EUR") == pytest.approx(0.017)  # conservative reading of MAR21.99


def test_girr_tenor_correlation():
    # rho = max(exp(-3% |Tk - Tl| / min), 40%)
    assert girr_delta_rho(5.0, 10.0) == pytest.approx(math.exp(-0.03))
    assert girr_delta_rho(0.25, 30.0) == pytest.approx(0.40)  # floored
    assert girr_delta_rho(2.0, 2.0) == 1.0


def test_vega_parameters():
    assert vega_rw(60) == pytest.approx(1.0)  # GIRR: 55% sqrt(6) capped at 100%
    assert vega_rw(20) == pytest.approx(0.7778, abs=1e-4)  # equity large cap / indices
    assert eq_vega_rw(12) == pytest.approx(0.7778, abs=1e-4)
    assert eq_vega_rw(10) == pytest.approx(1.0)  # small cap: LH 60 days
    assert girr_vega_rho(1.0, 5.0, 3.0, 5.0) == pytest.approx(math.exp(-0.01 * 2.0))


def test_equity_parameters():
    assert EQ_SPOT_RW[12] == 0.15 and EQ_SPOT_RW[8] == 0.50 and EQ_SPOT_RW[11] == 0.70
    assert eq_gamma(5, 8) == 0.15
    assert eq_gamma(8, 12) == 0.45
    assert eq_gamma(12, 13) == 0.75
    assert eq_gamma(11, 12) == 0.0


def test_fx_risk_weight():
    assert RegulatoryConfig().fx_rw("USD") == pytest.approx(0.15 / math.sqrt(2))
    assert RegulatoryConfig(fx_sqrt2_reduction=False).fx_rw("USD") == pytest.approx(0.15)


@pytest.mark.parametrize(
    "rho, low, high",
    [(0.5, 0.375, 0.625), (0.9, 0.8, 1.0), (0.2, 0.15, 0.25), (1.0, 1.0, 1.0)],
)
def test_correlation_scenarios(rho, low, high):
    # low = max(2 rho - 1, 0.75 rho); high = min(1.25 rho, 1)
    assert scenario_correlation(rho, "low") == pytest.approx(low)
    assert scenario_correlation(rho, "high") == pytest.approx(high)
    assert scenario_correlation(rho, "medium") == rho
