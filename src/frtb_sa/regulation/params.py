"""Regulatory parameters of the FRTB sensitivities-based method (BCBS MAR21).

Every number below is taken from the Basel Framework, chapter MAR21 (version effective
1 January 2023). Paragraph references are given next to each parameter so they can be
checked against the text. EU CRR3 transposes the same method; local deviations
(if any) should be applied by overriding :class:`RegulatoryConfig`.

Scope implemented: GIRR (delta, vega, curvature), equity (delta, vega, curvature),
FX (delta). Not implemented: CSR, commodity, inflation / cross-currency basis curves,
equity repo, FX vega / curvature, DRC and RRAO (see README).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# --------------------------------------------------------------------------------------
# GIRR - general interest rate risk
# --------------------------------------------------------------------------------------
# MAR21.8: delta risk factors along these tenors (years)
GIRR_TENORS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 30.0)
# MAR21.42, Table 1
GIRR_DELTA_RW: tuple[float, ...] = (0.017, 0.017, 0.016, 0.013, 0.012, 0.011, 0.011, 0.011, 0.011, 0.011)
# MAR21.44: risk weights may be divided by sqrt(2) for these currencies (+ domestic currency)
GIRR_SPECIFIED_CURRENCIES = frozenset({"EUR", "USD", "GBP", "AUD", "JPY", "SEK", "CAD"})
GIRR_THETA = 0.03  # MAR21.46 (Table 2 footnote): rho = max(exp(-theta |Tk-Tl| / min(Tk,Tl)), 40%)
GIRR_RHO_FLOOR = 0.40
GIRR_GAMMA = 0.50  # MAR21.50: across currencies

# --------------------------------------------------------------------------------------
# Equity
# --------------------------------------------------------------------------------------
# MAR21.72-21.77 (Tables 9 and 10): spot risk weights per bucket
EQ_SPOT_RW: dict[int, float] = {
    1: 0.55, 2: 0.60, 3: 0.45, 4: 0.55,  # large cap, emerging
    5: 0.30, 6: 0.35, 7: 0.40, 8: 0.50,  # large cap, advanced
    9: 0.70, 10: 0.50,                   # small cap, emerging / advanced
    11: 0.70,                            # other sector
    12: 0.15, 13: 0.25,                  # large-cap advanced indices / other indices
}
# MAR21.78(2): correlation between spot of different issuers within a bucket
EQ_INTRA_RHO: dict[int, float] = {
    1: 0.15, 2: 0.15, 3: 0.15, 4: 0.15,
    5: 0.25, 6: 0.25, 7: 0.25, 8: 0.25,
    9: 0.075, 10: 0.125,
    11: 0.0,  # unused: bucket 11 is aggregated as a simple sum of absolute values (MAR21.79)
    12: 0.80, 13: 0.80,
}
EQ_OTHER_SECTOR_BUCKET = 11  # MAR21.79: simple sum of absolute weighted sensitivities


def eq_gamma(b: int, c: int) -> float:
    """MAR21.80: correlation between equity buckets b != c."""
    if b == 11 or c == 11:
        return 0.0
    if {b, c} == {12, 13}:
        return 0.75
    if b <= 10 and c <= 10:
        return 0.15
    return 0.45


# --------------------------------------------------------------------------------------
# FX
# --------------------------------------------------------------------------------------
FX_RW = 0.15  # MAR21.87
FX_GAMMA = 0.60  # MAR21.89
# MAR21.88 footnote: pairs specified by the Basel Committee (all against USD) + first-order crosses
FX_SPECIFIED_VS_USD = frozenset(
    {"EUR", "JPY", "GBP", "AUD", "CAD", "CHF", "MXN", "CNY", "NZD", "RUB", "HKD", "SGD", "TRY", "KRW", "SEK", "ZAR", "INR", "NOK", "BRL"}
)

# --------------------------------------------------------------------------------------
# Vega
# --------------------------------------------------------------------------------------
VEGA_OPTION_MATURITIES: tuple[float, ...] = (0.5, 1.0, 3.0, 5.0, 10.0)  # MAR21.8, MAR21.12
GIRR_VEGA_UNDERLYING_MATURITIES: tuple[float, ...] = (0.5, 1.0, 3.0, 5.0, 10.0)  # MAR21.8
RW_SIGMA = 0.55  # MAR21.92
VEGA_ALPHA = 0.01  # MAR21.93
LIQUIDITY_HORIZON = {"GIRR": 60, "EQ_LARGE": 20, "EQ_SMALL": 60, "FX": 40}  # MAR21.92, Table 13


def vega_rw(liquidity_horizon_days: int) -> float:
    """MAR21.92: RW = min(RW_sigma * sqrt(LH / 10), 100%)."""
    return min(RW_SIGMA * math.sqrt(liquidity_horizon_days / 10.0), 1.0)


def eq_vega_rw(bucket: int) -> float:
    large_or_index = bucket <= 8 or bucket in (12, 13)
    return vega_rw(LIQUIDITY_HORIZON["EQ_LARGE" if large_or_index else "EQ_SMALL"])


# --------------------------------------------------------------------------------------
# Curvature
# --------------------------------------------------------------------------------------
# MAR21.99: GIRR curvature = parallel shift of all tenors by the highest prescribed delta RW
GIRR_CURVATURE_RW = max(GIRR_DELTA_RW)  # 1.7%
# MAR21.98: equity curvature = relative shift equal to the delta risk weight


# --------------------------------------------------------------------------------------
# Correlation scenarios (MAR21.6)
# --------------------------------------------------------------------------------------
SCENARIOS = ("low", "medium", "high")


def scenario_correlation(rho: float, scenario: str) -> float:
    """high: min(1.25 rho, 1);  low: max(2 rho - 1, 0.75 rho);  medium: rho."""
    if scenario == "medium":
        return rho
    if scenario == "high":
        return min(1.25 * rho, 1.0)
    if scenario == "low":
        return max(2.0 * rho - 1.0, 0.75 * rho)
    raise ValueError(scenario)


# --------------------------------------------------------------------------------------
# Bank discretions, made explicit
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RegulatoryConfig:
    reporting_currency: str = "EUR"
    girr_sqrt2_reduction: bool = True  # MAR21.44 discretion for specified currencies
    fx_sqrt2_reduction: bool = True  # MAR21.88 discretion for specified pairs
    # Interpretation choice: we apply the curvature shift with the *unreduced* highest
    # delta RW (1.7%), the conservative reading of MAR21.99.
    girr_curvature_sqrt2_reduction: bool = False

    def girr_delta_rw(self, currency: str) -> tuple[float, ...]:
        reduce = self.girr_sqrt2_reduction and (
            currency in GIRR_SPECIFIED_CURRENCIES or currency == self.reporting_currency
        )
        return tuple(rw / math.sqrt(2) for rw in GIRR_DELTA_RW) if reduce else GIRR_DELTA_RW

    def girr_curvature_rw(self, currency: str) -> float:
        reduce = self.girr_curvature_sqrt2_reduction and (
            currency in GIRR_SPECIFIED_CURRENCIES or currency == self.reporting_currency
        )
        return GIRR_CURVATURE_RW / math.sqrt(2) if reduce else GIRR_CURVATURE_RW

    def fx_rw(self, currency: str) -> float:
        rep = self.reporting_currency
        specified = (currency == "USD" and rep in FX_SPECIFIED_VS_USD) or (
            rep == "USD" and currency in FX_SPECIFIED_VS_USD
        ) or (currency in FX_SPECIFIED_VS_USD and rep in FX_SPECIFIED_VS_USD)  # first-order cross
        return FX_RW / math.sqrt(2) if (self.fx_sqrt2_reduction and specified) else FX_RW


# --------------------------------------------------------------------------------------
# Correlation functions used to build the matrices
# --------------------------------------------------------------------------------------
def girr_delta_rho(t_k: float, t_l: float) -> float:
    if t_k == t_l:
        return 1.0
    return max(math.exp(-GIRR_THETA * abs(t_k - t_l) / min(t_k, t_l)), GIRR_RHO_FLOOR)


def maturity_rho(t_k: float, t_l: float) -> float:
    """exp(-alpha |Tk - Tl| / min(Tk, Tl)) with alpha = 1% (vega, MAR21.93-21.94)."""
    return math.exp(-VEGA_ALPHA * abs(t_k - t_l) / min(t_k, t_l))


def girr_vega_rho(opt_k: float, und_k: float, opt_l: float, und_l: float) -> float:
    return min(maturity_rho(opt_k, opt_l) * maturity_rho(und_k, und_l), 1.0)


def eq_delta_rho(bucket: int, name_k: str, name_l: str) -> float:
    if name_k == name_l:
        return 1.0
    return EQ_INTRA_RHO[bucket]


def eq_vega_rho(bucket: int, name_k: str, opt_k: float, name_l: str, opt_l: float) -> float:
    return min(eq_delta_rho(bucket, name_k, name_l) * maturity_rho(opt_k, opt_l), 1.0)
