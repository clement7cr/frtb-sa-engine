"""Real market data (LSEG / Refinitiv) for the capital engine.

Reads the compact daily export produced by `scripts/lseg_codebook_export.py` of
pnl-explain-engine (one column per RIC) and builds a `MarketPath` of real markets on the MAR21
vertices. The file is licensed data: it lives in `data/raw/` and is never committed.

=================  ===========================================================================
Field              Source
=================  ===========================================================================
EUR zero curve     EUR OIS (EUREST<tenor>=) par rates, bootstrapped
USD zero curve     USD SOFR OIS (USDSROIS<tenor>=) par rates, bootstrapped
FX                 EUR= (USD per EUR)
Index spots        .STOXX50E, .FCHI
Single names       BNPP.PA, SOGN.PA (banks), TTEF.PA (energy), ORAN.PA (telecoms), CARR.PA
                   (consumer) stand for the demo names BANK_A, BANK_B, ENERGY_A, TELECOM_A,
                   RETAIL_A. SMALLCAP_A has no real counterpart: it follows the CAC 40.
SX5E ATM vols      VSTOXX sub-indices .V6I1-.V6I8 (1M to 24M), flat beyond 2 years
Other ATM vols     optional file of implied vols; otherwise a proxy: the SX5E term structure
                   scaled by the ratio of 60-day realised vols (documented approximation)
Swaption vols      optional file of normal vols; otherwise a proxy: 60-day realised normal vol
                   of the swap rate of the underlying maturity, flat across option expiries
Skew, dividends    the static parameters of the demo names
=================  ===========================================================================

Optional files (CSV, one row per quote): implied vols `date,name,expiry,vol` (vol as a decimal,
`name` a demo name such as BANK_A) and swaption vols `date,ccy,expiry,tenor,normal_vol_bp`.
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd

from ..portfolio.book import EQUITIES
from ..regulation.params import GIRR_TENORS, GIRR_VEGA_UNDERLYING_MATURITIES, VEGA_OPTION_MATURITIES
from .market import Market
from .simulate import ONE_DAY, MarketPath

REAL_RIC = {"SX5E": ".STOXX50E", "CAC": ".FCHI", "BANK_A": "BNPP.PA", "BANK_B": "SOGN.PA", "ENERGY_A": "TTEF.PA",
            "TELECOM_A": "ORAN.PA", "RETAIL_A": "CARR.PA"}
REAL_NAME = {"BANK_A": "BNP Paribas", "BANK_B": "Societe Generale", "ENERGY_A": "TotalEnergies",
             "TELECOM_A": "Orange", "RETAIL_A": "Carrefour"}
VSTOXX_SUB = {".V6I1": 1 / 12, ".V6I2": 2 / 12, ".V6I3": 3 / 12, ".V6I4": 6 / 12, ".V6I5": 9 / 12,
              ".V6I6": 1.0, ".V6I7": 1.5, ".V6I8": 2.0}
OIS_TENORS = {"1M": 1 / 12, "3M": 0.25, "6M": 0.5, "1Y": 1.0, "2Y": 2.0, "3Y": 3.0, "5Y": 5.0, "7Y": 7.0,
              "10Y": 10.0, "15Y": 15.0, "20Y": 20.0, "30Y": 30.0}
SWAP_TENORS = {"1Y": 1.0, "2Y": 2.0, "3Y": 3.0, "5Y": 5.0, "7Y": 7.0, "10Y": 10.0, "15Y": 15.0, "20Y": 20.0, "30Y": 30.0}
REALISED_WINDOW = 60


def load_compact(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    return df[df[".STOXX50E"].notna()].ffill()


def bootstrap_ois_zero(par: dict[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Zero rates (cont. comp.) from OIS par rates in %: DF = 1/(1 + rT) up to 1Y, annual fixed leg beyond."""
    tenors = np.array(sorted(par))
    rates = np.array([par[t] for t in tenors]) / 100.0
    times = [t for t in tenors if t <= 1.0]
    dfs = [1.0 / (1.0 + r * t) for t, r in zip(tenors, rates, strict=True) if t <= 1.0]
    annual = {1: dfs[times.index(1.0)]}
    for n in range(2, int(tenors.max()) + 1):
        r = float(np.interp(n, tenors, rates))
        annual[n] = (1.0 - r * sum(annual[i] for i in range(1, n))) / (1.0 + r)
        times.append(float(n))
        dfs.append(annual[n])
    t, d = np.array(times), np.array(dfs)
    return t, -np.log(d) / t


def _zero_on_vertices(row: pd.Series, prefix: str) -> np.ndarray:
    par = {t: float(row[f"{prefix}{k}="]) for k, t in OIS_TENORS.items() if f"{prefix}{k}=" in row and np.isfinite(row[f"{prefix}{k}="])}
    t, z = bootstrap_ois_zero(par)
    return np.interp(np.array(GIRR_TENORS), t, z)


def _sx5e_atm_term(row: pd.Series) -> np.ndarray:
    mats = np.array(list(VSTOXX_SUB.values()))
    vols = np.array([row.get(k, np.nan) for k in VSTOXX_SUB]) / 100.0
    ok = np.isfinite(vols)
    if not ok.any():
        vols, ok = np.array([row[".V2TX"] / 100.0]), np.array([True])
        mats = np.array([30 / 365])
    return np.interp(np.array(VEGA_OPTION_MATURITIES), mats[ok], vols[ok])


def _realised_vol(series: pd.Series) -> float:
    r = np.diff(np.log(series.to_numpy(dtype=float)))
    r = r[np.isfinite(r)]
    return float(np.std(r) * np.sqrt(252)) if len(r) > 10 else float("nan")


def real_market_path(
    path: str | Path,
    end_date: str | None = None,
    n_days: int = 60,
    implied_vols: str | Path | None = None,
    swaption_vols: str | Path | None = None,
) -> tuple[MarketPath, pd.DatetimeIndex, dict]:
    """Real markets of the last `n_days + 1` trading days up to `end_date` (default: last date of the file)."""
    df = load_compact(path)
    if end_date:
        df = df[df.index <= pd.Timestamp(end_date)]
    need = [r for r in REAL_RIC.values()]
    df = df.dropna(subset=need)
    if len(df) < n_days + 1 + REALISED_WINDOW:
        raise ValueError(f"not enough history: {len(df)} days with all {len(need)} equities, need {n_days + 1 + REALISED_WINDOW}")
    window = df.iloc[-(n_days + 1):]
    ivs = pd.read_csv(implied_vols, parse_dates=["date"]) if implied_vols else None
    svs = pd.read_csv(swaption_vols, parse_dates=["date"]) if swaption_vols else None
    proxies: set[str] = set()
    markets = []
    names = [e.name for e in EQUITIES]
    for k, (date, row) in enumerate(window.iterrows()):
        hist = df[df.index <= date].iloc[-(REALISED_WINDOW + 1):]
        zero = np.stack([_zero_on_vertices(row, "EUREST"), _zero_on_vertices(row, "USDSROIS")])
        spots, atm = [], []
        sx5e_term = _sx5e_atm_term(row)
        rv_sx5e = _realised_vol(hist[".STOXX50E"])
        for e in EQUITIES:
            ric = REAL_RIC.get(e.name)
            if ric is None:  # no real counterpart: follows the CAC 40
                spots.append(e.spot * float(row[".FCHI"] / df[".FCHI"].iloc[-(n_days + 1)]))
                rv = _realised_vol(hist[".FCHI"]) * 1.4
                proxies.add(f"{e.name}: spot follows CAC 40, vol = 1.4 x CAC realised-vol ratio")
            else:
                spots.append(float(row[ric]))
                rv = _realised_vol(hist[ric])
            term = None
            if ivs is not None:
                q = ivs[(ivs.date == date) & (ivs.name == e.name)]
                if len(q):
                    term = np.interp(np.array(VEGA_OPTION_MATURITIES), q.expiry.to_numpy(float), q.vol.to_numpy(float))
            if term is None:
                if e.name == "SX5E":
                    term = sx5e_term
                else:
                    ratio = float(np.clip(rv / rv_sx5e, 0.8, 3.0)) if np.isfinite(rv) and rv_sx5e > 0 else 1.0
                    term = sx5e_term * ratio
                    proxies.add(f"{e.name}: ATM vol = VSTOXX term structure x realised-vol ratio")
            atm.append(term)
        swpt = []
        for ccy, prefix in (("EUR", "EURAB6E"), ("USD", "USDSROIS")):
            grid = None
            if svs is not None:
                q = svs[(svs.date == date) & (svs.ccy == ccy)]
                if len(q):
                    grid = np.zeros((len(VEGA_OPTION_MATURITIES), len(GIRR_VEGA_UNDERLYING_MATURITIES)))
                    for i, ex in enumerate(VEGA_OPTION_MATURITIES):
                        for j, te in enumerate(GIRR_VEGA_UNDERLYING_MATURITIES):
                            near = q.iloc[((q.expiry - ex) ** 2 + (q.tenor - te) ** 2).argsort()[:1]]
                            grid[i, j] = float(near.normal_vol_bp.iloc[0]) * 1e-4
            if grid is None:
                tenors = SWAP_TENORS if prefix == "EURAB6E" else {k: v for k, v in OIS_TENORS.items() if v >= 1}
                vols = {}
                for key, t in tenors.items():
                    col = f"{prefix}{key}="
                    if col in hist:
                        dr = np.diff(hist[col].to_numpy(float)) / 100.0
                        dr = dr[np.isfinite(dr)]
                        vols[t] = float(np.std(dr) * np.sqrt(252)) if len(dr) > 10 else np.nan
                ts = np.array(sorted(t for t in vols if np.isfinite(vols[t])))
                row_v = np.interp(np.array(GIRR_VEGA_UNDERLYING_MATURITIES), ts, [vols[t] for t in ts])
                grid = np.tile(row_v, (len(VEGA_OPTION_MATURITIES), 1))
                proxies.add(f"{ccy} swaption vols: 60-day realised normal vol of swap rates, flat in expiry")
            swpt.append(grid)
        markets.append(Market(
            time=jnp.asarray(k * ONE_DAY),
            zero=jnp.asarray(zero),
            fx=jnp.asarray([1.0, 1.0 / float(row["EUR="])]),
            spot=jnp.asarray(spots),
            eq_atm=jnp.asarray(np.maximum(np.stack(atm), 0.05)),
            eq_skew=jnp.asarray([e.skew for e in EQUITIES]),
            eq_div=jnp.asarray([e.dividend for e in EQUITIES]),
            swpt_vol=jnp.asarray(np.maximum(np.stack(swpt), 1e-4)),
        ))
    rets = window[".STOXX50E"].pct_change().abs()
    stress = int(np.argmax(rets.fillna(0).to_numpy()))
    info = {"start": str(window.index[0].date()), "end": str(window.index[-1].date()), "proxies": sorted(proxies),
            "names": {n: REAL_NAME.get(n, n) for n in names}}
    return MarketPath(markets=markets, stress_day=stress), pd.DatetimeIndex(window.index), info
