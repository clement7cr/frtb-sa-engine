"""Real-market loader, on a synthetic file in the LSEG compact format (the licensed data is never in the repo)."""

import numpy as np
import pandas as pd
import pytest

from frtb_sa.market.lseg import (
    OIS_TENORS,
    REAL_RIC,
    SWAP_TENORS,
    VSTOXX_SUB,
    bootstrap_ois_zero,
    real_market_path,
)
from frtb_sa.portfolio.book import EQUITIES


@pytest.fixture
def compact_csv(tmp_path):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2026-01-01", periods=140)
    cols = {}
    for ric in REAL_RIC.values():
        cols[ric] = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(dates))))
    cols[".V2TX"] = 18 + rng.standard_normal(len(dates))
    for k in VSTOXX_SUB:
        cols[k] = 19 + rng.standard_normal(len(dates))
    for prefix, base in (("EUREST", 2.0), ("USDSROIS", 4.0)):
        for k, t in OIS_TENORS.items():
            cols[f"{prefix}{k}="] = base + 0.1 * np.log1p(t) + 0.02 * rng.standard_normal(len(dates))
    for k, t in SWAP_TENORS.items():
        cols[f"EURAB6E{k}="] = 2.2 + 0.1 * np.log1p(t) + 0.03 * np.cumsum(rng.standard_normal(len(dates))) / 10
    cols["EUR="] = 1.10 + 0.01 * rng.standard_normal(len(dates))
    path = tmp_path / "compact.csv"
    pd.DataFrame(cols, index=pd.Index(dates, name="date")).to_csv(path)
    return path


def test_bootstrap_reprices_par_rates():
    par = {0.25: 2.0, 1.0: 2.1, 2.0: 2.2, 5.0: 2.4, 10.0: 2.6}
    t, z = bootstrap_ois_zero(par)
    df = np.exp(-z * t)
    annual = {int(x): d for x, d in zip(t, df, strict=True) if x >= 1 and float(x).is_integer()}
    r5 = (1 - annual[5]) / sum(annual[i] for i in range(1, 6))
    assert abs(r5 - 0.024) < 1e-10


def test_real_market_path_shapes_and_proxies(compact_csv):
    path, dates, info = real_market_path(compact_csv, n_days=20)
    assert len(path.markets) == 21 and len(dates) == 21
    m = path.markets[-1]
    assert m.spot.shape == (len(EQUITIES),) and m.eq_atm.shape == (len(EQUITIES), 5) and m.swpt_vol.shape == (2, 5, 5)
    assert float(m.spot[0]) == pytest.approx(float(pd.read_csv(compact_csv, index_col=0)[".STOXX50E"].iloc[-1]))
    assert np.all(np.asarray(m.eq_atm) > 0) and np.all(np.asarray(m.swpt_vol) > 0)
    assert any("realised" in p for p in info["proxies"])


def test_optional_implied_vol_file_replaces_the_proxy(compact_csv, tmp_path):
    dates = pd.read_csv(compact_csv, index_col=0).index[-21:]
    iv = pd.DataFrame([{"date": d, "name": "BANK_A", "expiry": t, "vol": 0.31} for d in dates for t in (0.5, 1, 3, 5, 10)])
    iv.to_csv(tmp_path / "iv.csv", index=False)
    path, _, info = real_market_path(compact_csv, n_days=20, implied_vols=tmp_path / "iv.csv")
    bank = [e.name for e in EQUITIES].index("BANK_A")
    assert np.allclose(np.asarray(path.markets[-1].eq_atm[bank]), 0.31)
    assert not any(p.startswith("BANK_A") for p in info["proxies"])
