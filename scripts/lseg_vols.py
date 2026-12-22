"""Turn an LSEG volatility export into the two CSV files read by `frtb-sa run`.

    python scripts/lseg_vols.py data/raw/lseg_quant_pack.csv.gz data/raw

Input columns: kind, name, date, x, y, v. kind S = implied-vol surface (x expiry date, y spot moneyness, v vol in %),
kind W = ATM swaption (name currency, x expiry, y tenor, v normal vol in bp). The data is licensed: keep it in
data/raw, which git ignores.
"""

import sys
from pathlib import Path

import pandas as pd

NAMES = {"BNPP.PA": "BANK_A", "SOGN.PA": "BANK_B", "TTEF.PA": "ENERGY_A", "ORAN.PA": "TELECOM_A", "CARR.PA": "RETAIL_A",
         ".STOXX50E": "SX5E", ".FCHI": "CAC"}
UNIT = {"D": 1 / 365, "W": 1 / 52, "M": 1 / 12, "Y": 1.0}


def years(tenor: pd.Series) -> pd.Series:
    return tenor.map(lambda z: float(z[:-1]) * UNIT[z[-1]])


def main(src: str, out: str) -> None:
    p = pd.read_csv(src, dtype={"x": str, "y": str}, low_memory=False)
    s = p[(p.kind == "S") & p.name.isin(NAMES)].copy()
    s = s[s.y.astype(float).round(3) == 1.0]
    s["name"] = s.name.map(NAMES)
    s["expiry"] = (pd.to_datetime(s.x) - pd.to_datetime(s.date)).dt.days / 365
    s["vol"] = s.v.astype(float) / 100
    s = s[s.expiry > 0.02].sort_values(["date", "name", "expiry"])
    s[["date", "name", "expiry", "vol"]].to_csv(Path(out) / "implied_vols.csv", index=False)
    w = p[p.kind == "W"].copy()
    w = w.assign(ccy=w.name, expiry=years(w.x), tenor=years(w.y), normal_vol_bp=w.v.astype(float))
    w[["date", "ccy", "expiry", "tenor", "normal_vol_bp"]].to_csv(Path(out) / "swaption_vols.csv", index=False)
    print(f"{len(s)} equity vols, {len(w)} swaption vols")


if __name__ == "__main__":
    main(*sys.argv[1:3])
