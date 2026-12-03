"""Risk-factor keys and the sensitivity file format.

Sensitivities are exchanged as a flat table, in the spirit of the ISDA CRIF format:

==========  =================================================================
TradeID     trade identifier
RiskType    GIRR_DELTA | GIRR_VEGA | GIRR_CURV | EQ_DELTA | EQ_VEGA | EQ_CURV | FX_DELTA
Qualifier   currency (GIRR, FX) or issuer / index name (EQ)
Bucket      currency (GIRR, FX) or MAR21 bucket number 1-13 (EQ)
Label1      GIRR delta tenor, vega option maturity (years), or UP / DOWN for curvature
Label2      GIRR vega: residual maturity of the underlying (years)
Amount      sensitivity in reporting currency (MAR21 definitions); CVR for curvature
==========  =================================================================

Any bank system able to export this table can be plugged into the capital engine.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

RISK_TYPES = ("GIRR_DELTA", "GIRR_VEGA", "GIRR_CURV", "EQ_DELTA", "EQ_VEGA", "EQ_CURV", "FX_DELTA")
CURVATURE_TYPES = ("GIRR_CURV", "EQ_CURV")
COLUMNS = ["TradeID", "RiskType", "Qualifier", "Bucket", "Label1", "Label2", "Amount"]


@dataclass(frozen=True, order=True)
class FactorKey:
    """Identity of one risk factor (or one curvature scenario slot)."""

    risk_type: str
    bucket: str
    qualifier: str
    label1: str = ""
    label2: str = ""

    @property
    def risk_class(self) -> str:
        return self.risk_type.split("_")[0]

    @property
    def measure(self) -> str:
        return {"DELTA": "delta", "VEGA": "vega", "CURV": "curvature"}[self.risk_type.split("_")[1]]


def key_of(row: pd.Series) -> FactorKey:
    return FactorKey(
        str(row["RiskType"]), str(row["Bucket"]), str(row["Qualifier"]), str(row["Label1"]), str(row["Label2"])
    )


def validate_sensitivities(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    bad = set(df["RiskType"]) - set(RISK_TYPES)
    if bad:
        raise ValueError(f"unsupported risk types: {sorted(bad)}")
    curv = df["RiskType"].isin(CURVATURE_TYPES)
    if not df.loc[curv, "Label1"].isin(["UP", "DOWN"]).all():
        raise ValueError("curvature rows must have Label1 in {UP, DOWN}")
    out = df[COLUMNS].copy()
    out[["Bucket", "Qualifier", "Label1", "Label2"]] = out[["Bucket", "Qualifier", "Label1", "Label2"]].fillna("").astype(str)
    out["Amount"] = out["Amount"].astype(float)
    return out
