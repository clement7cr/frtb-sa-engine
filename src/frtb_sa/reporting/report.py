"""CSV / JSON outputs of a run."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..pipeline import RISK_TYPE_ORDER, RunResult


def explain_table(res: RunResult, day: int) -> pd.DataFrame:
    ex = res.explains[day]
    tbl = ex.by_risk_type.reindex(RISK_TYPE_ORDER).fillna(0.0)
    tbl.loc["formula jump"] = [0.0, ex.formula_jump]
    tbl["total"] = tbl.sum(axis=1)
    return tbl


def write_outputs(res: RunResult, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    res.daily.to_csv(out / "daily_capital.csv", float_format="%.2f")
    res.sens[-1].to_csv(out / "sensitivities_last_day.csv", index=False, float_format="%.4f")
    info = res.trade_info
    eu = pd.DataFrame({"contribution_eur": res.euler_trades}).join(info[["desk", "description"]])
    eu.sort_values("contribution_eur", ascending=False).to_csv(out / "euler_by_trade.csv", float_format="%.2f")
    res.euler_types.rename("contribution_eur").to_csv(out / "euler_by_risk_type.csv", float_format="%.2f")
    res.euler_buckets.rename("contribution_eur").to_csv(out / "euler_by_bucket.csv", float_format="%.2f")
    res.hedges.to_csv(out / "hedges.csv", index=False, float_format="%.4f")
    for day, tag in ((res.path.stress_day, "stress_day"), (res.config.big_trade_day, "big_trade_day")):
        explain_table(res, day).to_csv(out / f"explain_{tag}.csv", float_format="%.2f")
        res.explains[day].by_trade.rename("position_effect_eur").to_csv(out / f"explain_{tag}_by_trade.csv", float_format="%.2f")
    hr = res.hedge_result
    summary = {
        "seed": res.config.seed,
        "n_days": res.config.n_days,
        "n_trades_last_day": int(res.daily["n_trades"].iloc[-1]),
        "n_risk_factor_slots": res.universe.n_slots,
        "capital_first_day": float(res.daily["capital"].iloc[0]),
        "capital_last_day": float(res.daily["capital"].iloc[-1]),
        "binding_scenario_last_day": res.final_breakdown["binding_scenario"],
        "scenario_totals_last_day": res.final_breakdown["totals"],
        "euler_sum_minus_capital": float(res.euler_trades.sum() - res.final_breakdown["capital"]),
        "stress_day": str(res.dates[res.path.stress_day].date()),
        "big_trade_day": str(res.dates[res.config.big_trade_day].date()),
        "big_trade_id": res.big_trade_id,
        "max_abs_formula_jump": float(res.daily["formula_jump"].abs().max()),
        "hedging": {
            "capital_no_hedge": hr.capital_before,
            "capital_textbook_hedge": res.naive_capital,
            "capital_optimal_hedge": hr.capital_after,
            "transaction_cost_optimal": hr.transaction_cost,
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
