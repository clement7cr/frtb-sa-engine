"""Command-line interface.

    frtb-sa run      --seed 7 --days 60 --out outputs/run --figures docs/figures
    frtb-sa capital  --sens examples/sample_sensitivities.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd


def cmd_run(args: argparse.Namespace) -> None:
    from .pipeline import RISK_TYPE_ORDER, RunConfig, run
    from .reporting import plots
    from .reporting.report import explain_table, write_outputs

    t0 = time.time()
    res = run(RunConfig(seed=args.seed, n_days=args.days, big_trade_day=min(40, args.days - 1),
                        market_data=args.market_data, end_date=args.end, implied_vols=args.implied_vols,
                        swaption_vols=args.swaption_vols), verbose=True)
    if res.market_info.get("source") == "LSEG":
        print(f"\nReal market data {res.market_info['start']} to {res.market_info['end']}; approximations used:")
        for line in res.market_info["proxies"]:
            print(f"  - {line}")
    write_outputs(res, Path(args.out))
    if args.figures:
        fig = Path(args.figures)
        stress, big = res.path.stress_day, res.config.big_trade_day
        plots.plot_capital_timeline(
            res.daily, RISK_TYPE_ORDER, {stress: "market stress day", big: "large client trade"}, fig / "capital_timeline.png"
        )
        plots.plot_euler_trades(res.euler_trades, res.trade_info, fig / "euler_trades.png")
        for day, name, title in (
            (big, "explain_big_trade.png", "Capital change on the day of the large client trade"),
            (stress, "explain_stress_day.png", "Capital change on the market stress day"),
        ):
            ex = res.explains[day]
            plots.plot_explain_waterfall(
                ex.capital_before, ex.capital_after, ex.by_risk_type["position"], ex.by_risk_type["market"],
                ex.formula_jump, f"{title} ({res.dates[day]:%d %b %Y})", fig / name,
            )
        hr = res.hedge_result
        plots.plot_hedging(hr.capital_before, res.naive_capital, hr.capital_after, hr.history, res.config.hurdle_rate,
                           fig / "hedging.png")
    pd.set_option("display.width", 200)
    print("\nCapital, last day:", f"{res.final_breakdown['capital']:,.0f} EUR",
          f"(binding scenario: {res.final_breakdown['binding_scenario']})")
    print("\nCapital change on the large-trade day:")
    print(explain_table(res, res.config.big_trade_day).round(0).to_string())
    hr = res.hedge_result
    print(f"\nHedging: none {hr.capital_before:,.0f} | textbook {res.naive_capital:,.0f} | optimal {hr.capital_after:,.0f}")
    print(f"\nOutputs written to {Path(args.out).resolve()} ({time.time() - t0:.0f}s)")


def cmd_capital(args: argparse.Namespace) -> None:
    from .attribution.euler import by_bucket, trade_contributions
    from .capital.engine import CapitalEngine
    from .capital.inputs import net_vector, trade_matrix, universe_from
    from .capital.reference import reference_capital
    from .regulation.risk_factors import validate_sensitivities

    sens = validate_sensitivities(pd.read_csv(args.sens, dtype={"Bucket": str, "Label1": str, "Label2": str}))
    uni = universe_from(sens)
    eng = CapitalEngine(uni)
    x = net_vector(sens, uni)
    bd = eng.breakdown(x)
    ref = reference_capital(sens)
    table = pd.DataFrame(bd["by_scenario"]).fillna(0.0)
    table.loc["TOTAL"] = table.sum()
    pd.set_option("display.width", 200)
    print("SBM charges by correlation scenario (EUR):")
    print(table.round(0).to_string())
    print(f"\nCapital = {bd['capital']:,.2f} EUR (binding scenario: {bd['binding_scenario']})")
    print(f"Independent reference implementation: {ref['capital']:,.2f} EUR "
          f"(difference {abs(ref['capital'] - bd['capital']):.2e})")
    print("\nEuler allocation by bucket:")
    print(by_bucket(eng, x).sort_values(ascending=False).round(0).to_string())
    tx, ids = trade_matrix(sens, uni)
    tc = trade_contributions(eng, tx, ids)
    print("\nEuler allocation by trade:")
    print(tc.sort_values(ascending=False).round(0).to_string())
    print(f"\nsum of trade contributions - capital = {tc.sum() - bd['capital']:.2e}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="frtb-sa", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="simulate a desk over N days, compute, explain and optimise the capital")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--out", default="outputs/run")
    p.add_argument("--figures", default=None)
    p.add_argument("--market-data", default=None, help="LSEG compact export (data/raw/refinitiv_compact.csv)")
    p.add_argument("--end", default=None, help="last date of the real-market window (default: last date in the file)")
    p.add_argument("--implied-vols", default=None, help="optional CSV: date,name,expiry,vol")
    p.add_argument("--swaption-vols", default=None, help="optional CSV: date,ccy,expiry,tenor,normal_vol_bp")
    p.set_defaults(func=cmd_run)
    c = sub.add_parser("capital", help="capital and Euler allocation from a sensitivity file (CRIF-style CSV)")
    c.add_argument("--sens", required=True)
    c.set_defaults(func=cmd_capital)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
