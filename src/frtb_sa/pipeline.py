"""End-to-end run: a desk's book over N business days, capital every day, explained."""

from __future__ import annotations

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np
import pandas as pd

from .attribution.euler import by_bucket, by_risk_type, trade_contributions
from .attribution.explain import DailyExplain, explain_day
from .attribution.optimizer import HedgeResult, naive_hedges, optimise_hedges
from .capital.engine import CapitalEngine
from .capital.inputs import keys_of, net_vector, trade_matrix
from .capital.structure import Universe, build_universe
from .instruments.pricers import eq_option_implied_vol, eq_option_value, swaption_implied_vol, swaption_value
from .market.market import Market
from .market.simulate import MarketPath, simulate_market
from .portfolio.book import EQUITIES, Book, Trade, TradeFactory
from .portfolio.generate import add_delta_hedges, daily_flow, forward_swap_rate, initial_book, par_rate
from .regulation.params import RegulatoryConfig
from .regulation.risk_factors import validate_sensitivities
from .sensitivities.sbm import sensitivities

RISK_TYPE_ORDER = ["GIRR_DELTA", "GIRR_VEGA", "GIRR_CURV", "EQ_DELTA", "EQ_VEGA", "EQ_CURV", "FX_DELTA"]


@dataclass
class RunConfig:
    seed: int = 7
    n_days: int = 60
    big_trade_day: int = 40
    hurdle_rate: float = 0.10
    optimiser_steps: int = 8000
    reg: RegulatoryConfig = field(default_factory=RegulatoryConfig)
    # Real market data (LSEG export, see market/lseg.py). When set, the market path is read from the
    # file (the n_days + 1 trading days up to end_date); the book and its trade flow are still generated.
    market_data: str | None = None
    end_date: str | None = None
    implied_vols: str | None = None
    swaption_vols: str | None = None


@dataclass
class RunResult:
    config: RunConfig
    path: MarketPath
    dates: pd.DatetimeIndex
    books: list[Book]
    sens: list[pd.DataFrame]  # sensitivities of book_t on market_t
    universe: Universe
    engine: CapitalEngine
    daily: pd.DataFrame
    explains: dict[int, DailyExplain]
    euler_trades: pd.Series
    euler_types: pd.Series
    euler_buckets: pd.Series
    final_breakdown: dict
    hedges: pd.DataFrame
    hedge_result: HedgeResult
    naive_capital: float
    big_trade_id: str
    trade_info: pd.DataFrame
    market_info: dict = field(default_factory=dict)


def _hedge_candidates(m: Market, factory: TradeFactory) -> list[Trade]:
    """Unit hedges.

    Linear: receiver par swaps (EUR 1m notional) and 1Y forwards (1 contract).
    Optional: SX5E 6M 90% put and 1Y ATM call (1 contract), EUR 1Y x 10Y ATM payer and
    receiver swaptions (1m notional), to give the optimiser instruments that carry vega
    and curvature.
    """
    t = float(m.time)
    out = []
    for ccy, mats in (("EUR", (2, 5, 10, 30)), ("USD", (2, 10))):
        for mat in mats:
            out.append(factory.irs(lambda c, mm: par_rate(m, c, mm), t, -1, ccy=ccy, maturity=float(mat),
                                   notional=1e6, receive=1.0, tag=" (hedge)"))
    spot = {e.name: float(m.spot[i]) for i, e in enumerate(EQUITIES)}
    r = float(par_rate(m, "EUR", 1.0))
    for e in EQUITIES:
        out.append(factory.eq_forward(e.name, 1.0, spot, r, t, -1))
    for strike_pct, expiry, is_call in ((0.90, 0.5, 0.0), (1.00, 1.0, 1.0)):
        tr = factory.eq_option(spot, t, -1, name="SX5E")
        tr.params.update({"strike": round(spot["SX5E"] * strike_pct / 25) * 25, "maturity": t + expiry,
                          "is_call": is_call, "qty": 1.0})
        tr.description = f"SX5E {'Call' if is_call else 'Put'} K={tr.params['strike']:g} {expiry:g}y"
        out.append(tr)
    for payer in (1.0, 0.0):
        tr = factory.swaption(lambda c, e, n: forward_swap_rate(m, c, e, n), t, -1, ccy="EUR")
        fwd = forward_swap_rate(m, "EUR", t + 1.0, 10.0)
        tr.params.update({"expiry": t + 1.0, "tenor": 10.0, "strike": round(fwd, 4), "payer": payer, "notional": 1e6})
        tr.description = f"EUR {'Payer' if payer else 'Receiver'} 1y x 10y ATM"
        out.append(tr)
    return out


def _unit_costs(trades: list[Trade], m: Market) -> np.ndarray:
    """Half bid-ask per unit: 0.25bp of swap rate, 2bp of forward notional, 0.5 vol pt of
    equity implied vol, 0.5bp of swaption normal vol."""
    costs = []
    for tr in trades:
        p = {k: jnp.asarray(v) for k, v in tr.params.items()}
        if tr.kind == "irs":
            mat = tr.params["maturity"] - float(m.time)
            costs.append(tr.params["notional"] * 0.25e-4 * mat * 0.9)
        elif tr.kind == "eq_forward":
            costs.append(2e-4 * float(m.spot[int(tr.params["eq"])]) * tr.params["mult"])
        elif tr.kind == "eq_option":
            vol = eq_option_implied_vol(p, m)
            costs.append(abs(float(eq_option_value(p, m, vol + 0.005) - eq_option_value(p, m, vol))))
        else:
            vol = swaption_implied_vol(p, m)
            costs.append(abs(float(swaption_value(p, m, vol + 0.00005) - swaption_value(p, m, vol))))
    return np.array(costs)


def run(cfg: RunConfig | None = None, verbose: bool = False) -> RunResult:
    cfg = cfg or RunConfig()
    rng = np.random.default_rng(cfg.seed)

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    log("[1/6] market path and initial book")
    market_info: dict = {"source": "simulated"}
    if cfg.market_data:
        from .market.lseg import real_market_path

        path, real_dates, market_info = real_market_path(cfg.market_data, cfg.end_date, cfg.n_days, cfg.implied_vols,
                                                         cfg.swaption_vols)
        market_info = {"source": "LSEG", **market_info}
    else:
        path = simulate_market(cfg.n_days, rng)
    mkts = path.markets
    dates = real_dates if cfg.market_data else pd.bdate_range("2027-01-04", periods=cfg.n_days + 1)
    factory = TradeFactory(rng)
    book = initial_book(mkts[0], factory)
    s0 = sensitivities(book, mkts[0], cfg.reg)
    cash_delta = s0[s0.RiskType == "EQ_DELTA"].groupby("Qualifier").Amount.sum().to_dict()
    add_delta_hedges(book, mkts[0], factory, cash_delta, 0)
    # neutralise the parallel DV01 of each currency with a 10Y swap
    s0 = sensitivities(book, mkts[0], cfg.reg)
    for ccy in ("EUR", "USD"):
        dv = s0[(s0.RiskType == "GIRR_DELTA") & (s0.Qualifier == ccy)].Amount.sum()
        unit = sensitivities(Book([factory.irs(lambda c, mm: par_rate(mkts[0], c, mm), 0.0, 0, ccy=ccy, maturity=10.0,
                                               notional=1e6, receive=1.0, tag=" (DV01 hedge)")]), mkts[0], cfg.reg)
        unit_dv = unit[unit.RiskType == "GIRR_DELTA"].Amount.sum()
        book.trades.append(factory.irs(lambda c, mm: par_rate(mkts[0], c, mm), 0.0, 0, ccy=ccy, maturity=10.0,
                                       notional=float(round(-dv / unit_dv * 1e6, -6)), receive=1.0, tag=" (DV01 hedge)"))

    log("[2/6] daily trade flow and AAD sensitivities")
    books: list[Book] = [book.copy()]
    sens_now: list[pd.DataFrame] = [validate_sensitivities(sensitivities(book, mkts[0], cfg.reg))]
    sens_mid: list[pd.DataFrame | None] = [None]
    big_trade_id = ""
    for day in range(1, cfg.n_days + 1):
        book = book.copy()
        spot = {e.name: float(mkts[day - 1].spot[i]) for i, e in enumerate(EQUITIES)}
        if day == cfg.big_trade_day:
            # a large client trade: the desk sells 6M 90% SX5E puts (short vol, short convexity)
            tr = factory.eq_option(spot, float(mkts[day - 1].time), day, name="SX5E")
            tr.params.update({"strike": round(spot["SX5E"] * 0.9 / 25) * 25, "maturity": float(mkts[day - 1].time) + 0.5,
                              "is_call": 0.0, "qty": -6000.0})
            tr.description = f"SX5E Put K={tr.params['strike']:g} exp=0.50y (large client trade)"
            book.trades.append(tr)
            big_trade_id = tr.trade_id
        daily_flow(book, mkts[day - 1], factory, rng, day)
        books.append(book)
        # new book on yesterday's market (position effect) and on today's market
        sens_mid.append(validate_sensitivities(sensitivities(book, mkts[day - 1], cfg.reg)))
        sens_now.append(validate_sensitivities(sensitivities(book, mkts[day], cfg.reg)))

    log("[3/6] building the risk-factor universe and compiling the capital engine")
    hedge_trades = _hedge_candidates(mkts[-1], factory)
    hedge_sens = validate_sensitivities(sensitivities(Book(hedge_trades), mkts[-1], cfg.reg))
    keys = set()
    for df in sens_now + [s for s in sens_mid if s is not None] + [hedge_sens]:
        keys.update(keys_of(df))
    universe = build_universe(sorted(keys), cfg.reg)
    engine = CapitalEngine(universe)

    log("[4/6] daily capital and integrated-gradients explain")
    rows, explains = [], {}
    x_now = [net_vector(s, universe) for s in sens_now]
    for day in range(cfg.n_days + 1):
        bd = engine.breakdown(x_now[day])
        row = {"date": dates[day], "capital": bd["capital"], "binding_scenario": bd["binding_scenario"],
               "n_trades": len(books[day])}
        row.update({rt: bd["by_scenario"][bd["binding_scenario"]].get(rt, 0.0) for rt in RISK_TYPE_ORDER})
        if day > 0:
            x_mid = net_vector(sens_mid[day], universe)
            tx_mid, ids_mid = trade_matrix(sens_mid[day], universe)
            tx_prev, ids_prev = trade_matrix(sens_now[day - 1], universe)
            ex = explain_day(engine, x_now[day - 1], x_mid, x_now[day], tx_mid, tx_prev, ids_mid, ids_prev)
            explains[day] = ex
            row.update({"position_effect": ex.position_effect, "market_effect": ex.market_effect,
                        "formula_jump": ex.formula_jump})
        rows.append(row)
    daily = pd.DataFrame(rows).set_index("date")

    log("[5/6] Euler allocation on the last day")
    tx_last, ids_last = trade_matrix(sens_now[-1], universe)
    x_last = x_now[-1]
    euler_trades = trade_contributions(engine, tx_last, ids_last)
    euler_types = by_risk_type(engine, x_last)
    euler_buckets = by_bucket(engine, x_last)
    final_breakdown = engine.breakdown(x_last)

    log("[6/6] capital-optimal hedging")
    hx, hids = trade_matrix(hedge_sens, universe)
    order = [hids.index(t.trade_id) for t in hedge_trades]
    hx = hx[order]
    costs = _unit_costs(hedge_trades, mkts[-1])
    scale = np.array([1.0 if t.kind in ("irs", "swaption") else 100.0 for t in hedge_trades])  # 1m / 100 contracts
    slot_keys = universe.slot_keys
    targets = []
    for j, t in enumerate(hedge_trades):
        if t.kind == "eq_forward":
            targets.append((j, np.array([k.risk_type == "EQ_DELTA" and k.qualifier == t.equity for k in slot_keys])))
    for j, t in enumerate(hedge_trades):
        if t.kind == "irs" and abs(t.params["maturity"] - float(mkts[-1].time) - 10.0) < 1e-9:
            targets.append((j, np.array([k.risk_type == "GIRR_DELTA" and k.qualifier == t.currency for k in slot_keys])))
    h_naive = naive_hedges(x_last, hx, targets)
    naive_capital = float(engine.capital(x_last + h_naive @ hx))
    res = optimise_hedges(engine, x_last, hx, costs, hurdle=cfg.hurdle_rate, steps=cfg.optimiser_steps, scale=scale)
    hedges = pd.DataFrame(
        {
            "instrument": [t.description.replace(" (hedge)", "") for t in hedge_trades],
            "unit": ["1m notional" if t.kind in ("irs", "swaption") else "1 contract" for t in hedge_trades],
            "naive_amount": h_naive,
            "optimal_amount": res.amounts,
            "unit_cost_eur": costs,
        }
    )

    trade_info = pd.DataFrame(
        [{"trade_id": t.trade_id, "desk": t.desk, "kind": t.kind, "description": t.description, "booked_day": t.booked_day}
         for t in books[-1].trades]
    ).set_index("trade_id")

    return RunResult(
        config=cfg, path=path, dates=dates, books=books, sens=sens_now, universe=universe, engine=engine,
        daily=daily, explains=explains, euler_trades=euler_trades, euler_types=euler_types,
        euler_buckets=euler_buckets, final_breakdown=final_breakdown, hedges=hedges, hedge_result=res,
        naive_capital=naive_capital, big_trade_id=big_trade_id, trade_info=trade_info, market_info=market_info,
    )
