"""README figures (matplotlib, light theme, colour-blind-safe categorical palette)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
POS, NEG = "#257de0", "#ec4647"
RISK_TYPE_COLORS = {
    "GIRR_DELTA": SERIES[0], "GIRR_VEGA": SERIES[1], "GIRR_CURV": SERIES[2], "EQ_DELTA": SERIES[3],
    "EQ_VEGA": SERIES[4], "EQ_CURV": SERIES[5], "FX_DELTA": SERIES[6],
}
LABELS = {
    "GIRR_DELTA": "GIRR delta", "GIRR_VEGA": "GIRR vega", "GIRR_CURV": "GIRR curvature", "EQ_DELTA": "Equity delta",
    "EQ_VEGA": "Equity vega", "EQ_CURV": "Equity curvature", "FX_DELTA": "FX delta",
}

SHORT = {
    "GIRR_DELTA": "GIRR delta", "GIRR_VEGA": "GIRR vega", "GIRR_CURV": "GIRR curv.", "EQ_DELTA": "EQ delta",
    "EQ_VEGA": "EQ vega", "EQ_CURV": "EQ curv.", "FX_DELTA": "FX delta",
}

plt.rcParams.update(
    {
        "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "xtick.color": TEXT_2, "ytick.color": TEXT_2, "legend.frameon": False,
        "legend.fontsize": 8.5,
    }
)


def _eur(x: float) -> str:
    a = abs(x)
    if a >= 1e6:
        return f"{x / 1e6:,.1f}m"
    if a >= 1e3:
        return f"{x / 1e3:,.0f}k"
    return f"{x:,.0f}"


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_capital_timeline(daily: pd.DataFrame, risk_types: list[str], events: dict[int, str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.9))
    x = np.arange(len(daily))
    bottom = np.zeros(len(daily))
    for rt in risk_types:
        v = daily[rt].to_numpy()
        ax.bar(x, v, bottom=bottom, color=RISK_TYPE_COLORS[rt], width=0.8, label=LABELS[rt], linewidth=0)
        bottom += v
    for day, text in events.items():
        ax.annotate(text, (day, bottom[day]), xytext=(day - 1, bottom[day] + 0.12 * bottom.max()), ha="right",
                    fontsize=8.5, color=TEXT, arrowprops={"arrowstyle": "-", "color": TEXT_2, "lw": 0.8})
    ticks = x[:: max(len(x) // 8, 1)]
    ax.set_xticks(ticks, [daily.index[i].strftime("%d %b") for i in ticks])
    ax.yaxis.set_major_formatter(lambda v, _: _eur(v))
    ax.set_ylim(0, bottom.max() * 1.3)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("SBM capital, EUR")
    ax.set_title("Daily FRTB-SA capital by risk class and measure (binding correlation scenario)")
    ax.legend(loc="upper left", ncol=4)
    _save(fig, path)


def plot_euler_trades(contrib: pd.Series, info: pd.DataFrame, path: Path, n: int = 8) -> None:
    top = contrib.sort_values(ascending=False).head(n)
    bottom = contrib.sort_values().head(n)
    sel = pd.concat([top, bottom.iloc[::-1]])
    labels = [f"{tid}  {info.loc[tid, 'description']}" if tid in info.index else tid for tid in sel.index]
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(sel) + 1.2))
    y = np.arange(len(sel))[::-1]
    ax.barh(y, sel.to_numpy(), color=[POS if v > 0 else NEG for v in sel], height=0.65)
    for yi, v in zip(y, sel.to_numpy(), strict=True):
        ax.text(v + (0.01 if v >= 0 else -0.01) * np.abs(sel).max(), yi, _eur(v), va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color=TEXT)
    ax.set_yticks(y, labels, fontsize=8)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.xaxis.set_major_formatter(lambda v, _: _eur(v))
    lim = np.abs(sel).max() * 1.25
    ax.set_xlim(-lim, lim)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Euler allocation: top {n} capital consumers (blue) and diversifiers (red)")
    ax.set_xlabel("contribution to capital, EUR (contributions of all trades add up to the total)")
    _save(fig, path)


def plot_explain_waterfall(before: float, after: float, position: pd.Series, market: pd.Series, jump: float,
                           title: str, path: Path) -> None:
    steps = [(f"position\n{SHORT[k]}", v) for k, v in position.items() if abs(v) > 1e-6 * max(abs(before), 1)]
    steps += [(f"market\n{SHORT[k]}", v) for k, v in market.items() if abs(v) > 1e-6 * max(abs(before), 1)]
    steps = sorted(steps, key=lambda s: (not s[0].startswith("position"), -abs(s[1])))
    steps = [s for s in steps if abs(s[1]) > 0.005 * abs(after - before) or abs(s[1]) > 0.002 * before][:10]
    steps.append(("formula\njump", jump))
    other = (after - before) - sum(v for _, v in steps)
    if abs(other) > 1.0:
        steps.insert(-1, ("other\nsmall", other))
    levels = np.cumsum([before] + [v for _, v in steps])
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ax.bar(0, before, color="#4d4d4d", width=0.62)
    ax.text(0, before, _eur(before), ha="center", va="bottom", fontsize=8.5, color=TEXT, fontweight="bold")
    span = levels.max() - min(levels.min(), 0)
    for i, (name, v) in enumerate(steps, start=1):
        muted = name.startswith(("formula", "other"))
        ax.bar(i, v, bottom=levels[i - 1], color=MUTED if muted else (POS if v >= 0 else NEG), width=0.62)
        end = levels[i - 1] + v
        label = "0" if abs(v) < 0.5 else _eur(v)
        ax.text(i, end + (0.02 if v >= 0 else -0.02) * span, label, ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=TEXT)
    n = len(steps) + 1
    ax.bar(n, after, color="#4d4d4d", width=0.62)
    ax.text(n, after, _eur(after), ha="center", va="bottom", fontsize=8.5, color=TEXT, fontweight="bold")
    ax.set_xticks(range(n + 1), ["capital\nday before"] + [s[0] for s in steps] + ["capital\ntoday"], fontsize=8)
    lo = min(levels.min(), after) * 0.9
    ax.set_ylim(lo, max(levels.max(), after) * 1.08)
    ax.yaxis.set_major_formatter(lambda v, _: _eur(v))
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
    _save(fig, path)


def plot_hedging(before: float, naive: float, optimal: float, history: np.ndarray, hurdle: float, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    vals = [before, naive, optimal]
    names = ["no hedge", "textbook hedge\n(delta + DV01)", "capital-optimal\n(gradient descent)"]
    ax.bar(range(3), vals, color=[MUTED, MUTED, SERIES[0]], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{_eur(v)}\n({v / before - 1:+.0%})" if i else _eur(v), ha="center", va="bottom", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(3), names)
    ax.yaxis.set_major_formatter(lambda v, _: _eur(v))
    ax.set_ylim(0, before * 1.25)
    ax.grid(axis="x", visible=False)
    ax.set_title("SBM capital on the last day")
    ax = axes[1]
    ax.plot(np.arange(1, len(history) + 1), history, color=SERIES[0], linewidth=1.6)
    ax.set_xscale("log")
    ax.set_xlabel("Adam iteration")
    ax.set_ylabel("objective / initial")
    ax.set_title(f"Objective: {hurdle:.0%} x capital + transaction costs")
    _save(fig, path)
