# FRTB-SA Engine

**A differentiable implementation of the FRTB standardised approach (sensitivities-based method, BCBS MAR21) in JAX, with exact Euler capital attribution, an explanation of every daily capital move, and capital-optimal hedging.**

[![CI](https://github.com/clement7cr/frtb-sa-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/clement7cr/frtb-sa-engine/actions/workflows/ci.yml) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![jax](https://img.shields.io/badge/JAX-autodiff-orange) ![data](https://img.shields.io/badge/market%20data-LSEG-1f6feb) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

The EU applies the FRTB market-risk capital rules from **1 January 2027**. From then on, every market-risk team has to answer three questions about the standardised approach, every day:

1. **How much capital does the book consume?** Computing it correctly is the easy part.
2. **Which trades and risk factors consume it?** Allocating it needs a method whose pieces add up.
3. **Why did it change since yesterday, and how could it be reduced?** This is where analysts spend their time.

This repository answers all three with one idea: **write the regulatory formula in an automatic-differentiation framework**. The gradient of the capital with respect to every sensitivity then comes for free, and three tools follow from it:

| Gradient-based tool | What it gives the desk |
|---|---|
| **Euler allocation** | each trade's contribution to capital; contributions add up *exactly* to the total |
| **Integrated gradients** | the day-over-day capital change split by risk factor and by trade |
| **Gradient descent** | the hedge that minimises *cost of capital + transaction costs* |

The pricers are also written in JAX, so the MAR21 sensitivities themselves are computed by **adjoint algorithmic differentiation (AAD)**: one reverse pass per trade gives all its deltas and vegas.

## Headline results (simulated desk, 60 business days, seed 7)

| | |
|---|---|
| Book | 113 trades: index and single-name equity options, stocks, forwards; EUR / USD swaps and swaptions |
| Risk factors | 101 regulatory inputs over GIRR, equity and FX (delta, vega, curvature) |
| Capital | EUR 38.7m on the first day → EUR 96.6m on day 60 (binding correlation scenario: *low*) |
| Euler check | sum of trade contributions − capital = 3 × 10⁻⁸ EUR |
| Capital-optimal hedge | **−69%** (96.6m → 30.0m) vs **−13%** for the textbook delta + DV01 hedge |

![capital timeline](docs/figures/capital_timeline.png)

## 1. The capital engine

Implemented exactly as in MAR21.4 to MAR21.7, for the three correlation scenarios:

$$
WS_k = RW_k\,s_k, \qquad K_b = \sqrt{\max\Big(0,\ \sum_k WS_k^2 + \sum_{k\ne l}\rho_{kl}\,WS_k\,WS_l\Big)}
$$

$$
\text{charge} = \sqrt{\sum_b K_b^2 + \sum_{b\ne c}\gamma_{bc}\,S_b\,S_c}\quad\text{(alternative } S_b \text{ if negative)}, \qquad \text{capital} = \max_{\text{low, medium, high}} \sum_{\text{risk classes}} \text{charges}
$$

Curvature follows MAR21.5: CVR⁺ and CVR⁻ from full revaluation, the ψ function, side selection with its tie rule, and squared correlations.

| Scope | Implemented |
|---|---|
| GIRR | delta (10 tenors, √2 reduction for specified currencies), vega (option × underlying maturity), curvature (parallel ±1.7%) |
| Equity | delta (13 buckets, including the "other sector" bucket), vega (5 option maturities), curvature (± delta RW) |
| FX | delta (15%, √2 reduction for specified pairs) |
| Scenarios | low / medium / high correlations, curvature correlations squared before the scenario |
| Not yet | CSR, commodity, inflation and cross-currency basis, equity repo, FX vega / curvature, DRC, RRAO |

**Validation.** The vectorised JAX engine is checked against a **second, independent implementation** written with plain loops (`capital/reference.py`), on random portfolios across every risk class and scenario. They agree to machine precision. Regulatory edge cases have their own hand-computed tests: the alternative specification, the bucket-11 simple sum, ψ, curvature side selection, and the worked example of the methodology.

**Use it with your own sensitivities.** The engine reads a flat CRIF-style file (`TradeID, RiskType, Qualifier, Bucket, Label1, Label2, Amount`):

```
$ frtb-sa capital --sens examples/sample_sensitivities.csv
SBM charges by correlation scenario (EUR):
                  low     medium       high
EQ_CURV     1600000.0  1600000.0  1600000.0
EQ_DELTA    1245943.0  1234757.0  1223468.0
EQ_VEGA     2089762.0  2094941.0  2100107.0
FX_DELTA      26517.0    26517.0    26517.0
GIRR_DELTA  3233175.0  3041704.0  2837341.0
TOTAL       8195398.0  7997919.0  7787433.0

Capital = 8,195,397.51 EUR (binding scenario: low)
Independent reference implementation: 8,195,397.51 EUR (difference 0.00e+00)
```

Note that the **low** correlation scenario binds: the book is long EUR rates and short USD rates, and a lower cross-currency correlation removes part of that offset.

## 2. Sensitivities by AAD

The market data lives exactly on the MAR21 vertices (GIRR tenors, vega option and underlying maturities). The gradient of a price with respect to the market therefore *is* the regulatory sensitivity, and linear interpolation automatically splits it between the two neighbouring vertices, which is the mapping the regulation requires.

| Risk type | MAR21 definition | Computed as |
|---|---|---|
| GIRR delta | (V(r + 1bp) − V(r)) / 0.0001 | ∂V/∂r_t |
| Equity delta | (V(1.01 S) − V(S)) / 0.01 | S ∂V/∂S |
| FX delta | (V(1.01 FX) − V(FX)) / 0.01 | FX ∂V/∂FX |
| Vega | vega × implied vol | ∂V/∂σ_k × σ_impl |
| Curvature | −(V(x ± RW) − V(x) ∓ RW s) | full revaluation |

Each one is tested against the literal bump of the regulation.

## 3. Who consumes the capital: Euler allocation

The SBM capital is **positively homogeneous of degree 1**: doubling every position doubles the capital. Every building block (linear risk weights, the square root of a quadratic form, max, min, ψ) preserves this property. Euler's theorem then gives an exact decomposition:

$$
C(x) = \sum_j x_j\,\frac{\partial C}{\partial x_j} \qquad\Longrightarrow\qquad C = \sum_{\text{trades } i} X_i \cdot \nabla C
$$

![euler](docs/figures/euler_trades.png)

The large client trade (a sold SX5E put) consumes **EUR 24.9m, about a quarter of the desk's capital**. The EUR DV01-hedge swap *releases* EUR 19.2m. A naive standalone allocation, where each trade's capital is computed alone, would charge the hedge capital instead of crediting it.

## 4. Why did the capital move: integrated gradients

Each daily change is first split the way a desk would split it: **position effect** (new and closed trades, at yesterday's market) versus **market effect** (same book, market moves). Each effect is then attributed to risk factors and trades along the straight path between the two input vectors:

$$
C(b) - C(a) = \sum_j (b_j - a_j)\int_0^1 \frac{\partial C}{\partial x_j}\big(a + \alpha(b-a)\big)\,d\alpha
$$

This is the Aumann-Shapley allocation, known in machine learning as *integrated gradients*.

![big trade](docs/figures/explain_big_trade.png)

On the day of the large client trade, capital rises by EUR 28.5m. EUR 28.7m comes from the trade itself: **+13.1m equity vega, +8.8m equity delta, +6.6m equity curvature**. Market moves contribute −0.2m.

![stress day](docs/figures/explain_stress_day.png)

On the stress day (equities about −6%, implied vols up about 10 points), capital rises by EUR 9.3m with no new trade. The detail is not intuitive: **equity vega adds 9.8m, but equity curvature falls by 2.8m**. Higher implied volatility smooths the options' price curve, which shrinks their non-linear loss under the ±15% curvature shock (for a short 6M ATM put, a +10-point vol move cuts the CVR by about a third).

**A property of the regulation that this tool reveals.** The SBM capital is *not continuous*. In each curvature bucket, the regulation keeps the sum of CVR of the side (up or down) with the larger K_b. When the two K_b cross, S_b jumps from ΣCVR⁺ to ΣCVR⁻ and, through the cross-bucket term, so does the capital. A jump has no gradient, so no attribution method can assign it to a risk factor. The engine reports it separately as the **formula jump**: it was non-zero on 10 of the 60 days, at most EUR 87k.

## 5. What would reduce it: capital-optimal hedging

With 18 candidate hedges (swaps, forwards, two SX5E options, an ATM EUR swaption straddle), Adam minimises

$$
f(h) = 10\% \times C(x + H^\top h) + \sum_j c_j\,|h_j|
$$

that is, one year of cost of capital at a 10% hurdle rate, plus the half bid-ask cost of each hedge.

![hedging](docs/figures/hedging.png)

| Hedge | Textbook | Capital-optimal |
|---|---|---|
| SX5E 6M 90% put (contracts) | 0 | **+7,475** |
| SX5E 1Y ATM call (contracts) | 0 | **+5,119** |
| EUR 1Y×10Y ATM payer / receiver (EUR m) | 0 / 0 | +58 / +77 |
| SX5E 1Y forward (contracts) | −1,517 | −3,013 |
| EUR 10Y receiver swap (EUR m) | −185 | +119 |

* **The textbook hedge** (neutralise each equity delta with forwards and each currency's DV01 with a 10Y swap) only reduces capital by 13%. The capital is dominated by vega and curvature, which linear instruments cannot remove.
* **The optimiser rediscovers the trader's intuition: buy back puts close to the ones sold to the client.** It adds calls and a swaption straddle to offset vega and curvature, and it re-allocates the rates hedge across the curve.
* The result: −69% capital for EUR 1.15m of one-off transaction costs, against an annual cost-of-capital saving of about EUR 6.7m.

The objective is non-convex and non-smooth, so this is a good hedge, not a certified global optimum.

## 6. On real market data (LSEG)

```bash
python scripts/lseg_vols.py data/raw/lseg_quant_pack.csv.gz data/raw     # licensed export -> two CSV files
frtb-sa run --market-data data/raw/refinitiv_compact.csv \
            --implied-vols data/raw/implied_vols.csv --swaption-vols data/raw/swaption_vols.csv
```

The same desk is revalued on the real markets of the last 61 trading days of an LSEG export, here 9 September to
2 December 2026. The data is licensed and is never committed.

| Field | Source |
|---|---|
| EUR and USD zero curves | €STR OIS and SOFR OIS par rates, bootstrapped |
| FX | EUR= |
| Index and single-name spots | .STOXX50E, .FCHI, BNP Paribas, Société Générale, TotalEnergies, Orange, Carrefour |
| Equity implied vols | LSEG volatility surfaces, at the money, one term structure per name and per day |
| Swaption normal vols | LSEG EUR and USD ATM matrices (expiry x tenor) |

| Real-market run (book generated with seed 7) | EUR |
|---|---:|
| Capital, last day | 41,294,622 |
| After the textbook hedge (delta with forwards, DV01 with 10y swaps) | 35,560,804 (−14%) |
| After the capital-optimal hedge | 15,961,402 (−61%) |

**What the real vols changed.** A first version had no implied vols for the single names and no swaption vols. It used
proxies: VSTOXX scaled by a realised-vol ratio, and the realised vol of swap rates. The proxies still run when the two
files are missing, which makes the comparison possible:

| Last day, EUR | Proxy vols | Real vols | Change |
|---|---:|---:|---:|
| Total capital | 42,423,258 | 41,294,622 | −2.7% |
| Rates vega | 4,472,031 | 5,844,660 | +30.7% |
| Rates curvature | 3,561,646 | 2,490,776 | −30.1% |
| Equity delta | 7,027,160 | 5,916,105 | −15.8% |
| Equity vega | 7,742,160 | 6,924,647 | −10.6% |
| Equity curvature | 8,762,592 | 9,292,210 | +6.0% |

The total looks right for the wrong reason: errors of 30% on two components offset each other. Over the 61 days the
proxy overstates capital by 1% to 9%. **A proxy must be validated per risk class, never on the total.**

One approximation remains, and the run prints it: the fictitious small cap follows the CAC 40, with its vol scaled by a
realised-vol ratio. The loader is tested on synthetic files in the same format, because the licensed files are never in the
repository.

## Quick start

```bash
git clone https://github.com/clement7cr/frtb-sa-engine && cd frtb-sa-engine
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                                                    # 43 tests, about 1 min (JAX compilation)
frtb-sa capital --sens examples/sample_sensitivities.csv     # capital + Euler from a sensitivity file
frtb-sa run --seed 7 --days 60 --figures docs/figures        # the full simulated desk, about 1.5 min
```

`frtb-sa run` writes to `outputs/run/`:

| File | Content |
|---|---|
| `daily_capital.csv` | capital, binding scenario, charge per risk class, position / market effect, formula jump |
| `sensitivities_last_day.csv` | all MAR21 sensitivities of the book, CRIF-style |
| `euler_by_trade.csv`, `euler_by_risk_type.csv`, `euler_by_bucket.csv` | capital allocation |
| `explain_stress_day*.csv`, `explain_big_trade_day*.csv` | capital change by risk class and by trade |
| `hedges.csv`, `summary.json` | hedge amounts (textbook vs optimal) and a run summary |

## Repository layout

```
src/frtb_sa/
├── regulation/params.py      every MAR21 parameter, with paragraph references
├── regulation/risk_factors.py  sensitivity file format (CRIF-style)
├── capital/structure.py      correlation / bucket matrices for the three scenarios
├── capital/engine.py         differentiable SBM capital (JAX)
├── capital/reference.py      independent loop implementation used for validation
├── market/                   market data on the regulatory vertices, simulation, LSEG loader
├── instruments/pricers.py    JAX pricers: equity options and forwards, swaps, swaptions
├── sensitivities/sbm.py      MAR21 sensitivities by AAD + curvature by full revaluation
├── attribution/              Euler allocation, integrated-gradients explain, hedge optimiser
├── portfolio/                trades, book generation, daily trade flow
├── pipeline.py, cli.py       end-to-end run and command line
tests/                        43 tests: parameters, hand-computed cases, JAX vs reference, AAD vs bumps, LSEG loader
docs/METHODOLOGY_FR.md        step-by-step derivations (French)
examples/sample_sensitivities.csv
```

## Interpretation choices and limitations

* **GIRR curvature shift**: 1.7% without the √2 reduction. This is the conservative reading of MAR21.99; it can be changed in `RegulatoryConfig`.
* **Curvature scope**: only instruments with optionality, as MAR21 requires by default. Equity curvature in the "other sector" bucket 11 raises an explicit error rather than guessing.
* **Smile dynamics**: equity curvature shocks move the smile with the spot (sticky moneyness), consistently with the delta.
* **Pricing simplifications**: single-curve swaps with the floating leg at par, Bachelier swaptions, Black-Scholes equity options with a parametric skew. None of them changes the capital mechanics.
* **Data**: the positions are synthetic. The market is simulated by default, or real (LSEG, section 6), with one proxy left for the fictitious small cap. The engine itself is data-agnostic: feed it any CRIF-style file.
* **EU specifics**: CRR3 transposes MAR21 and adds temporary adjustments from 2027. Check local parameters before any regulatory use. This is a portfolio project, not a validated regulatory engine.

## Related projects

- [`pnl-explain-engine`](https://github.com/clement7cr/pnl-explain-engine): daily PnL explain, operational-break detection and the FRTB P&L attribution test.
- [`risk-copilot`](https://github.com/clement7cr/risk-copilot): an AI analyst copilot that calls both engines as read-only tools. It uses this engine to compute the capital of the PnL engine's book, so that a booking error shows up in the PnL *and* in the capital.

**Standardised against internal model.** `pnl-explain-engine` now computes the FRTB internal-model (IMA) capital of its book, and `risk-copilot` compares it with this engine's standardised capital on 4 books × 4 real-market dates: the internal model is 0.96 × SA in the median, from 0.53 to 1.78 ([details](https://github.com/clement7cr/risk-copilot#frtb-capital-standardised-approach-against-internal-model)).

## Methodology

The derivations, in French, are in [docs/METHODOLOGY_FR.md](docs/METHODOLOGY_FR.md): the SBM formulas with a fully worked example, why the capital is homogeneous, Euler's theorem, integrated gradients and the curvature discontinuity, AAD vs bump-and-reprice, the hedge objective, and likely interview questions.
