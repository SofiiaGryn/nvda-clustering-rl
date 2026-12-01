# Market regimes and reinforcement learning on NVDA

Can an unsupervised view of the market help a trading agent make better decisions?
This project groups NVIDIA (NVDA) trading days into market regimes with a Hidden Markov Model,
then gives those regimes to a simple reinforcement learning agent and checks whether it trades
better than an agent without them, and better than simply buying and holding the stock.

## What was done

**1. Data and features.** Daily NVDA data from 2010 to today, downloaded with `yfinance`.
From prices and volumes we build five features per day: daily log return, 21-day volatility,
volatility ratio (last week vs. last quarter), distance from the 200-day EMA (trend) and
relative volume. The data is split in time: 70% train, 10% validation, 20% test.

**2. Exploratory analysis.** Trend, volatility, return distribution and autocorrelation.
Key observations: returns have fat tails, daily returns have almost no memory, but the *size*
of moves does (volatility clustering), which motivates a regime model.

**3. Market regimes (HMM).** A Gaussian HMM is fit on the training features. We compared
K = 2–6 regimes with BIC and validation log-likelihood and kept **K = 3**: the biggest
out-of-sample improvement, the best generalization, stable fits and interpretable regimes:

| Regime | Description | Volatility | Avg. duration |
|---|---|---|---|
| 0 | calm, steady growth | ~27% | ~68 days |
| 1 | strong uptrend | ~46% | ~74 days |
| 2 | turbulent, below trend | ~57% | ~48 days |

Each day's regime is computed with a **forward filter**, which only uses past data, so the
agent never sees the future.

**4. Trading agent (RL).** Tabular Q-learning. Each day at the close the agent chooses
short, flat or long for the next day, and is rewarded with the next day's return minus a
5 bps fee per unit of position change. Its state is (market information, current position).
To measure the effect of the regimes we train three otherwise identical agents:
`no_info` (no market information), `momentum` (was today an up day?) and `hmm` (today's regime),
each with 5 random seeds. Exploration is ε-greedy (100% → 2%), the learning rate decays
(0.05 → 0.001), γ = 0.9, 200 passes over the training data.

## Results

| Period | | Buy & hold | `no_info` | `momentum` | `hmm` |
|---|---|---|---|---|---|
| Validation (Dec 2021 – Jul 2023) | cumulative return | +61% | +61% | +29% | **+65%** |
| | max drawdown | −64% | −64% | −59% | **−56%** |
| Test (Jul 2023 – Oct 2026) | cumulative return | **+403%** | **+403%** | +283% | +299% |
| | max drawdown | −37% | −37% | −36% | **−35%** |

*Agent results are averages over 5 seeds.*

## Conclusions

- The regimes capture **risk, not direction**: next-week volatility rises clearly from
  regime 0 to regime 2, while next-week returns stay positive in all three.
- The `no_info` agent learns "always long", i.e. buy & hold. The `hmm` agent stays long in
  calm and trending markets and sometimes steps out in the turbulent one.
- That helped a little during the 2022 bear market (validation), but cost return in the
  strong 2023–2026 rally (test), with almost no drawdown benefit. Regimes are detected only
  after volatility has spiked, so exits tend to come late and re-entries miss part of the rebound.
- The seeds disagree on what to do in the turbulent regime, so the learned rule is not very stable.
- On NVDA, regime information changed the agent's behavior without improving returns.
  Its most promising use is **risk control** (e.g. scaling exposure down in turbulent
  regimes, or a risk-penalized reward) rather than market timing.

**Limitations:** one stock, a test period dominated by a strong rally, no borrowing costs
for shorts, and cash earns 0% when flat.

## Project structure

```
project.ipynb        # main notebook: EDA, HMM, RL, results
libs/
  data_config.py     # data download and feature pipeline
  basic_plots.py     # EDA plots
  hmm.py             # HMM fitting, forward filter, regime plots
  rl.py              # environment, Q-learning, backtest, metrics, plots
pyproject.toml       # dependencies

uv.lock
```

## How to run

The project uses [uv](https://docs.astral.sh/uv/).

```bash
git clone <repo-url>
cd <repo-folder>
uv sync                   # creates the environment and installs dependencies
uv run jupyter lab        # or open project.ipynb in VS Code with the .venv kernel
```

Run the notebook from top to bottom. The first cells download the NVDA data into `data/`
(not tracked by git), so an internet connection is needed on the first run.