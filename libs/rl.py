import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ACTIONS = np.array([-1, 0, 1])   # action index 0 = short, 1 = flat, 2 = long
COST = 0.0005                    # 5 bps per unit of position change (flat→long = 1 unit, long→short = 2 units)
K = 3

# Three versions of the agent
STATE_SETS = {
    "no_info":  {"col": None,          "n": 1},  # knows only its own position
    "momentum": {"col": "last_ret_up", "n": 2},  # + whether today was an up day (naive feature)
    "hmm":      {"col": "regime",      "n": K},  # + the HMM regime (our unsupervised feature)
}



def market_states(df, spec):
    """Integer market state for each day of df (0 for every day if the agent gets no market info)."""
    if spec["col"] is None:
        return np.zeros(len(df), dtype=int)
    return df[spec["col"]].to_numpy().astype(int)

def state_index(market_state, prev_pos):
    """Combine (market state, current position) into one row number of the Q-table."""
    return market_state * 3 + (prev_pos + 1)      # prev_pos -1/0/+1 → 0/1/2

def reward(a, prev_pos, next_ret, cost=COST):
    """Position a held from today's close to tomorrow's close, minus the cost of changing position."""
    return a * next_ret - cost * abs(a - prev_pos)


def greedy(q_row):
    """Best action index for one Q-table row. If several actions tie, prefer flat (index 1)."""
    best = np.flatnonzero(q_row == np.max(q_row))
    return 1 if 1 in best else int(best[0]) #return "flat" is there are ties, or just first best choice

def train_q(ret, mstate, n_market, episodes=200, gamma=0.9,
            alpha_start=0.05, alpha_end=0.001, eps_start=1.0, eps_end=0.02,
            cost=COST, seed=0):
    """Tabular Q-learning. One episode = one pass through the training days."""
    rng = np.random.default_rng(seed)
    Q = [[0.0, 0.0, 0.0] for _ in range(n_market * 3)]   
    ret, mstate = list(ret), list(mstate)
    T = len(ret)
    for ep in range(episodes):
        frac = ep / max(episodes - 1, 1)                        
        eps = eps_start + (eps_end - eps_start) * frac         
        alpha = alpha_start + (alpha_end - alpha_start) * frac  
        explore = rng.random(T) < eps                           
        random_a = rng.integers(3, size=T) 

        prev = 0                                                
        s = state_index(mstate[0], prev)
        for t in range(T - 1):
        
            if explore[t]:
                a_i = random_a[t]
            else:
                q = Q[s]
                a_i = 0 if q[0] > q[1] and q[0] > q[2] else (2 if q[2] > q[1] else 1) 
                #short if strictly the best, else long if beats flat, else flat
            a = ACTIONS[a_i]
            # 2. see what happens: reward and next state
            r = reward(a, prev, ret[t + 1], cost)
            s_next = state_index(mstate[t + 1], a)
            # 3. Q-learning update: move Q[s][a] a bit toward  r + gamma * best value of next state
            target = r if t == T - 2 else r + gamma * max(Q[s_next])
            Q[s][a_i] += alpha * (target - Q[s][a_i])
            s, prev = s_next, a
    return np.array(Q)

def run_policy(Q, df, mstate):
    """Follow the learned policy greedily (no exploration) through a period. Returns positions."""
    positions, prev = [], 0
    for t in range(len(df) - 1):                  # last day has no 'tomorrow' to earn
        a = ACTIONS[greedy(Q[state_index(mstate[t], prev)])]
        positions.append(a)
        prev = a
    return np.array(positions)

def backtest(positions, df, cost=COST):
    """Daily PnL of holding positions[t] from close t to close t+1."""
    ret_next = df["ret"].to_numpy()[1:]
    prev = np.r_[0, positions[:-1]]
    gross = positions * ret_next
    costs = cost * np.abs(positions - prev)
    return pd.DataFrame({"position": positions, "gross": gross, "cost": costs,
                         "net": gross - costs}, index=df.index[1:])   # dated by the day the return is earned

def buy_and_hold(df):
    return backtest(np.ones(len(df) - 1, dtype=int), df) #benchmark buy and hold

def metrics(bt):
    net = bt["net"]                                   # daily net return of the strategy
    equity = (1 + net).cumprod()                      # growth of $1 over time
    pos = bt["position"].to_numpy()
    return {
        # required
        "cum_return":    equity.iloc[-1] - 1,                                # cumulative PnL
        "avg_daily_ret": net.mean(),                                         # average return
        "max_drawdown":  (equity / equity.cummax() - 1).min(),               # worst fall from a peak
        "hit_ratio":     (net[pos != 0] > 0).mean() if (pos != 0).any() else np.nan,  # % of days in the market that made money
        "turnover":      np.abs(np.diff(np.r_[0, pos])).mean(),              # average position change per day
        "pct_long":      (pos == 1).mean(),                                  # share of days the agent is long
    }

def evaluate(period, periods, agents, mstates):
    """Metrics of buy & hold and every trained agent on one period ("val" or "test")."""
    df = periods[period]
    rows = [{"agent": "buy_and_hold", "seed": "-", **metrics(buy_and_hold(df))}]
    for (name, seed), Q in agents.items():
        pos = run_policy(Q, df, mstates[name][period])
        rows.append({"agent": name, "seed": seed, **metrics(backtest(pos, df))})
    return pd.DataFrame(rows)

def policy_table(Q, n_market, label):
    """Greedy action for every (market state, current position) combination."""
    names = {-1: "short", 0: "flat", 1: "long"}
    table = pd.DataFrame(index=[f"{label} {m}" for m in range(n_market)],
                         columns=["from short", "from flat", "from long"])
    for m in range(n_market):
        for j, prev in enumerate([-1, 0, 1]):
            table.iloc[m, j] = names[ACTIONS[greedy(Q[state_index(m, prev)])]]
    return table

def plot_equity(period, periods, agents, mstates):
    """Growth of $1 for buy & hold and every trained agent (one line per seed) on one period."""
    colors = {"no_info": "grey", "momentum": "steelblue", "hmm": "darkorange"}
    df = periods[period]
    bh = buy_and_hold(df)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot((1 + bh["net"]).cumprod(), color="black", linewidth=2, label="buy & hold")

    labeled = set()
    for (name, seed), Q in agents.items():
        bt = backtest(run_policy(Q, df, mstates[name][period]), df)
        ax.plot((1 + bt["net"]).cumprod(), color=colors[name], alpha=0.6, linewidth=1,
                label=name if name not in labeled else None)
        labeled.add(name)

    ax.set_yscale("log"); ax.set_ylabel("Growth of $1 (log)")
    ax.set_title(f"{period.capitalize()} period: RL agents (one line per seed) vs buy & hold")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()

def plot_trades(period, periods, agents, mstates, all_data, seed=2, agent="hmm"):
    """Price colored by HMM regime, with one agent's flat/short periods and buy/sell points."""
    df = periods[period]
    pos = run_policy(agents[(agent, seed)], df, mstates[agent][period])
    dates = df.index[:-1]                                         # each position is decided at these closes
    price = np.exp(all_data["log_ret"].cumsum()).loc[df.index]    # same price line as the regime plot

    fig, ax = plt.subplots(figsize=(14, 5))

    # price colored by regime
    regime_colors = ["seagreen", "orange", "firebrick"]
    for k in sorted(df["regime"].unique()):
        m = df["regime"] == k
        ax.scatter(df.index[m], price[m], s=4, color=regime_colors[k], label=f"Regime {k}")

    # shade the days the agent was out of the market (or short)
    ax.fill_between(dates, 0, 1, where=(pos == 0), step="post", color="grey", alpha=0.2,
                    transform=ax.get_xaxis_transform(), label="agent flat")
    ax.fill_between(dates, 0, 1, where=(pos == -1), step="post", color="red", alpha=0.15,
                    transform=ax.get_xaxis_transform(), label="agent short")

    # buy / sell markers
    change = np.diff(np.r_[0, pos])                               # +1 = bought, −1 = sold
    buys, sells = dates[change > 0], dates[change < 0]
    ax.scatter(buys, price.loc[buys], marker="^", s=90, color="black", zorder=3, label="buy")
    ax.scatter(sells, price.loc[sells], marker="v", s=90, color="black", zorder=3, label="sell")

    ax.set_yscale("log"); ax.set_ylabel("Price (log scale)")
    ax.set_title(f"{period.capitalize()} period: HMM regimes and the {agent} agent's trades (seed {seed})")
    ax.legend(markerscale=2, loc="upper left"); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()