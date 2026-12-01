import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd

def feature_distributions(data, feature_cols=None, titles=None, reference=None,
                               title="NVDA feature distributions"):
    feature_cols = feature_cols or ["log_vol_21", "log_vol_ratio", "dist_ema200", "log_rvol_5"]
    titles = titles or {
        "log_vol_21":    "21-day realized volatility (annualized, log)",
        "log_vol_ratio": "Volatility ratio (5d / 63d, log)",
        "dist_ema200":   "Distance from 200-day EMA",
        "log_rvol_5":    "Log relative volume (5d avg)",
    }
    reference = reference or {"log_vol_ratio": 0, "dist_ema200": 0, "log_rvol_5": 0}   # "normal" levels

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flat, feature_cols):
        values = data[col]
        ax.hist(values, bins=60, color="steelblue", alpha=0.8, edgecolor="white")
        ax.axvline(values.median(), color="darkorange", linestyle="--",
                   label=f"median = {values.median():.2f}")
        if col in reference:
            ax.axvline(reference[col], color="black", linewidth=1, alpha=0.6,
                       label=f"reference = {reference[col]}")
        ax.set_title(titles.get(col, col))
        ax.set_ylabel("Number of days")
        ax.legend()

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    plt.show()

def trend(data, train, val=None, test=None, only_train=True):
    """Plot NVDA growth of $1 with 50/200-day averages.
    only_train=True  -> training period only (val/test not needed)
    only_train=False -> full history with train/val/test boundaries
    """
    if only_train:
        data = data.loc[:train.index[-1]]
    elif val is None or test is None:
        raise ValueError("val and test are required when only_train=False")

    price = np.exp(data["log_ret"].cumsum())   # growth of $1 from the start of `data`

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(price, color="black", linewidth=1, label="NVDA (growth of $1)")
    ax.plot(price.rolling(50).mean(), linewidth=1, label="50-day average")
    ax.plot(price.rolling(200).mean(), linewidth=1, label="200-day average")

    if not only_train:
        ax.axvline(val.index[0], color="grey", linestyle=":", label="train / val")
        ax.axvline(test.index[0], color="grey", linestyle="--", label="val / test")

    title = "NVDA trend (train only)" if only_train else "NVDA trend (full history)"
    ax.set_yscale("log"); ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)
    plt.show()

def volatility(data, train, val=None, test=None, only_train=True, window=21):
    """Plot rolling annualized volatility of NVDA.
    only_train=True  -> training period only (val/test not needed)
    only_train=False -> full history with train/val/test boundaries
    """
    if only_train:
        data = data.loc[:train.index[-1]]
    elif val is None or test is None:
        raise ValueError("val and test are required when only_train=False")

    vol = data["log_ret"].rolling(window).std() * np.sqrt(252)   # annualized
    med = vol.loc[:train.index[-1]].median()                     # reference level from train only

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(vol, color="firebrick", linewidth=1)
    ax.axhline(med, color="black", linestyle="--", linewidth=1, label=f"train median = {med:.0%}")

    if not only_train:
        ax.axvline(val.index[0], color="grey", linestyle=":", label="train / val")
        ax.axvline(test.index[0], color="grey", linestyle="--", label="val / test")

    period = "train only" if only_train else "full history"



def return_distribution(train, bins=100):
    """Histogram + QQ plot of daily log returns vs a normal distribution (train only)."""
    r = train["log_ret"].dropna()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.hist(r, bins=bins, density=True, alpha=0.6, label="NVDA daily returns")
    x = np.linspace(r.min(), r.max(), 500)
    ax1.plot(x, stats.norm.pdf(x, r.mean(), r.std()), color="red", label="normal, same mean & std")
    ax1.set_title("Daily return distribution (train)"); ax1.legend()
    stats.probplot(r, dist="norm", plot=ax2); ax2.set_title("QQ plot vs normal (train)")
    plt.tight_layout(); plt.show()

    print(f"skew = {r.skew():.2f}   excess kurtosis = {r.kurt():.2f}")
    print(f"days beyond 3 std: {(abs(r - r.mean()) > 3 * r.std()).mean():.2%}  (normal would be 0.27%)")

def autocorrelation(train, max_lag=20):
    """Autocorrelation of returns and |returns| (train only)."""
    r = train["log_ret"].dropna()
    lags = range(1, max_lag + 1)
    ac_ret = [r.autocorr(l) for l in lags]          # do returns predict returns?
    ac_abs = [r.abs().autocorr(l) for l in lags]    # does volatility cluster?
    band = 1.96 / np.sqrt(len(r))                   # ~95% band if there is no autocorrelation

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
    ax1.bar(lags, ac_ret); ax1.set_title("Autocorrelation of returns (train)")
    ax2.bar(lags, ac_abs, color="firebrick"); ax2.set_title("Autocorrelation of |returns| (train)")
    for ax in (ax1, ax2):
        ax.axhline(band, color="grey", linestyle="--"); ax.axhline(-band, color="grey", linestyle="--")
        ax.set_xlabel("lag (days)"); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()


def normality_tests(train, cols=None):
    """Skew, excess kurtosis and tail frequency for each feature (train only)."""
    cols = cols or train.select_dtypes("number").columns
    rows = []
    for c in cols:
        x = train[c].dropna()
        rows.append({
            "feature": c,
            "skew": x.skew(),
            "excess_kurt": x.kurt(),
            "beyond_3std_%": (abs(x - x.mean()) > 3 * x.std()).mean() * 100,   # normal ≈ 0.27%
        })
    return pd.DataFrame(rows).set_index("feature").round(4)

