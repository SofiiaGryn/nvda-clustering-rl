from hmmlearn.hmm import GaussianHMM
import numpy as np
from scipy.stats import multivariate_normal
from scipy.special import logsumexp
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def fit_hmm(X, k, n_tries=10):
    best_model, best_score = None, -np.inf
    for seed in range(n_tries):
        model = GaussianHMM(n_components=k, covariance_type="full",
                            n_iter=500, random_state=seed)
        model.fit(X)
        score = model.score(X)
        if score > best_score:
            best_model, best_score = model, score
    return best_model


def forward_filter(model, X):
    """P(regime on day t | data up to day t). Uses no future information."""
    K = model.n_components #nb of components
    log_B = np.column_stack([
        multivariate_normal(model.means_[k], model.covars_[k]).logpdf(X)
        for k in range(K)
    ]) #the score of every day under each regime's curve.                                      
    log_A = np.log(model.transmat_ + 1e-12)  # transition probabilities
    log_alpha = np.zeros_like(log_B) #full belief table for all data

    la = np.log(model.startprob_ + 1e-12) + log_B[0] #scratch variable for 1 day
    log_alpha[0] = la - logsumexp(la) 
    for t in range(1, len(X)):
        # yesterday's beliefs → today's prior (via transition matrix) → update with today's data
        la = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0) + log_B[t] # logsumexp - convert logs to real numbers, sum them, convert them back to logs
        log_alpha[t] = la - logsumexp(la)          # normalize so probabilities sum to 1
    return np.exp(log_alpha)

def plot_regimes(data, K, end=None, split_date=None, split_label="Train / val split",
                 title="NVDA price colored by HMM regime"):
    colors = ["seagreen", "orange", "firebrick"]       # calm → turbulent; extend if K > 3
    data = data.loc[:end].copy()
    data["growth"] = np.exp(data["log_ret"].cumsum())

    fig, ax = plt.subplots(figsize=(14, 5))
    for k in range(K):
        mask = data["regime"] == k
        ax.scatter(data.index[mask], data["growth"][mask],
                   s=2, color=colors[k], label=f"Regime {k}")

    if split_date is not None:
        ax.axvline(split_date, color="black", linestyle="--", linewidth=1, label=split_label)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title(title)
    ax.set_ylabel("Price (log scale)")
    ax.grid(alpha=0.3)
    ax.legend(markerscale=5)
    plt.tight_layout()
    plt.show()