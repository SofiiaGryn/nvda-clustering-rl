import os
import yfinance as yf
import pandas as pd
import numpy as np

NON_FEATURE_COLS = ['Close', 'High', 'Low', 'Open', 'Volume', 'rvol']

def download_data_to_csv(ticker, start="2010-01-01", interval="1d", out_dir="data"):
    """
    Downloads daily data for each ticker and saves it as its own CSV file
    inside `out_dir`, named like 'aapl.csv'.

    Parameters
    ----------
    tickers : list of str
        e.g. ["AAPL", "MSFT", "GOOGL"]
    start : str
        Start date in 'YYYY-MM-DD' format.
    interval : str
        Data granularity (default "1d" for daily).
    out_dir : str
        Directory to save the CSV files into. Created if it doesn't exist.
    """
    os.makedirs(out_dir, exist_ok=True)

    print(f"Downloading {ticker}...")
    df = yf.download(ticker, start=start, interval=interval, auto_adjust=True)

    if df.empty:
        print(f"No data returned for {ticker}, skipping.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    filename = f"{ticker.lower()}.csv"
    filepath = os.path.join(out_dir, filename)
    df.to_csv(filepath)
    print(f" Saved to {filepath}")

    print("Done.")

def basic_check(df):
    print(f"Null values: {df.isna().sum()}")
    print(f"Duplicated values: {df.duplicated().sum()}")
    print(f"Df's shape: {df.shape}")

def add_features(df):
    """Engineer regime features for a single ticker. All features are causal (use data up to day t only)."""
    df = df.sort_values("Date").reset_index(drop=True).copy()
    df = df.set_index("Date")

    df["log_ret"] = np.log(df["Close"] / df["Close"].shift(1))

    # Volatility level and change
    df["log_vol_21"] = np.log(df["log_ret"].rolling(21).std() * np.sqrt(252))
    df["log_vol_ratio"] = np.log(df["log_ret"].rolling(5).std() / df["log_ret"].rolling(63).std())

    # Trend
    ema200 = df["Close"].ewm(span=200, adjust=False, min_periods=200).mean()
    df["dist_ema200"] = df["Close"] / ema200 - 1

    # Activity
    median_vol = df["Volume"].rolling(20).median()
    df["rvol"] = df["Volume"] / median_vol
    df["log_rvol_5"] = np.log(df["rvol"].replace(0, np.nan)).rolling(5).mean()

    n_before = len(df)
    df = df.dropna()
    n_dropped = n_before - len(df)
    print(f"Dropped {n_dropped} rows with NaN values ({n_dropped / n_before:.1%} of {n_before}). "
          f"{len(df)} rows remain.")

    return df

def get_feature_cols(df):
    """Everything in the frame that is a legitimate model input."""
    return [c for c in df.columns if c not in NON_FEATURE_COLS]

def run_pipeline(df):
    basic_check(df)
    df = add_features(df)
    features = get_feature_cols(df)
    return df[features], features
