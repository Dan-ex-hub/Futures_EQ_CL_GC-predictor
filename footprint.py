"""
footprint.py — Futures Edition: Real Delta from Databento Tick Data

REQUIRES:
  pip install pyarrow  (for reading .parquet files)

The key difference from forex:
  Futures trades on CME have a 'side' field per tick:
    A = aggressor bought (hit the ask) = buying pressure
    B = aggressor sold  (hit the bid)  = selling pressure
  true_delta = sum(ask_volume) - sum(bid_volume) per candle
  This is REAL delta — not an approximation.
"""

import os
import glob
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

FUTURES_PAIR_MAP = {
    'GC=F': 'GC',
    'ES=F': 'ES',
    'NQ=F': 'NQ',
    'CL=F': 'CL',
}


# ── Load Tick Data ────────────────────────────────────────────────────
def load_tick_data(pair, years=None):
    """
    Load Databento tick parquet files for a pair.
    side: 'A' = ask aggressor (buyer), 'B' = bid aggressor (seller)
    """
    symbol  = FUTURES_PAIR_MAP.get(pair, pair.replace('=F',''))
    pattern = os.path.join(DATA_DIR, f'{symbol}_ticks_*.parquet')
    files   = sorted(glob.glob(pattern))

    if not files:
        print(f"  WARNING: No tick files found for {symbol} in {DATA_DIR}")
        return pd.DataFrame()

    if years is not None:
        files = [f for f in files if any(str(y) in f for y in years)]

    chunks = []
    for fpath in files:
        try:
            df = pd.read_parquet(fpath)
            chunks.append(df)
            print(f"  Loaded {os.path.basename(fpath)}: {len(df):,} ticks")
        except Exception as e:
            print(f"  WARNING: Failed to load {fpath}: {e}")
            if 'pyarrow' in str(e).lower() or 'fastparquet' in str(e).lower():
                print("  FIX: Run:  pip install pyarrow")

    if not chunks:
        return pd.DataFrame()

    combined = pd.concat(chunks)

    # Normalise timestamp index
    ts_col = None
    for c in combined.columns:
        if 'ts_event' in c.lower() or ('time' in c.lower() and 'ts_event' not in c.lower()):
            ts_col = c
            break
    if ts_col:
        combined.index = pd.to_datetime(combined[ts_col], utc=True)
    else:
        combined.index = pd.to_datetime(combined.index, utc=True)
    combined.index.name = 'Datetime'

    # Normalise column names
    rename = {}
    for c in combined.columns:
        if c.lower() == 'side'  and c != 'side':  rename[c] = 'side'
        if c.lower() == 'price' and c != 'price': rename[c] = 'price'
        if c.lower() == 'size'  and c != 'size':  rename[c] = 'size'
    if rename:
        combined = combined.rename(columns=rename)

    return combined.sort_index()


# ── COMPONENT 1: True Delta ───────────────────────────────────────────
def calc_true_delta(df_ticks, resample_tf='1h'):
    """
    Real Ask-Bid volume delta per candle.
    side='A' → buyer initiated, side='B' → seller initiated.
    """
    if df_ticks.empty or 'side' not in df_ticks.columns:
        return pd.DataFrame()

    df = df_ticks.copy()
    df['ask_vol'] = df['size'].where(df['side'].str.upper() == 'A', 0)
    df['bid_vol'] = df['size'].where(df['side'].str.upper() == 'B', 0)

    grouped = df.resample(resample_tf).agg(
        ask_volume=('ask_vol', 'sum'),
        bid_volume=('bid_vol', 'sum'),
    )
    grouped['true_delta']      = grouped['ask_volume'] - grouped['bid_volume']
    grouped['imbalance_ratio'] = (
        grouped['ask_volume'] / grouped['bid_volume'].replace(0, 1)
    ).clip(0, 10)
    return grouped


# ── COMPONENT 2: Absorption Score ────────────────────────────────────
def calc_absorption_score(df_ticks, resample_tf='1h'):
    """
    Volume concentration at a single price level per candle.
    High = institutional limit orders absorbing market orders.
    """
    if df_ticks.empty or 'price' not in df_ticks.columns:
        return pd.Series(dtype=float)

    df = df_ticks.copy()
    df['price_level'] = (df['price'] * 10).round() / 10

    vol_by_level = df.groupby(
        [pd.Grouper(freq=resample_tf), 'price_level']
    )['size'].sum()

    max_vol  = vol_by_level.groupby(level=0).max()
    mean_vol = vol_by_level.groupby(level=0).mean()

    absorption = (max_vol / mean_vol.replace(0, 1)).clip(0, 10)
    absorption.name = 'absorption_score'
    return absorption


# ── COMPONENT 3: VWAP Deviation ──────────────────────────────────────
def calc_vwap_deviation(df_ohlcv):
    """
    Distance of Close from session-anchored VWAP in ATR units.
    Uses real futures volume — reliable unlike forex approximation.
    """
    df  = df_ohlcv.copy()

    if 'vwap' not in df.columns:
        tp     = (df['High'] + df['Low'] + df['Close']) / 3
        tp_vol = tp * df['Volume']
        dates  = df.index.date
        cum_tp = pd.Series(0.0, index=df.index)
        cum_v  = pd.Series(0.0, index=df.index)
        for d in set(dates):
            m = (dates == d)
            cum_tp[m] = tp_vol[m].cumsum().values
            cum_v[m]  = df.loc[m, 'Volume'].cumsum().values
        df['vwap'] = cum_tp / cum_v.replace(0, np.nan)

    atr = df['ATR_14'] if 'ATR_14' in df.columns else (df['High'] - df['Low']).rolling(14).mean()
    vwap_dev = (df['Close'] - df['vwap']) / atr.replace(0, np.nan)
    vwap_dev.name = 'vwap_deviation'
    return vwap_dev.fillna(0)


# ── COMPONENT 4: POC Distance ────────────────────────────────────────
def calc_poc_distance(df_ticks, df_ohlcv, resample_tf='1h'):
    """Distance from Point of Control (highest volume price level) in ATR units."""
    if df_ticks.empty or 'price' not in df_ticks.columns:
        return pd.Series(0.0, index=df_ohlcv.index, name='poc_distance_atr')

    df = df_ticks.copy()
    df['price_level'] = (df['price'] * 10).round() / 10
    vol_by_level = df.groupby([pd.Grouper(freq=resample_tf), 'price_level'])['size'].sum()

    poc_prices = vol_by_level.groupby(level=0).idxmax()
    poc_prices = poc_prices.apply(lambda x: x[1] if isinstance(x, tuple) else np.nan)

    poc_aligned = poc_prices.reindex(df_ohlcv.index, method='ffill').fillna(
        df_ohlcv['Close'].mean()
    )
    atr     = df_ohlcv['ATR_14'] if 'ATR_14' in df_ohlcv.columns else \
              (df_ohlcv['High'] - df_ohlcv['Low']).rolling(14).mean()
    poc_dist = (df_ohlcv['Close'] - poc_aligned).abs() / atr.replace(0, np.nan)
    poc_dist.name = 'poc_distance_atr'
    return poc_dist.fillna(0)


# ── COMPONENT 5: Volume Cluster Score ────────────────────────────────
def calc_volume_cluster(df_ticks, df_ohlcv, resample_tf='1h'):
    """Volume at price level relative to session average."""
    if df_ticks.empty or 'price' not in df_ticks.columns:
        return pd.Series(0.0, index=df_ohlcv.index, name='volume_cluster_score')

    df = df_ticks.copy()
    df['price_level'] = (df['price'] * 10).round() / 10
    vol_by_level = df.groupby([pd.Grouper(freq=resample_tf), 'price_level'])['size'].sum()

    max_vol  = vol_by_level.groupby(level=0).max()
    mean_vol = vol_by_level.groupby(level=0).mean()
    cluster  = (max_vol / mean_vol.replace(0, 1)).clip(0, 10)
    cluster.name = 'volume_cluster_score'
    return cluster.reindex(df_ohlcv.index, method='ffill').fillna(1.0)


# ── COMPONENT 6: Delta Divergence ────────────────────────────────────
def calc_delta_divergence(delta_series, ohlcv_df, lookback=3):
    """
    1 = bearish divergence (price HH but delta lower — distribution)
   -1 = bullish divergence (price LL but delta higher — accumulation)
    0 = no divergence
    """
    result = pd.Series(0, index=ohlcv_df.index, name='delta_divergence')
    delta  = delta_series.reindex(ohlcv_df.index, method='ffill').fillna(0)

    for i in range(lookback, len(ohlcv_df)):
        curr_high  = ohlcv_df['High'].iloc[i]
        prev_high  = ohlcv_df['High'].iloc[i-lookback:i].max()
        curr_low   = ohlcv_df['Low'].iloc[i]
        prev_low   = ohlcv_df['Low'].iloc[i-lookback:i].min()
        curr_delta = delta.iloc[i]
        prev_delta = delta.iloc[i-lookback:i].mean()

        if curr_high > prev_high and curr_delta < prev_delta:
            result.iloc[i] = 1
        elif curr_low < prev_low and curr_delta > prev_delta:
            result.iloc[i] = -1

    return result


# ── MASTER FUNCTION ───────────────────────────────────────────────────
def get_all_delta_features(pair, df_ohlcv_1h, years=None, resample_tf='1h'):
    """
    Called by feature_engineer.py for each pair.
    Returns DataFrame with 7 order-flow columns aligned to df_ohlcv_1h.index.
    Falls back to zeros if tick data is unavailable.
    """
    out_cols = ['true_delta','imbalance_ratio','absorption_score',
                'vwap_deviation','poc_distance_atr','volume_cluster_score','delta_divergence']
    empty = pd.DataFrame(0.0, index=df_ohlcv_1h.index, columns=out_cols)

    print(f"  Loading tick data for {pair}...")
    df_ticks = load_tick_data(pair, years=years)

    if df_ticks.empty:
        print(f"  WARNING: No tick data for {pair}. Order-flow features = 0.")
        # Still compute VWAP deviation — only needs OHLCV
        empty['vwap_deviation'] = calc_vwap_deviation(df_ohlcv_1h).reindex(
            df_ohlcv_1h.index).fillna(0)
        return empty

    print(f"  Computing order-flow features from {len(df_ticks):,} ticks...")

    delta_df       = calc_true_delta(df_ticks, resample_tf=resample_tf)
    true_delta_s   = delta_df['true_delta'].reindex(df_ohlcv_1h.index, method='ffill').fillna(0)
    imbalance_s    = delta_df['imbalance_ratio'].reindex(df_ohlcv_1h.index, method='ffill').fillna(1)
    absorb_s       = calc_absorption_score(df_ticks, resample_tf=resample_tf)
    absorb_s       = absorb_s.reindex(df_ohlcv_1h.index, method='ffill').fillna(1)
    vwap_s         = calc_vwap_deviation(df_ohlcv_1h)
    poc_s          = calc_poc_distance(df_ticks, df_ohlcv_1h, resample_tf=resample_tf)
    cluster_s      = calc_volume_cluster(df_ticks, df_ohlcv_1h, resample_tf=resample_tf)
    div_s          = calc_delta_divergence(true_delta_s, df_ohlcv_1h)

    return pd.DataFrame({
        'true_delta':           true_delta_s,
        'imbalance_ratio':      imbalance_s,
        'absorption_score':     absorb_s,
        'vwap_deviation':       vwap_s,
        'poc_distance_atr':     poc_s,
        'volume_cluster_score': cluster_s,
        'delta_divergence':     div_s,
    }, index=df_ohlcv_1h.index)


# ── MAIN ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Phase 3: Footprint Delta Engine (Futures)")
    print("=" * 50)

    pair = 'GC=F'
    print(f"\nTesting with {pair}...")

    df_ticks = load_tick_data(pair, years=[2023])

    if df_ticks.empty:
        print("\nNo tick data found.")
        print("Either run data_downloader.py, or install pyarrow:")
        print("  pip install pyarrow")
    else:
        print(f"Tick data: {len(df_ticks):,} trades")
        if 'side' in df_ticks.columns:
            print(f"Side distribution: {df_ticks['side'].value_counts().to_dict()}")

        delta_df = calc_true_delta(df_ticks, resample_tf='1h')
        print(f"\ntrue_delta stats:\n{delta_df['true_delta'].describe().to_string()}")
        print(f"\nimbalance_ratio stats:\n{delta_df['imbalance_ratio'].describe().to_string()}")

        absorb = calc_absorption_score(df_ticks, resample_tf='1h')
        print(f"\nabsorption_score stats:\n{absorb.describe().to_string()}")

        print("\nPhase 3 complete.")
