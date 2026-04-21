"""
liquidity_engine.py — ICT Liquidity & Structure Detection
Detects swings, displacement, FVG, order blocks, AMD phases, and HTF bias.
"""

import numpy as np
import pandas as pd
from ta.volatility import AverageTrueRange


# ── HELPER ────────────────────────────────────────────────────────────
def _normalise_cols(df):
    """Ensure OHLCV columns are Title Case regardless of yfinance version."""
    rename = {}
    for col in df.columns:
        if col.lower() == 'open':   rename[col] = 'Open'
        if col.lower() == 'high':   rename[col] = 'High'
        if col.lower() == 'low':    rename[col] = 'Low'
        if col.lower() == 'close':  rename[col] = 'Close'
        if col.lower() == 'volume': rename[col] = 'Volume'
    return df.rename(columns=rename)


# ── COMPONENT 1: Detect Swings ───────────────────────────────────────
def detect_swings(df, n=3):
    """Detects swing highs and lows over an n-period window."""
    df = _normalise_cols(df)

    highs = df['High'].values
    lows  = df['Low'].values
    is_sh = np.zeros(len(df), dtype=bool)
    is_sl = np.zeros(len(df), dtype=bool)

    for i in range(n, len(df) - n):
        if highs[i] > np.max(highs[i-n:i]) and highs[i] > np.max(highs[i+1:i+n+1]):
            is_sh[i] = True
        if lows[i] < np.min(lows[i-n:i]) and lows[i] < np.min(lows[i+1:i+n+1]):
            is_sl[i] = True

    df['is_swing_high'] = is_sh
    df['is_swing_low']  = is_sl
    return df


# ── COMPONENT 2: Detect Liquidity Pools ─────────────────────────────
def detect_liquidity_pools(df, tol=0.0015):
    """Detects equal highs (BSL) and equal lows (SSL)."""
    df = _normalise_cols(df)
    if 'is_swing_high' not in df.columns:
        df = detect_swings(df)

    df['buy_side_liquidity']  = False
    df['sell_side_liquidity'] = False
    df['pool_level']          = np.nan

    sh_indices = np.where(df['is_swing_high'])[0]
    for i in range(1, len(sh_indices)):
        ci = sh_indices[i]
        ch = df['High'].iloc[ci]
        for j in range(i):
            pi = sh_indices[j]
            ph = df['High'].iloc[pi]
            if ph > 0 and abs(ch - ph) / ph <= tol:
                df.iloc[ci, df.columns.get_loc('buy_side_liquidity')] = True
                df.iloc[ci, df.columns.get_loc('pool_level')]         = max(ch, ph)
                break

    sl_indices = np.where(df['is_swing_low'])[0]
    for i in range(1, len(sl_indices)):
        ci = sl_indices[i]
        cl = df['Low'].iloc[ci]
        for j in range(i):
            pi = sl_indices[j]
            pl = df['Low'].iloc[pi]
            if pl > 0 and abs(cl - pl) / pl <= tol:
                df.iloc[ci, df.columns.get_loc('sell_side_liquidity')] = True
                df.iloc[ci, df.columns.get_loc('pool_level')]          = min(cl, pl)
                break

    return df


# ── COMPONENT 3: Detect Displacement ────────────────────────────────
def detect_displacement(df, atr_mult=1.5):
    """Detects institutional displacement candles using ATR expansion."""
    df = _normalise_cols(df)

    atr_ind = AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close'], window=14)
    df['ATR_14'] = atr_ind.average_true_range()

    candle_range = df['High'] - df['Low']
    safe_atr     = df['ATR_14'].replace(0, np.nan)
    safe_range   = candle_range.replace(0, np.nan)

    df['displacement_strength'] = candle_range / safe_atr
    is_large  = df['displacement_strength'] > atr_mult
    close_pct = (df['Close'] - df['Low']) / safe_range

    df['displacement_bull'] = (is_large & (close_pct >= 0.75)).fillna(False)
    df['displacement_bear'] = (is_large & (close_pct <= 0.25)).fillna(False)
    df['displacement_strength'] = df['displacement_strength'].fillna(0)

    return df


# ── COMPONENT 4: Detect FVG ──────────────────────────────────────────
def detect_fvg(df, tf_label='unknown'):
    """Detects Fair Value Gaps created by displacement candles."""
    df = _normalise_cols(df)
    if 'displacement_bull' not in df.columns:
        df = detect_displacement(df)

    df['fvg_bull_zone'] = None
    df['fvg_bear_zone'] = None
    # Scalar columns for feature extraction
    df['fvg_bull_top']    = np.nan
    df['fvg_bull_bottom'] = np.nan
    df['fvg_bear_top']    = np.nan
    df['fvg_bear_bottom'] = np.nan

    for i in range(1, len(df) - 1):
        # Bullish FVG: gap between candle[i-1] high and candle[i+1] low
        if df['displacement_bull'].iloc[i] and df['High'].iloc[i-1] < df['Low'].iloc[i+1]:
            top = df['Low'].iloc[i+1]
            bot = df['High'].iloc[i-1]
            zone = {'top': top, 'bot': bot, 'tf': tf_label,
                    'status': 'fresh', 'ote_mid': bot + (top - bot) * 0.5}
            df.at[df.index[i], 'fvg_bull_zone']   = zone
            df.at[df.index[i], 'fvg_bull_top']    = top
            df.at[df.index[i], 'fvg_bull_bottom'] = bot

        # Bearish FVG
        if df['displacement_bear'].iloc[i] and df['Low'].iloc[i-1] > df['High'].iloc[i+1]:
            top = df['Low'].iloc[i-1]
            bot = df['High'].iloc[i+1]
            zone = {'top': top, 'bot': bot, 'tf': tf_label,
                    'status': 'fresh', 'ote_mid': bot + (top - bot) * 0.5}
            df.at[df.index[i], 'fvg_bear_zone']   = zone
            df.at[df.index[i], 'fvg_bear_top']    = top
            df.at[df.index[i], 'fvg_bear_bottom'] = bot

    return df


# ── COMPONENT 5: Detect Order Blocks ────────────────────────────────
def detect_order_blocks(df, tf_label='unknown'):
    """Detects Order Blocks — the last opposing candle before a FVG displacement."""
    df = _normalise_cols(df)
    if 'fvg_bull_zone' not in df.columns:
        df = detect_fvg(df, tf_label=tf_label)

    df['ob_bull_zone'] = None
    df['ob_bear_zone'] = None
    # Scalar columns for feature extraction
    df['ob_bull_top']    = np.nan
    df['ob_bull_bottom'] = np.nan
    df['ob_bear_top']    = np.nan
    df['ob_bear_bottom'] = np.nan

    for i in range(1, len(df) - 1):
        # Bullish OB: last bearish candle before a bullish FVG
        if df['fvg_bull_zone'].iloc[i] is not None:
            for j in range(i-1, -1, -1):
                if df['Close'].iloc[j] < df['Open'].iloc[j]:
                    top = df['High'].iloc[j]
                    bot = df['Low'].iloc[j]
                    rng = top - bot
                    ob = {'top': top, 'bot': bot, 'tf': tf_label,
                          'status': 'fresh',
                          'ote_mid': top - (rng * 0.50),
                          'ote_62':  top - (rng * 0.62),
                          'ote_79':  top - (rng * 0.79)}
                    df.at[df.index[j], 'ob_bull_zone']   = ob
                    df.at[df.index[j], 'ob_bull_top']    = top
                    df.at[df.index[j], 'ob_bull_bottom'] = bot
                    break

        # Bearish OB: last bullish candle before a bearish FVG
        if df['fvg_bear_zone'].iloc[i] is not None:
            for j in range(i-1, -1, -1):
                if df['Close'].iloc[j] > df['Open'].iloc[j]:
                    top = df['High'].iloc[j]
                    bot = df['Low'].iloc[j]
                    rng = top - bot
                    ob = {'top': top, 'bot': bot, 'tf': tf_label,
                          'status': 'fresh',
                          'ote_mid': bot + (rng * 0.50),
                          'ote_62':  bot + (rng * 0.62),
                          'ote_79':  bot + (rng * 0.79)}
                    df.at[df.index[j], 'ob_bear_zone']   = ob
                    df.at[df.index[j], 'ob_bear_top']    = top
                    df.at[df.index[j], 'ob_bear_bottom'] = bot
                    break

    return df


# ── COMPONENT 6: Classify AMD ────────────────────────────────────────
def classify_amd(df):
    """Classifies Accumulation / Manipulation / Distribution phases."""
    df = _normalise_cols(df)

    if 'session' not in df.columns:
        df['session'] = 'OFF_HOURS'
    if 'ATR_14' not in df.columns:
        atr_ind = AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close'], window=14)
        df['ATR_14'] = atr_ind.average_true_range()
    for col in ['buy_side_liquidity', 'sell_side_liquidity', 'displacement_bull', 'displacement_bear']:
        if col not in df.columns:
            df[col] = False

    df['amd_phase'] = 'none'
    atr_mean = df['ATR_14'].rolling(20).mean()

    df.loc[(df['session'] == 'ASIA') & (df['ATR_14'] < atr_mean), 'amd_phase'] = 'accumulation'
    df.loc[(df['session'] == 'LONDON') & (df['buy_side_liquidity'] | df['sell_side_liquidity']), 'amd_phase'] = 'manipulation'
    df.loc[df['session'].isin(['NY_OPEN', 'SILVER_BULLET']) & (df['displacement_bull'] | df['displacement_bear']), 'amd_phase'] = 'distribution'

    return df


# ── COMPONENT 7: Get HTF Bias ────────────────────────────────────────
def get_htf_bias(data_dict, pair, current_ts):
    """Returns 4H market structure bias: 'bull', 'bear', or 'range'."""
    df_4h = data_dict[pair].get('4h')
    if df_4h is None or df_4h.empty:
        return 'range'

    if 'is_swing_high' not in df_4h.columns:
        df_4h = detect_swings(df_4h)
        data_dict[pair]['4h'] = df_4h

    df_past = df_4h[df_4h.index <= current_ts]
    if len(df_past) < 10:
        return 'range'

    sh_df = df_past[df_past['is_swing_high']]
    sl_df = df_past[df_past['is_swing_low']]

    if len(sh_df) >= 2 and len(sl_df) >= 2:
        last_sh, prev_sh = sh_df['High'].iloc[-1], sh_df['High'].iloc[-2]
        last_sl, prev_sl = sl_df['Low'].iloc[-1],  sl_df['Low'].iloc[-2]
        if last_sh > prev_sh and last_sl > prev_sl:
            return 'bull'
        elif last_sh < prev_sh and last_sl < prev_sl:
            return 'bear'

    return 'range'


# ── MAIN ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    from data_pipeline import fetch_mtf_data, align_mtf, classify_sessions

    print("Fetching data...")
    data = fetch_mtf_data(pairs=['EURUSD=X'], period='60d')
    data = align_mtf(data, 'EURUSD=X')
    data = classify_sessions(data)

    print("Running detectors on all timeframes...")
    for tf in ['4h', '1h', '15m', '5m']:
        df = data['EURUSD=X'].get(tf)
        if df is not None and not df.empty:
            df = detect_swings(df)
            df = detect_displacement(df)
            df = detect_liquidity_pools(df)
            df = detect_fvg(df, tf_label=tf)
            df = detect_order_blocks(df, tf_label=tf)
            df = classify_amd(df)
            data['EURUSD=X'][tf] = df

    df_1h = data['EURUSD=X']['1h']
    bias  = get_htf_bias(data, 'EURUSD=X', df_1h.index[-1])

    print(f"\nHTF Bias:           {bias}")
    print(f"Swing highs found:  {df_1h['is_swing_high'].sum()}")
    print(f"Swing lows found:   {df_1h['is_swing_low'].sum()}")
    print(f"Displacements bull: {df_1h['displacement_bull'].sum()}")
    print(f"Displacements bear: {df_1h['displacement_bear'].sum()}")
    print(f"Bull FVGs found:    {df_1h['fvg_bull_zone'].notna().sum()}")
    print(f"Bear FVGs found:    {df_1h['fvg_bear_zone'].notna().sum()}")
    print(f"Bull OBs found:     {df_1h['ob_bull_zone'].notna().sum()}")
    print(f"Bear OBs found:     {df_1h['ob_bear_zone'].notna().sum()}")
    print(f"AMD phases:         {df_1h['amd_phase'].value_counts().to_dict()}")
    print("\nliquidity_engine.py working correctly.")
