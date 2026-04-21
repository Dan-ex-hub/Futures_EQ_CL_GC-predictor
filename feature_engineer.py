"""
feature_engineer.py — Futures Edition (UPGRADED)

UPGRADES vs Phase 5e (all existing features PRESERVED):
  ✦ NEW S-Tier features added:
      hmm_regime, hv5_hv20_ratio, hv5_zscore, hurst_exponent,
      adx_14, adx_di_plus, adx_di_minus, is_trending_regime
  ✦ NEW A-Tier features added:
      gk_volatility       — Garman-Klass OHLC volatility estimator
      obv_slope           — OBV 20-bar normalised slope (volume leads price)
      obv_zscore          — OBV z-score (extreme readings)
      rsi_14              — RSI(14) for divergence base
      rsi_divergence      — price higher-high but RSI lower-high (bearish) etc.
      close_pos_in_bar    — (Close-Low)/(High-Low): bar strength 0–1
      days_to_expiry      — passed through from data_pipeline (S-Tier)
      hour_sin/cos        — cyclical session encoding
      dow_sin/cos         — cyclical day-of-week encoding
  ✦ All original 23 ICT + OTE + order-flow features unchanged
"""

import os
import numpy as np
import pandas as pd

from data_pipeline import fetch_mtf_data, align_mtf, classify_sessions, SESSION_WEIGHTS

try:
    from regime_engine import compute_regime_features
    REGIME_AVAILABLE = True
except ImportError:
    REGIME_AVAILABLE = False
    print("  WARNING: regime_engine.py not found — regime features will be zeros.")

try:
    from liquidity_engine import (
        detect_swings, detect_displacement, detect_liquidity_pools,
        detect_fvg, detect_order_blocks, classify_amd, get_htf_bias,
    )
except ImportError:
    def detect_swings(df):                    return df
    def detect_displacement(df):              return df
    def detect_liquidity_pools(df):           return df
    def detect_fvg(df, tf_label=''):          return df
    def detect_order_blocks(df, tf_label=''): return df
    def classify_amd(df):                     return df
    def get_htf_bias(data, pair, ts):         return 'range'

try:
    from footprint import get_all_delta_features
except ImportError:
    def get_all_delta_features(pair, df_ohlcv_1h, years=None, resample_tf='1h'):
        cols = ['true_delta', 'imbalance_ratio', 'absorption_score',
                'vwap_deviation', 'volume_cluster_score', 'delta_divergence']
        return pd.DataFrame(0.0, index=df_ohlcv_1h.index, columns=cols)


# ═══════════════════════════════════════════════════════════════════════
# A+ FEATURE HELPERS (new additions)
# ═══════════════════════════════════════════════════════════════════════

def _compute_garman_klass_vol(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Garman-Klass volatility estimator — more efficient than close-to-close.
    Uses full OHLC data. Annualised, rolling `window` bars.
    """
    log_hl = np.log(df['High'] / df['Low'])
    log_co = np.log(df['Close'] / df['Open'])
    gk     = 0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2
    return gk.rolling(window, min_periods=max(1, window // 2)).mean().apply(
        lambda x: np.sqrt(max(x, 0) * 252)).fillna(0.0).astype(np.float32)


def _compute_obv_features(df: pd.DataFrame,
                           slope_window: int = 20,
                           zscore_window: int = 60) -> pd.DataFrame:
    """
    On-Balance Volume slope and z-score.
    OBV leads price in futures — institutional accumulation shows up in OBV
    before the price move.
    """
    direction = np.sign(df['Close'].diff().fillna(0))
    obv       = (direction * df['Volume']).cumsum()

    # Normalised slope: OBV change over window / ATR (makes it comparable)
    obv_slope = obv.diff(slope_window) / (slope_window * df['Close'].rolling(
        slope_window, min_periods=1).std().replace(0, np.nan).fillna(1))
    obv_slope = obv_slope.fillna(0.0)

    # Z-score of OBV level
    obv_mean  = obv.rolling(zscore_window, min_periods=10).mean()
    obv_std   = obv.rolling(zscore_window, min_periods=10).std().replace(0, np.nan)
    obv_zscore = ((obv - obv_mean) / obv_std).fillna(0.0).clip(-4, 4)

    return pd.DataFrame({
        'obv_slope':  obv_slope.astype(np.float32),
        'obv_zscore': obv_zscore.astype(np.float32),
    }, index=df.index)


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(span=period, adjust=False).mean()
    rs    = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0).astype(np.float32)


def _compute_rsi_divergence(df: pd.DataFrame,
                             rsi: pd.Series,
                             lookback: int = 10) -> pd.Series:
    """
    Bearish divergence: price makes higher high, RSI makes lower high → -1
    Bullish divergence: price makes lower low,  RSI makes higher low  → +1
    No divergence: 0

    Practical signal for futures mean-reversion and trend-exhaustion.
    """
    closes  = df['Close'].values
    rsi_v   = rsi.values
    n       = len(closes)
    result  = np.zeros(n, dtype=np.int8)

    for i in range(lookback, n):
        window_c = closes[i - lookback: i + 1]
        window_r = rsi_v[i - lookback: i + 1]

        c_max, c_min = window_c.max(), window_c.min()
        r_max, r_min = window_r.max(), window_r.min()

        # Bearish: price HH but RSI lower high (distribution)
        if closes[i] >= c_max * 0.995 and rsi_v[i] < r_max * 0.97:
            result[i] = -1
        # Bullish: price LL but RSI higher low (accumulation)
        elif closes[i] <= c_min * 1.005 and rsi_v[i] > r_min * 1.03:
            result[i] = 1

    return pd.Series(result, index=df.index, dtype=np.int8)


def _compute_close_position_in_bar(df: pd.DataFrame) -> pd.Series:
    """
    (Close - Low) / (High - Low)
    1.0 = closed at high (maximum bull bar), 0.0 = closed at low (max bear bar).
    Sequential scores near 1.0 confirm trend continuation in futures.
    """
    rng = df['High'] - df['Low']
    pos = np.where(rng > 0, (df['Close'] - df['Low']) / rng, 0.5)
    return pd.Series(pos, index=df.index, dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════
# ATR HELPER (unchanged from original)
# ═══════════════════════════════════════════════════════════════════════

def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high       = df['High'].astype(float)
    low        = df['Low'].astype(float)
    close      = df['Close'].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, min_periods=max(1, period // 2)).mean()


def _get_atr_series(df: pd.DataFrame) -> pd.Series:
    if 'ATR_14' in df.columns:
        candidate = pd.to_numeric(df['ATR_14'], errors='coerce').fillna(0)
        if candidate.median() > 1e-3:
            return candidate.replace(0, np.nan).ffill().fillna(df['Close'] * 0.001)
    atr = _compute_atr(df)
    print("  [ATR FIX] ATR_14 absent/constant — computed from OHLC.")
    return atr.replace(0, np.nan).ffill().fillna(df['Close'] * 0.001)


# ═══════════════════════════════════════════════════════════════════════
# OTE ENGINE (unchanged from original Phase 5e)
# ═══════════════════════════════════════════════════════════════════════

_OTE_MAX_LEG_BARS = 16
_OTE_MIN_LEG_BARS = 2
_OTE_MIN_LEG_ATR  = 0.5
_OTE_RR_DEFAULT   = 2.0
_OTE_SL_BUFFER    = 0.10
_FIB_618 = 0.618
_FIB_079 = 0.790
_OTE_VALID_SESSIONS = frozenset({
    'LONDON', 'NEW_YORK', 'LONDON_NY_OVERLAP',
    'london', 'new_york', 'london_ny_overlap',
    'NY_OPEN', 'NY_CLOSE', 'ny_open', 'ny_close',
    'LONDON_OPEN', 'london_open',
})
_OTE_ACTIVE_HOURS_UTC = (7, 20)


def _ote_session_array(df, session_col):
    if session_col in df.columns:
        sess      = df[session_col].fillna('').astype(str).values
        name_mask = np.array([s in _OTE_VALID_SESSIONS for s in sess], dtype=bool)
        if name_mask.mean() >= 0.05:
            return name_mask
        print(f"  [SESSION FIX] Only {name_mask.mean()*100:.1f}% named sessions — "
              f"using UTC hour window {_OTE_ACTIVE_HOURS_UTC}.")
    try:
        hours = pd.to_datetime(df.index, utc=True).hour
    except Exception:
        return np.ones(len(df), dtype=bool)
    lo, hi = _OTE_ACTIVE_HOURS_UTC
    return ((hours >= lo) & (hours <= hi)).values


def _ote_check_long(win_high, win_low, win_close, win_sess, win_len,
                    close_i, atr_i, w_start):
    EMPTY = (0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    candidates_low = win_low[:-1]
    if len(candidates_low) == 0:
        return EMPTY
    sweep_rel = int(np.argmin(candidates_low))
    sweep_low = candidates_low[sweep_rel]
    if close_i <= sweep_low:
        return EMPTY
    after = sweep_rel + 1
    if after < win_len - 1 and win_close[after] <= sweep_low:
        return EMPTY
    if not win_sess[sweep_rel]:
        return EMPTY
    leg_seg = win_high[:sweep_rel + 1]
    if len(leg_seg) == 0:
        return EMPTY
    leg_high_idx = int(np.argmax(leg_seg))
    leg_high     = leg_seg[leg_high_idx]
    if not win_sess[leg_high_idx]:
        return EMPTY
    leg_range = leg_high - sweep_low
    if leg_range < _OTE_MIN_LEG_ATR * atr_i:
        return EMPTY
    fib_618  = leg_high - _FIB_618 * leg_range
    fib_079  = leg_high - _FIB_079 * leg_range
    zone_top = fib_618
    zone_bot = fib_079
    in_zone  = 1.0 if zone_bot <= close_i <= zone_top else 0.0
    zone_rng = zone_top - zone_bot
    fib_pos  = ((close_i - zone_bot) / zone_rng) if (in_zone and zone_rng > 0) else -1.0
    leg_atr  = leg_range / atr_i
    quality  = (5.0 + min(leg_atr / 3.0, 3.0) + max(fib_pos, 0.0) * 2.0) if in_zone else 0.0
    entry_price = zone_top
    sl_price    = sweep_low - _OTE_SL_BUFFER * atr_i
    sl_dist     = entry_price - sl_price
    tp_price    = entry_price + _OTE_RR_DEFAULT * sl_dist
    if not in_zone:
        sl_price = tp_price = 0.0
    sweep_depth_atr = max(0.0, (np.min(win_low[:sweep_rel]) - sweep_low) / atr_i) \
        if sweep_rel > 0 else 0.0
    return (in_zone, 1.0, fib_pos, leg_atr, quality,
            sl_price, tp_price, sweep_depth_atr, float(w_start + sweep_rel))


def _ote_check_short(win_high, win_low, win_close, win_sess, win_len,
                     close_i, atr_i, w_start):
    EMPTY = (0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    candidates_high = win_high[:-1]
    if len(candidates_high) == 0:
        return EMPTY
    sweep_rel  = int(np.argmax(candidates_high))
    sweep_high = candidates_high[sweep_rel]
    if close_i >= sweep_high:
        return EMPTY
    after = sweep_rel + 1
    if after < win_len - 1 and win_close[after] >= sweep_high:
        return EMPTY
    if not win_sess[sweep_rel]:
        return EMPTY
    leg_seg = win_low[:sweep_rel + 1]
    if len(leg_seg) == 0:
        return EMPTY
    leg_low_idx = int(np.argmin(leg_seg))
    leg_low     = leg_seg[leg_low_idx]
    if not win_sess[leg_low_idx]:
        return EMPTY
    leg_range = sweep_high - leg_low
    if leg_range < _OTE_MIN_LEG_ATR * atr_i:
        return EMPTY
    fib_618  = leg_low + _FIB_618 * leg_range
    fib_079  = leg_low + _FIB_079 * leg_range
    zone_bot = fib_618
    zone_top = fib_079
    in_zone  = 1.0 if zone_bot <= close_i <= zone_top else 0.0
    zone_rng = zone_top - zone_bot
    fib_pos  = ((zone_top - close_i) / zone_rng) if (in_zone and zone_rng > 0) else -1.0
    leg_atr  = leg_range / atr_i
    quality  = (5.0 + min(leg_atr / 3.0, 3.0) + max(fib_pos, 0.0) * 2.0) if in_zone else 0.0
    entry_price = zone_bot
    sl_price    = sweep_high + _OTE_SL_BUFFER * atr_i
    sl_dist     = sl_price - entry_price
    tp_price    = entry_price - _OTE_RR_DEFAULT * sl_dist
    if not in_zone:
        sl_price = tp_price = 0.0
    sweep_depth_atr = max(0.0, (sweep_high - np.max(win_high[:sweep_rel])) / atr_i) \
        if sweep_rel > 0 else 0.0
    return (in_zone, -1.0, fib_pos, leg_atr, quality,
            sl_price, tp_price, sweep_depth_atr, float(w_start + sweep_rel))


def _compute_ote_row(i, highs, lows, closes, atrs, valid_session):
    EMPTY = (0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    atr_i   = max(atrs[i], 1e-8)
    w_start = max(0, i - _OTE_MAX_LEG_BARS)
    if i - w_start < _OTE_MIN_LEG_BARS:
        return EMPTY
    wH = highs [w_start: i + 1]
    wL = lows  [w_start: i + 1]
    wC = closes[w_start: i + 1]
    wS = valid_session[w_start: i + 1]
    wN = len(wH)
    ci = closes[i]
    r  = _ote_check_long(wH, wL, wC, wS, wN, ci, atr_i, w_start)
    if r[0] > 0:
        return r
    return _ote_check_short(wH, wL, wC, wS, wN, ci, atr_i, w_start)


def _compute_ote_features(df, session_col='session'):
    n      = len(df)
    highs  = df['High'].values.astype(np.float64)
    lows   = df['Low'].values.astype(np.float64)
    closes = df['Close'].values.astype(np.float64)
    atrs   = df['atr_14_1h'].values.astype(np.float64)
    atrs   = np.where(atrs <= 0, closes * 0.001, atrs)
    vsess  = _ote_session_array(df, session_col)

    arrs = [np.zeros(n, dtype=np.float32) for _ in range(7)]
    out_fib_pos   = np.full(n, -1.0, dtype=np.float32)
    out_sweep_idx = np.full(n, -1.0, dtype=np.float32)

    for i in range(n):
        r = _compute_ote_row(i, highs, lows, closes, atrs, vsess)
        (arrs[0][i], arrs[1][i], out_fib_pos[i],
         arrs[2][i], arrs[3][i], arrs[4][i], arrs[5][i],
         arrs[6][i], out_sweep_idx[i]) = r

    return pd.DataFrame({
        'ote_in_zone':         arrs[0],
        'ote_direction':       arrs[1],
        'ote_fib_pos':         out_fib_pos,
        'ote_leg_atr':         arrs[2],
        'ote_quality':         arrs[3],
        'ote_sl_price':        arrs[4],
        'ote_tp_price':        arrs[5],
        'ote_sweep_depth_atr': arrs[6],
        '_ote_sweep_idx':      out_sweep_idx,
    }, index=df.index)


def _compute_ote_mtf_conflict(ote_direction, htf_bias):
    conflict = np.zeros(len(ote_direction), dtype=np.float32)
    conflict[(ote_direction ==  1) & (htf_bias == -1)] = 1.0
    conflict[(ote_direction == -1) & (htf_bias ==  1)] = 1.0
    return conflict


def _compute_ote_confluence_score(df):
    n      = len(df)
    score  = np.zeros(n, dtype=np.float32)
    active = df['ote_in_zone'].values == 1.0
    score += np.where(active & (df['ote_mtf_conflict'].values == 0.0),           2.0, 0.0)
    score += np.where(active & (df['ote_sweep_depth_atr'].values >= 0.5),        1.0, 0.0)
    score += np.where(active & (df['ote_leg_atr'].values >= 2.0),                1.0, 0.0)
    score += np.where(active & (df['session_weight'].values >= 1.15),            1.0, 0.0)
    score += np.where(active & (df['displacement_strength'].values >= 1.5),      1.0, 0.0)
    score += np.where(active & (df['fvg_size_atr'].values > 0.3),                1.0, 0.0)
    return pd.Series(np.clip(score, 0.0, 7.0), index=df.index)


# ═══════════════════════════════════════════════════════════════════════
# HTF BIAS (unchanged from original)
# ═══════════════════════════════════════════════════════════════════════

def _find_swing_cols(df):
    sh_cands = ['is_swing_high', 'swing_high', 'SwingHigh', 'sh', 'Swing_High']
    sl_cands = ['is_swing_low',  'swing_low',  'SwingLow',  'sl', 'Swing_Low']
    sh_col   = next((c for c in sh_cands if c in df.columns), None)
    sl_col   = next((c for c in sl_cands if c in df.columns), None)
    if sh_col is None:
        sh_col = next((c for c in df.columns if 'swing' in c.lower() and 'high' in c.lower()), None)
    if sl_col is None:
        sl_col = next((c for c in df.columns if 'swing' in c.lower() and 'low'  in c.lower()), None)
    return sh_col, sl_col


def _compute_htf_bias_series(df_4h):
    if df_4h is None or df_4h.empty:
        return pd.Series(dtype=int)
    df_4h          = detect_swings(df_4h)
    sh_col, sl_col = _find_swing_cols(df_4h)
    if sh_col is None or sl_col is None:
        highs  = df_4h['High'].rolling(10, min_periods=3).max()
        lows   = df_4h['Low'].rolling(10,  min_periods=3).min()
        prev_h = highs.shift(10)
        prev_l = lows.shift(10)
        bias   = np.where(
            (highs > prev_h) & (lows > prev_l),   1,
            np.where((highs < prev_h) & (lows < prev_l), -1, 0))
        return pd.Series(bias, index=df_4h.index, name='htf_bias').fillna(0).astype(int)
    highs  = df_4h['High'].values
    lows   = df_4h['Low'].values
    is_sh  = df_4h[sh_col].fillna(False).astype(bool).values
    is_sl  = df_4h[sl_col].fillna(False).astype(bool).values
    biases = np.zeros(len(df_4h), dtype=int)
    sh_seen, sl_seen = [], []
    for i in range(len(df_4h)):
        if is_sh[i]: sh_seen.append(highs[i])
        if is_sl[i]: sl_seen.append(lows[i])
        if len(sh_seen) >= 2 and len(sl_seen) >= 2:
            if sh_seen[-1] > sh_seen[-2] and sl_seen[-1] > sl_seen[-2]:
                biases[i] = 1
            elif sh_seen[-1] < sh_seen[-2] and sl_seen[-1] < sl_seen[-2]:
                biases[i] = -1
    return pd.Series(biases, index=df_4h.index, name='htf_bias')


def _merge_htf_bias_to_1h(df_1h, bias_series):
    if bias_series.empty:
        return pd.Series(0, index=df_1h.index, dtype=int)
    df_b = bias_series.reset_index()
    df_b.columns = ['Datetime', 'htf_bias']
    df_1r = df_1h.reset_index()[['Datetime']]
    merged = pd.merge_asof(
        df_1r.sort_values('Datetime'),
        df_b.sort_values('Datetime'),
        on='Datetime', direction='backward'
    ).set_index('Datetime')
    return merged['htf_bias'].fillna(0).astype(int).reindex(df_1h.index)


# ═══════════════════════════════════════════════════════════════════════
# DETECTORS (unchanged)
# ═══════════════════════════════════════════════════════════════════════

def run_detectors(data, pair):
    for tf in ['4h', '1h']:
        df = data[pair].get(tf)
        if df is None or df.empty:
            continue
        print(f"  Detectors on {pair} {tf} ({len(df):,} rows)...")
        df = detect_swings(df)
        df = detect_displacement(df)
        df = detect_liquidity_pools(df)
        df = detect_fvg(df, tf_label=tf)
        df = detect_order_blocks(df, tf_label=tf)
        df = classify_amd(df)
        data[pair][tf] = df
    return data


# ═══════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION (upgraded)
# ═══════════════════════════════════════════════════════════════════════

def extract_features(data, pair, years=None):
    df = data[pair]['1h'].copy()
    if df.empty:
        return pd.DataFrame()

    print(f"  Extracting features for {len(df):,} 1H candles [{pair}]...")

    # ── HTF Bias ─────────────────────────────────────────────────────
    bias_series    = _compute_htf_bias_series(data[pair].get('4h'))
    df['htf_bias'] = _merge_htf_bias_to_1h(df, bias_series).values

    # ── Trade direction ───────────────────────────────────────────────
    if 'displacement_bull' in df.columns and 'displacement_bear' in df.columns:
        bull = df['displacement_bull'].fillna(False).astype(bool)
        bear = df['displacement_bear'].fillna(False).astype(bool)
        df['trade_dir']  = bull.astype(int)
        df['has_signal'] = (bull | bear).astype(int)
    elif 'displacement_bull' in df.columns:
        df['trade_dir']  = df['displacement_bull'].fillna(False).astype(bool).astype(int)
        df['has_signal'] = df['trade_dir']
    else:
        df['trade_dir']  = 0
        df['has_signal'] = 0

    # ── ATR ───────────────────────────────────────────────────────────
    df['atr_14_1h'] = _get_atr_series(df).values

    # ── Order block quality & distance ────────────────────────────────
    ob_bull_na = df.get('ob_bull_zone', pd.Series(None, index=df.index))
    ob_bear_na = df.get('ob_bear_zone', pd.Series(None, index=df.index))
    df['ob_quality'] = (ob_bull_na.notna() | ob_bear_na.notna()).astype(int) * 10

    price   = df['Close']
    ob_dist = pd.Series(0.0, index=df.index)
    if 'ob_bull_top' in df.columns and 'ob_bull_bottom' in df.columns:
        bull_mid = (pd.to_numeric(df['ob_bull_top'],   errors='coerce') +
                    pd.to_numeric(df['ob_bull_bottom'], errors='coerce')) / 2
        ob_dist  = pd.Series(np.where(bull_mid.notna(),
                             (price - bull_mid).abs() / df['atr_14_1h'], ob_dist),
                             index=df.index)
    if 'ob_bear_top' in df.columns and 'ob_bear_bottom' in df.columns:
        bear_mid  = (pd.to_numeric(df['ob_bear_top'],   errors='coerce') +
                     pd.to_numeric(df['ob_bear_bottom'], errors='coerce')) / 2
        bull_pres = df.get('ob_bull_top', pd.Series(np.nan, index=df.index)).notna()
        ob_dist   = pd.Series(np.where(bear_mid.notna() & ~bull_pres,
                              (price - bear_mid).abs() / df['atr_14_1h'], ob_dist),
                              index=df.index)
    df['ob_distance_atr'] = ob_dist.fillna(0).clip(0, 20)

    # ── FVG size ─────────────────────────────────────────────────────
    fvg_size = pd.Series(0.0, index=df.index)
    if 'fvg_bull_top' in df.columns and 'fvg_bull_bottom' in df.columns:
        bull_fvg = (df['fvg_bull_top'] - df['fvg_bull_bottom']).abs().fillna(0)
        fvg_size = fvg_size.where(~df['fvg_bull_top'].notna(), bull_fvg)
    if 'fvg_bear_top' in df.columns and 'fvg_bear_bottom' in df.columns:
        bear_fvg = (df['fvg_bear_top'] - df['fvg_bear_bottom']).abs().fillna(0)
        no_bull  = ~df.get('fvg_bull_top', pd.Series(np.nan, index=df.index)).notna()
        fvg_size = fvg_size.where(~(df['fvg_bear_top'].notna() & no_bull), bear_fvg)
    df['fvg_size_atr'] = (fvg_size / df['atr_14_1h']).fillna(0)

    # ── Other ICT features (unchanged) ───────────────────────────────
    df['displacement_strength'] = df.get(
        'displacement_strength', pd.Series(0.0, index=df.index)).fillna(0)
    bsl = df.get('buy_side_liquidity',  pd.Series(False, index=df.index)).fillna(False).astype(bool)
    ssl = df.get('sell_side_liquidity', pd.Series(False, index=df.index)).fillna(False).astype(bool)
    df['liquidity_swept'] = (bsl | ssl).astype(int)
    sess = df.get('session', pd.Series('OFF_HOURS', index=df.index)).fillna('OFF_HOURS')
    df['session_weight'] = sess.map(SESSION_WEIGHTS).fillna(0.60).clip(0.50, 1.30)
    amd_map = {'distribution': 2, 'manipulation': 1, 'accumulation': 0, 'none': -1}
    df['amd_phase'] = (df.get('amd_phase', pd.Series('none', index=df.index))
                         .fillna('none').str.lower().map(amd_map).fillna(-1).astype(int))
    df['mtf_aligned'] = (
        ((df['trade_dir'] == 1) & (df['htf_bias'] == 1)) |
        ((df['trade_dir'] == 0) & (df['htf_bias'] == -1))
    ).astype(int)

    # BOS/CHOCH
    bos_choch_val = pd.Series(0, index=df.index)
    for col_name in ['struct', 'market_structure', 'structure', 'bos_choch_label']:
        if col_name in df.columns:
            sc = df[col_name].fillna('none').astype(str).str.lower()
            bos_choch_val = pd.Series(np.where(sc.str.contains('choch'), 2,
                                      np.where(sc.str.contains('bos'), 1, 0)),
                                      index=df.index)
            break
    if bos_choch_val.sum() == 0:
        has_bos = has_choch = pd.Series(False, index=df.index)
        for col_name in df.columns:
            cl = col_name.lower()
            if 'choch' in cl:  has_choch = has_choch | df[col_name].fillna(False).astype(bool)
            elif 'bos' in cl:  has_bos   = has_bos   | df[col_name].fillna(False).astype(bool)
        bos_choch_val = pd.Series(np.where(has_choch, 2, np.where(has_bos, 1, 0)), index=df.index)
    df['bos_choch'] = bos_choch_val.fillna(0).astype(int)

    df['candle_pos_in_4h'] = df.get('candle_position_in_htf',
                                     pd.Series(1, index=df.index)).fillna(1).clip(1, 4).astype(int)
    body = (df['Close'] - df['Open']).abs()
    full_range = df['High'] - df['Low']
    df['sweep_wick_ratio'] = np.where(body > 0, (full_range - body) / body, 0.0)

    df['open']  = df['Open']
    df['high']  = df['High']
    df['low']   = df['Low']
    df['close'] = df['Close']

    # ── OTE Features (unchanged) ─────────────────────────────────────
    print(f"  Computing OTE features for {pair}...")
    ote_df = _compute_ote_features(df, session_col='session')
    for col in ote_df.columns:
        df[col] = ote_df[col].values
    df['ote_mtf_conflict'] = _compute_ote_mtf_conflict(
        df['ote_direction'].values, df['htf_bias'].values)
    df['ote_retrace_depth'] = np.where(
        df['ote_in_zone'] == 1.0, 1.0 - df['ote_fib_pos'].clip(0, 1), 0.0).astype(np.float32)
    df['ote_quality'] = (df['ote_quality'] * (1.0 - 0.3 * df['ote_mtf_conflict']))
    df['ote_confluence_score'] = _compute_ote_confluence_score(df).values
    df['ote_setup_A']  = (df['ote_confluence_score'] >= 3).astype(np.float32)
    df['ote_setup_Ap'] = (df['ote_confluence_score'] >= 5).astype(np.float32)
    df.drop(columns=['_ote_sweep_idx'], inplace=True, errors='ignore')

    n_zone = int((df['ote_in_zone'] == 1.0).sum())
    print(f"  OTE signals: {n_zone:,} in-zone  "
          f"A={int(df['ote_setup_A'].sum()):,}  A+={int(df['ote_setup_Ap'].sum()):,}")

    # ── Order Flow (unchanged) ────────────────────────────────────────
    print(f"  Computing order-flow features for {pair}...")
    delta_features = get_all_delta_features(
        pair=pair, df_ohlcv_1h=df, years=years, resample_tf='1h')
    for col in delta_features.columns:
        df[col] = delta_features[col].reindex(df.index).fillna(0)
    if 'true_delta' in df.columns:
        df['true_delta'] = df['true_delta'] / 1_000_000

    # ══════════════════════════════════════════════════════════════════
    # ── NEW A+ FEATURES ───────────────────────────────────────────────
    # ══════════════════════════════════════════════════════════════════

    print(f"  Computing A+ features for {pair}...")

    # 1. Garman-Klass volatility (A-Tier)
    df['gk_volatility'] = _compute_garman_klass_vol(df, window=14).values

    # 2. OBV slope + z-score (A-Tier)
    obv_df = _compute_obv_features(df)
    df['obv_slope']  = obv_df['obv_slope'].values
    df['obv_zscore'] = obv_df['obv_zscore'].values

    # 3. RSI + divergence (A-Tier)
    rsi_series = _compute_rsi(df['Close'])
    df['rsi_14']        = rsi_series.values
    df['rsi_divergence'] = _compute_rsi_divergence(df, rsi_series, lookback=10).values

    # 4. Close position in bar (A-Tier) — bar strength
    df['close_pos_in_bar'] = _compute_close_position_in_bar(df).values

    # 5. S-Tier regime features (HMM, Hurst, ADX, HV ratio) from regime_engine
    if REGIME_AVAILABLE:
        print(f"  Computing regime features for {pair} (HMM + Hurst)...")
        regime_df = compute_regime_features(df)
        for col in regime_df.columns:
            df[col] = regime_df[col].values
    else:
        for col in ['hmm_regime', 'hv5_hv20_ratio', 'hv5_zscore', 'hurst_exponent',
                    'adx_14', 'adx_di_plus', 'adx_di_minus', 'is_trending_regime']:
            df[col] = 0.0

    # 6. Pass through days_to_expiry + cyclical time from data_pipeline
    for col in ['days_to_expiry', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
                'is_friday_close', 'is_month_end']:
        if col not in df.columns:
            df[col] = 0.0   # fallback if data_pipeline didn't add them

    print(f"  A+ features computed for {pair}.")

    # ── Final feature selection ───────────────────────────────────────
    feature_cols = [
        'open', 'high', 'low', 'close',
        # ── ORIGINAL ICT 23 ──────────────────────────────────────────
        'htf_bias', 'ob_quality', 'fvg_size_atr', 'displacement_strength',
        'liquidity_swept', 'session_weight', 'amd_phase',
        'mtf_aligned', 'bos_choch', 'candle_pos_in_4h',
        'ob_distance_atr', 'sweep_wick_ratio', 'atr_14_1h',
        # ── OTE ──────────────────────────────────────────────────────
        'ote_in_zone', 'ote_direction', 'ote_fib_pos',
        'ote_leg_atr', 'ote_quality', 'ote_mtf_conflict',
        'ote_sweep_depth_atr', 'ote_retrace_depth',
        'ote_confluence_score', 'ote_setup_A', 'ote_setup_Ap',
        'ote_sl_price', 'ote_tp_price',
        # ── ORDER FLOW ───────────────────────────────────────────────
        'true_delta', 'delta_divergence', 'absorption_score',
        'vwap_deviation', 'imbalance_ratio', 'volume_cluster_score',
        # ── NEW S-TIER: REGIME ───────────────────────────────────────
        'hmm_regime', 'hv5_hv20_ratio', 'hv5_zscore', 'hurst_exponent',
        'adx_14', 'adx_di_plus', 'adx_di_minus', 'is_trending_regime',
        # ── NEW A-TIER: TECHNICAL ────────────────────────────────────
        'gk_volatility', 'obv_slope', 'obv_zscore',
        'rsi_14', 'rsi_divergence', 'close_pos_in_bar',
        # ── NEW S-TIER: CALENDAR / FUTURES ───────────────────────────
        'days_to_expiry', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
        'is_friday_close', 'is_month_end',
        # ── DIRECTION ────────────────────────────────────────────────
        'trade_dir',
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]
    df_feat = df[feature_cols].copy()
    df_feat.index.name = 'signal_ts'
    return df_feat


# ═══════════════════════════════════════════════════════════════════════
# BUILD MATRIX
# ═══════════════════════════════════════════════════════════════════════

def build_feature_matrix(pairs, years=None, period=None):
    print(f"Loading MTF data for: {pairs}")
    data = fetch_mtf_data(pairs=pairs, years=years, period=period)
    for pair in pairs:
        data = align_mtf(data, pair)
    data = classify_sessions(data)

    all_dfs = []
    for pair in pairs:
        if pair not in data or '1h' not in data[pair]:
            continue
        if data[pair]['1h'].empty:
            continue
        print(f"\nProcessing {pair}...")
        data = run_detectors(data, pair)
        df_f = extract_features(data, pair, years=years)
        df_f['pair'] = pair
        all_dfs.append(df_f)
        print(f"  -> {len(df_f):,} feature rows for {pair}  "
              f"(total cols: {len(df_f.columns)})")

    if not all_dfs:
        return pd.DataFrame()

    final = pd.concat(all_dfs).fillna(0)
    os.makedirs('features', exist_ok=True)
    final.to_csv('features/feature_matrix.csv')
    print(f"\nSaved features/feature_matrix.csv  shape={final.shape}")
    print(f"Total features: {final.shape[1]-1} (excl. pair column)")
    return final


if __name__ == '__main__':
    import time
    print("Running Feature Engineering Pipeline (UPGRADED)...")
    t0 = time.time()
    df = build_feature_matrix(
        pairs=['GC=F', 'ES=F', 'NQ=F', 'CL=F'],
        years=[2020, 2021, 2022, 2023, 2024],
    )
    elapsed = time.time() - t0
    if df.empty:
        print("ERROR: Feature matrix is empty.")
    else:
        print(f"\nFeature Matrix Shape: {df.shape}  ({elapsed:.1f}s)")
        print(f"New features present: {[c for c in df.columns if c in ['hmm_regime','hv5_hv20_ratio','adx_14','gk_volatility','rsi_divergence','days_to_expiry']]}")
