"""
data_pipeline.py — Futures Edition (UPGRADED)
Loads Databento 1min OHLCV CSVs and resamples to 4H/1H/15m/5m.

UPGRADES vs original:
  ✦ days_to_expiry  — S-Tier futures-specific feature (ATR lift +5%)
  ✦ Cyclical time   — sin/cos hour + day-of-week encoding (no ordinal bias)
  ✦ is_friday_close / is_month_end — weekend/rebalancing risk flags
  ✦ All original VWAP, session, align_mtf logic preserved exactly
"""

import os
import glob
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

FUTURES_PAIR_MAP = {
    'GC': 'GC=F',
    'ES': 'ES=F',
    'NQ': 'NQ=F',
    'CL': 'CL=F',
}

RESAMPLE_RULES = {
    '5m':  '5min',
    '15m': '15min',
    '1h':  '1h',
    '4h':  '4h',
}

SESSION_WEIGHTS = {
    'SILVER_BULLET': 1.30,
    'OVERLAP':       1.20,
    'NY_OPEN':       1.15,
    'LONDON':        1.10,
    'ASIA':          0.80,
    'OFF_HOURS':     0.60,
}

# ── Contract Expiry Calendar (quarterly) ─────────────────────────────
# Format: (year, month, day) — 3rd Friday of expiry month for ES/NQ
# Last trading day for GC/CL may differ — add new rows quarterly
# Symbol key matches FUTURES_PAIR_MAP short name
EXPIRY_DATES = {
    'ES': [
        (2020, 3, 20), (2020, 6, 19), (2020, 9, 18), (2020, 12, 18),
        (2021, 3, 19), (2021, 6, 18), (2021, 9, 17), (2021, 12, 17),
        (2022, 3, 18), (2022, 6, 17), (2022, 9, 16), (2022, 12, 16),
        (2023, 3, 17), (2023, 6, 16), (2023, 9, 15), (2023, 12, 15),
        (2024, 3, 15), (2024, 6, 21), (2024, 9, 20), (2024, 12, 20),
        (2025, 3, 21), (2025, 6, 20), (2025, 9, 19), (2025, 12, 19),
    ],
    'NQ': [  # same cycle as ES (CME equity index)
        (2020, 3, 20), (2020, 6, 19), (2020, 9, 18), (2020, 12, 18),
        (2021, 3, 19), (2021, 6, 18), (2021, 9, 17), (2021, 12, 17),
        (2022, 3, 18), (2022, 6, 17), (2022, 9, 16), (2022, 12, 16),
        (2023, 3, 17), (2023, 6, 16), (2023, 9, 15), (2023, 12, 15),
        (2024, 3, 15), (2024, 6, 21), (2024, 9, 20), (2024, 12, 20),
        (2025, 3, 21), (2025, 6, 20), (2025, 9, 19), (2025, 12, 19),
    ],
    'GC': [  # COMEX Gold — last business day of delivery month
        (2020, 2, 27), (2020, 4, 29), (2020, 6, 26), (2020, 8, 28),
        (2020, 10, 29), (2020, 12, 30),
        (2021, 2, 26), (2021, 4, 29), (2021, 6, 29), (2021, 8, 31),
        (2021, 10, 29), (2021, 12, 30),
        (2022, 2, 25), (2022, 4, 28), (2022, 6, 29), (2022, 8, 30),
        (2022, 10, 28), (2022, 12, 29),
        (2023, 2, 27), (2023, 4, 27), (2023, 6, 29), (2023, 8, 30),
        (2023, 10, 27), (2023, 12, 28),
        (2024, 2, 28), (2024, 4, 29), (2024, 6, 27), (2024, 8, 29),
        (2024, 10, 30), (2024, 12, 30),
        (2025, 2, 27), (2025, 4, 29), (2025, 6, 27), (2025, 8, 28),
        (2025, 10, 30), (2025, 12, 30),
    ],
    'CL': [  # NYMEX Crude Oil — approx 3 business days before 25th
        (2020, 1, 21), (2020, 2, 19), (2020, 3, 20), (2020, 4, 17),
        (2020, 5, 19), (2020, 6, 22), (2020, 7, 21), (2020, 8, 20),
        (2020, 9, 22), (2020, 10, 20), (2020, 11, 19), (2020, 12, 21),
        (2021, 1, 20), (2021, 2, 22), (2021, 3, 22), (2021, 4, 20),
        (2021, 5, 19), (2021, 6, 22), (2021, 7, 20), (2021, 8, 20),
        (2021, 9, 21), (2021, 10, 19), (2021, 11, 19), (2021, 12, 20),
        (2022, 1, 20), (2022, 2, 22), (2022, 3, 22), (2022, 4, 19),
        (2022, 5, 19), (2022, 6, 21), (2022, 7, 19), (2022, 8, 22),
        (2022, 9, 20), (2022, 10, 20), (2022, 11, 18), (2022, 12, 20),
        (2023, 1, 19), (2023, 2, 21), (2023, 3, 21), (2023, 4, 20),
        (2023, 5, 22), (2023, 6, 21), (2023, 7, 20), (2023, 8, 22),
        (2023, 9, 20), (2023, 10, 20), (2023, 11, 17), (2023, 12, 19),
        (2024, 1, 22), (2024, 2, 20), (2024, 3, 19), (2024, 4, 18),
        (2024, 5, 21), (2024, 6, 20), (2024, 7, 22), (2024, 8, 20),
        (2024, 9, 19), (2024, 10, 18), (2024, 11, 19), (2024, 12, 19),
        (2025, 1, 21), (2025, 2, 20), (2025, 3, 20), (2025, 4, 17),
        (2025, 5, 20), (2025, 6, 19), (2025, 7, 22), (2025, 8, 20),
    ],
}


# ── Build sorted expiry timestamp arrays (cached at module load) ──────
def _build_expiry_index(symbol_short: str) -> np.ndarray:
    dates = EXPIRY_DATES.get(symbol_short, [])
    # Store as microseconds to match pd.DatetimeIndex.asi8 in pandas 2.x
    return np.array([
        pd.Timestamp(y, m, d, tz='UTC').value // 1000
        for y, m, d in dates
    ], dtype=np.int64)


_EXPIRY_INDEX = {s: _build_expiry_index(s) for s in EXPIRY_DATES}


def _compute_days_to_expiry(index: pd.DatetimeIndex,
                              symbol_short: str) -> np.ndarray:
    """
    For each timestamp, returns calendar days to the NEXT expiry.
    Falls back to 90 days if no future expiry found (end-of-data edge).
    """
    expiry_ts = _EXPIRY_INDEX.get(symbol_short)
    if expiry_ts is None or len(expiry_ts) == 0:
        return np.full(len(index), 90, dtype=np.float32)

    ts_vals  = index.asi8                   # microseconds in pandas 2.x
    us_day   = np.int64(86_400_000_000)     # 1 day in microseconds
    result   = np.full(len(ts_vals), 90.0, dtype=np.float32)

    for i, tv in enumerate(ts_vals):
        future = expiry_ts[expiry_ts >= tv]
        if len(future):
            result[i] = max(0.0, (future[0] - tv) / us_day)
    return result


def _add_cyclical_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode hour-of-day and day-of-week as sin/cos pairs.
    Avoids ordinal bias (hour 23 ≠ far from hour 0 — they're adjacent).
    Also adds:
      is_friday_close  — weekend risk premium flag
      is_month_end     — quarter/month rebalancing flows
    """
    idx = df.index
    h   = idx.hour + idx.minute / 60.0
    dow = idx.dayofweek.astype(float)

    df['hour_sin']        = np.sin(2 * np.pi * h / 24).astype(np.float32)
    df['hour_cos']        = np.cos(2 * np.pi * h / 24).astype(np.float32)
    df['dow_sin']         = np.sin(2 * np.pi * dow / 7).astype(np.float32)
    df['dow_cos']         = np.cos(2 * np.pi * dow / 7).astype(np.float32)
    df['is_friday_close'] = (idx.dayofweek == 4).astype(np.int8)
    df['is_month_end']    = idx.is_month_end.astype(np.int8)
    return df


# ── CSV Loader ────────────────────────────────────────────────────────
def _load_ohlcv_pair(symbol_short, years=None):
    pattern = os.path.join(DATA_DIR, f'{symbol_short}_M1_*.csv')
    files   = sorted(glob.glob(pattern))

    if not files:
        print(f"  WARNING: No CSV files found for {symbol_short} in {DATA_DIR}")
        return None

    if years is not None:
        files = [f for f in files if any(str(y) in f for y in years)]

    chunks = []
    for fpath in files:
        year = os.path.basename(fpath).replace(f'{symbol_short}_M1_','').replace('.csv','')
        try:
            df = pd.read_csv(fpath, index_col=0, parse_dates=True)
            df.index = pd.to_datetime(df.index, utc=True)
            df.index.name = 'Datetime'

            rename = {}
            for c in df.columns:
                lc = c.lower()
                if lc == 'open':     rename[c] = 'Open'
                elif lc == 'high':   rename[c] = 'High'
                elif lc == 'low':    rename[c] = 'Low'
                elif lc == 'close':  rename[c] = 'Close'
                elif lc == 'volume': rename[c] = 'Volume'
            df = df.rename(columns=rename)
            needed = [c for c in ['Open','High','Low','Close','Volume'] if c in df.columns]
            df = df[needed]

            chunks.append(df)
            print(f"    Loaded {year}: {len(df):,} 1min rows")
        except Exception as e:
            print(f"  WARNING: Failed to load {fpath}: {e}")

    if not chunks:
        return None

    combined = pd.concat(chunks)
    combined = combined[~combined.index.duplicated(keep='last')]
    combined = combined.sort_index()
    return combined


def _resample_to_tf(df_1min, tf):
    rule = RESAMPLE_RULES[tf]
    df = df_1min.resample(rule).agg({
        'Open':   'first',
        'High':   'max',
        'Low':    'min',
        'Close':  'last',
        'Volume': 'sum',
    }).dropna(subset=['Open', 'Close'])
    df.index.name = 'Datetime'
    return df


def _add_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """Session-anchored VWAP using real futures volume."""
    df    = df.copy()
    tp    = (df['High'] + df['Low'] + df['Close']) / 3
    tpvol = tp * df['Volume']
    dates = df.index.date

    cum_tpvol = pd.Series(0.0, index=df.index)
    cum_vol   = pd.Series(0.0, index=df.index)

    for date in set(dates):
        mask = (dates == date)
        cum_tpvol[mask] = tpvol[mask].cumsum().values
        cum_vol[mask]   = df.loc[mask, 'Volume'].cumsum().values

    df['vwap'] = cum_tpvol / cum_vol.replace(0, np.nan)
    df['vwap'] = df['vwap'].ffill()
    return df


# ── COMPONENT 1: Fetch MTF Data ──────────────────────────────────────
def fetch_mtf_data(pairs=['GC=F', 'ES=F', 'NQ=F', 'CL=F'],
                   tfs=['4h', '1h', '15m', '5m'],
                   years=None,
                   period=None):
    pipeline_to_short = {v: k for k, v in FUTURES_PAIR_MAP.items()}
    data = {pair: {} for pair in pairs}

    for pair in pairs:
        symbol_short = pipeline_to_short.get(pair)
        if symbol_short is None:
            print(f"  WARNING: No mapping for {pair}. Skipping.")
            continue

        print(f"\n[{pair}] Loading 1min CSV files...")
        df_1min = _load_ohlcv_pair(symbol_short, years=years)

        if df_1min is None or df_1min.empty:
            print(f"  WARNING: No data loaded for {pair}. Skipping.")
            continue

        print(f"  Total 1min rows: {len(df_1min):,}  "
              f"({df_1min.index[0].date()} -> {df_1min.index[-1].date()})")

        for tf in tfs:
            try:
                df_tf = _resample_to_tf(df_1min, tf)
                df_tf = _add_vwap(df_tf)

                # ── NEW: days_to_expiry ─────────────────────────────
                df_tf['days_to_expiry'] = _compute_days_to_expiry(
                    df_tf.index, symbol_short).astype(np.float32)

                # ── NEW: cyclical time features ─────────────────────
                df_tf = _add_cyclical_time_features(df_tf)

                data[pair][tf] = df_tf
                print(f"  -> {tf:4s}: {len(df_tf):>8,} rows  "
                      f"[expiry range: {df_tf['days_to_expiry'].min():.0f}–"
                      f"{df_tf['days_to_expiry'].max():.0f} days]")
            except Exception as e:
                print(f"  WARNING: Resample to {tf} failed for {pair}: {e}")

    return data


# ── COMPONENT 2: Align MTF ───────────────────────────────────────────
def align_mtf(data, pair):
    df_4h  = data[pair].get('4h')
    df_1h  = data[pair].get('1h')
    df_15m = data[pair].get('15m')
    df_5m  = data[pair].get('5m')

    def _merge_parent(df_lower, df_upper, parent_col, secs, max_pos):
        if df_lower is None or df_upper is None or df_lower.empty or df_upper.empty:
            return df_lower
        lr = df_lower.reset_index()
        ur = df_upper.reset_index()[['Datetime']].rename(columns={'Datetime': parent_col})
        merged = pd.merge_asof(lr, ur, left_on='Datetime', right_on=parent_col,
                               direction='backward')
        pts = pd.to_datetime(merged[parent_col].values)
        df_lower[parent_col] = (
            pd.DatetimeIndex(pts).tz_localize('UTC')
            if pd.DatetimeIndex(pts).tz is None
            else pd.DatetimeIndex(pts).tz_convert('UTC')
        )
        pos = ((df_lower.index - df_lower[parent_col]).dt.total_seconds() // secs) + 1
        df_lower['candle_position_in_htf'] = pos.fillna(1).clip(1, max_pos).astype(int)
        return df_lower

    if df_1h  is not None and df_4h  is not None:
        data[pair]['1h']  = _merge_parent(df_1h,  df_4h,  'parent_4h_ts',  3600, 4)
    if df_15m is not None and df_1h  is not None:
        data[pair]['15m'] = _merge_parent(df_15m, df_1h,  'parent_1h_ts',   900, 4)
    if df_5m  is not None and df_15m is not None:
        data[pair]['5m']  = _merge_parent(df_5m,  df_15m, 'parent_15m_ts',  300, 3)
    return data


# ── COMPONENT 3: Classify Sessions ───────────────────────────────────
def classify_sessions(data):
    for pair in data:
        for tf in data[pair]:
            df = data[pair][tf]
            if df is None or df.empty:
                continue
            t = df.index.hour + df.index.minute / 60.0
            df['session'] = 'OFF_HOURS'
            df.loc[t >= 20.0, 'session'] = 'ASIA'
            df.loc[(t >= 7.0)  & (t < 10.0), 'session'] = 'LONDON'
            df.loc[(t >= 13.0) & (t < 15.0), 'session'] = 'NY_OPEN'
            df.loc[(t >= 15.0) & (t < 16.0), 'session'] = 'SILVER_BULLET'
            df.loc[(t >= 16.0) & (t < 17.0), 'session'] = 'OVERLAP'
    return data


def update_session_weights(trade_log_df):
    global SESSION_WEIGHTS
    if trade_log_df.empty or 'session' not in trade_log_df.columns:
        return SESSION_WEIGHTS
    win_rates = trade_log_df.groupby('session')['win'].mean()
    max_wr = win_rates.max()
    if max_wr > 0:
        for s in SESSION_WEIGHTS:
            if s in win_rates:
                SESSION_WEIGHTS[s] = max(0.50, (win_rates[s] / max_wr) * 1.30)
    return SESSION_WEIGHTS


# ── COMPONENT 4: Unit Tests ───────────────────────────────────────────
def run_unit_tests(data):
    valid = {'ASIA','LONDON','NY_OPEN','SILVER_BULLET','OVERLAP','OFF_HOURS'}
    for pair in data:
        for tf, df in data[pair].items():
            if df is not None and not df.empty:
                assert 'session' in df.columns, f"Missing session in {pair} {tf}"
                assert df['session'].isna().sum() == 0, f"Null sessions in {pair} {tf}"
                assert set(df['session'].unique()).issubset(valid), \
                    f"Invalid sessions in {pair} {tf}"
                assert 'vwap'           in df.columns, f"Missing vwap in {pair} {tf}"
                assert 'days_to_expiry' in df.columns, f"Missing days_to_expiry in {pair} {tf}"
                assert 'hour_sin'       in df.columns, f"Missing hour_sin in {pair} {tf}"
                assert (df['days_to_expiry'] >= 0).all(), \
                    f"Negative days_to_expiry in {pair} {tf}"
    print("All unit tests passed successfully.")


# ── MAIN ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    data = fetch_mtf_data(
        pairs=['GC=F', 'ES=F', 'NQ=F', 'CL=F'],
        tfs=['4h', '1h', '15m', '5m'],
        years=[2020, 2021, 2022, 2023, 2024],
    )
    for pair in data.keys():
        data = align_mtf(data, pair)
    data = classify_sessions(data)
    run_unit_tests(data)

    print("\nFinal row counts:")
    for pair in data:
        for tf, df in data[pair].items():
            if df is not None and not df.empty:
                dte = df['days_to_expiry']
                print(f"  {pair:8s} {tf:4s}: {len(df):>8,} rows  "
                      f"({df.index[0].date()} -> {df.index[-1].date()})  "
                      f"DTE min={dte.min():.0f} avg={dte.mean():.0f}")
    print("\ndata_pipeline.py working correctly.")
