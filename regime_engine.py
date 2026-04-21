"""
regime_engine.py — NEW FILE
S-Tier regime features for the ICT ML futures model.

Computes per-bar:
  hmm_regime          — 0=bear, 1=sideways, 2=bull  (Hidden Markov Model, 3 states)
  hv5_hv20_ratio      — HV(5)/HV(20): >1.2 expanding, <0.8 contracting
  hv5_zscore          — z-score of HV5 over rolling 60-bar window
  hurst_exponent      — >0.55 trending, <0.45 mean-reverting, ≈0.5 random
  adx_14              — ADX(14): >25 trending, <20 ranging
  adx_di_plus         — +DI directional indicator
  adx_di_minus        — -DI directional indicator
  is_trending_regime  — 1 if ADX>25 AND HMM in trend state, else 0 (gate feature)
  vol_regime          — 'expanding' | 'contracting' | 'neutral'

Usage (called from feature_engineer.py):
    from regime_engine import compute_regime_features
    regime_df = compute_regime_features(df_1h)
    for col in regime_df.columns:
        df[col] = regime_df[col]
"""

import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

# ── HMM dependency — graceful fallback ───────────────────────────────
try:
    from hmmlearn import hmm as _hmm_lib
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    print("[regime_engine] WARNING: hmmlearn not installed. "
          "HMM regime will use rolling-return fallback.\n"
          "  Install: pip install hmmlearn")


# ═══════════════════════════════════════════════════════════════════════
# HISTORICAL VOLATILITY
# ═══════════════════════════════════════════════════════════════════════

def _log_returns(close: np.ndarray) -> np.ndarray:
    with np.errstate(divide='ignore', invalid='ignore'):
        lr = np.log(close[1:] / close[:-1])
    return np.where(np.isfinite(lr), lr, 0.0)


def _rolling_hv(log_ret: np.ndarray, window: int) -> np.ndarray:
    """Annualised historical vol from log returns, rolling window."""
    n   = len(log_ret)
    out = np.full(n, np.nan)
    for i in range(window - 1, n):
        s = log_ret[i - window + 1: i + 1]
        out[i] = np.std(s, ddof=1) * np.sqrt(252)
    return out


# ═══════════════════════════════════════════════════════════════════════
# HURST EXPONENT (simplified R/S method, rolling 100-bar)
# ═══════════════════════════════════════════════════════════════════════

def _hurst_rs(series: np.ndarray) -> float:
    """Estimate Hurst exponent via R/S analysis on a price window."""
    n = len(series)
    if n < 20:
        return 0.5
    lags   = [2, 4, 8, 16, min(32, n // 2)]
    rs_vals = []
    lag_vals = []
    for lag in lags:
        if lag >= n:
            continue
        chunks = [series[i: i + lag] for i in range(0, n - lag, lag)]
        if not chunks:
            continue
        rs_chunk = []
        for c in chunks:
            m  = np.mean(c)
            dv = np.cumsum(c - m)
            r  = np.ptp(dv)
            s  = np.std(c, ddof=1)
            if s > 0:
                rs_chunk.append(r / s)
        if rs_chunk:
            rs_vals.append(np.mean(rs_chunk))
            lag_vals.append(lag)

    if len(rs_vals) < 2:
        return 0.5
    try:
        h, _ = np.polyfit(np.log(lag_vals), np.log(rs_vals), 1)
        return float(np.clip(h, 0.0, 1.0))
    except Exception:
        return 0.5


def _rolling_hurst(close: np.ndarray, window: int = 100) -> np.ndarray:
    n   = len(close)
    out = np.full(n, 0.5)
    for i in range(window - 1, n):
        out[i] = _hurst_rs(close[i - window + 1: i + 1])
    return out


# ═══════════════════════════════════════════════════════════════════════
# ADX (14) — Average Directional Index
# ═══════════════════════════════════════════════════════════════════════

def _compute_adx(high: np.ndarray, low: np.ndarray,
                 close: np.ndarray, period: int = 14
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (ADX, +DI, -DI) arrays."""
    n  = len(close)
    tr = np.zeros(n)
    pm = np.zeros(n)   # +DM
    mm = np.zeros(n)   # -DM

    for i in range(1, n):
        hl  = high[i]  - low[i]
        hpc = abs(high[i]  - close[i - 1])
        lpc = abs(low[i]   - close[i - 1])
        tr[i] = max(hl, hpc, lpc)

        up   = high[i]  - high[i - 1]
        down = low[i - 1] - low[i]
        pm[i] = up   if (up > down and up > 0)   else 0.0
        mm[i] = down if (down > up and down > 0) else 0.0

    # Wilder smoothing
    def _wilder(arr, p):
        out = np.zeros(n)
        out[p] = np.sum(arr[1: p + 1])
        for i in range(p + 1, n):
            out[i] = out[i - 1] - out[i - 1] / p + arr[i]
        return out

    atr_w = _wilder(tr, period)
    pdm_w = _wilder(pm, period)
    mdm_w = _wilder(mm, period)

    with np.errstate(divide='ignore', invalid='ignore'):
        pdi = np.where(atr_w > 0, 100 * pdm_w / atr_w, 0.0)
        mdi = np.where(atr_w > 0, 100 * mdm_w / atr_w, 0.0)
        dx  = np.where((pdi + mdi) > 0, 100 * np.abs(pdi - mdi) / (pdi + mdi), 0.0)

    adx = np.zeros(n)
    start = period * 2
    if start < n:
        adx[start] = np.mean(dx[period: start + 1])
        for i in range(start + 1, n):
            adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period

    return adx, pdi, mdi


# ═══════════════════════════════════════════════════════════════════════
# HMM REGIME
# ═══════════════════════════════════════════════════════════════════════

def _hmm_regime(log_ret: np.ndarray, n_components: int = 3,
                n_iter: int = 100) -> np.ndarray:
    """
    Fit a GaussianHMM with 3 hidden states on log returns + |return|.
    States are labelled by mean return: highest=bull(2), lowest=bear(0), mid=sideways(1).
    Returns integer array [0=bear, 1=sideways, 2=bull].
    """
    n = len(log_ret)
    out = np.ones(n, dtype=np.int8)   # default sideways

    if not HMM_AVAILABLE:
        # Fallback: sign-based regime from 20-bar rolling return
        roll20 = pd.Series(log_ret).rolling(20, min_periods=5).sum().values
        out[roll20 >  0.005] = 2
        out[roll20 < -0.005] = 0
        return out

    X = np.column_stack([log_ret, np.abs(log_ret)])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        model = _hmm_lib.GaussianHMM(
            n_components=n_components,
            covariance_type='diag',
            n_iter=n_iter,
            random_state=42,
            verbose=False,
        )
        model.fit(X)
        hidden = model.predict(X)

        # Label states by mean return of each hidden state
        means = [log_ret[hidden == s].mean() if (hidden == s).any() else 0.0
                 for s in range(n_components)]
        rank  = np.argsort(means)       # rank[0]=lowest mean, rank[2]=highest
        label_map = {rank[0]: 0,        # bear
                     rank[1]: 1,        # sideways
                     rank[2]: 2}        # bull
        out = np.array([label_map[s] for s in hidden], dtype=np.int8)
    except Exception as e:
        print(f"  [HMM] Fitting failed ({e}) — using fallback.")
        roll20 = pd.Series(log_ret).rolling(20, min_periods=5).sum().values
        out[roll20 >  0.005] = 2
        out[roll20 < -0.005] = 0

    return out


# ═══════════════════════════════════════════════════════════════════════
# MAIN PUBLIC FUNCTION
# ═══════════════════════════════════════════════════════════════════════

def compute_regime_features(df: pd.DataFrame,
                             hurst_window: int = 100,
                             hv_short: int = 5,
                             hv_long: int = 20,
                             adx_period: int = 14,
                             zscore_window: int = 60) -> pd.DataFrame:
    """
    Compute all regime features from an OHLCV DataFrame.

    Parameters
    ----------
    df            : DataFrame with columns Open, High, Low, Close, Volume
    hurst_window  : lookback bars for Hurst estimation (default 100)
    hv_short      : short vol window in bars (default 5)
    hv_long       : long vol window in bars (default 20)
    adx_period    : ADX smoothing period (default 14)
    zscore_window : rolling window for HV z-score normalisation (default 60)

    Returns
    -------
    DataFrame with same index as df, columns:
        hmm_regime, hv5_hv20_ratio, hv5_zscore, hurst_exponent,
        adx_14, adx_di_plus, adx_di_minus, is_trending_regime
    """
    close = df['Close'].values.astype(np.float64)
    high  = df['High'].values.astype(np.float64)
    low   = df['Low'].values.astype(np.float64)
    n     = len(close)

    print(f"  [regime_engine] Computing regime features for {n:,} bars...")

    # ── Log returns ──────────────────────────────────────────────────
    lr      = _log_returns(close)
    lr_full = np.concatenate([[0.0], lr])    # pad to match df length

    # ── HMM regime ───────────────────────────────────────────────────
    print("    HMM regime...")
    hmm_reg = _hmm_regime(lr_full)

    # ── Historical volatility ─────────────────────────────────────────
    print("    Historical volatility...")
    hv5  = _rolling_hv(lr_full, hv_short)
    hv20 = _rolling_hv(lr_full, hv_long)

    with np.errstate(divide='ignore', invalid='ignore'):
        hv_ratio = np.where(hv20 > 1e-8, hv5 / hv20, 1.0)

    # Z-score of HV5 over rolling window
    hv5_s  = pd.Series(hv5)
    hv5_zs = ((hv5_s - hv5_s.rolling(zscore_window, min_periods=10).mean()) /
               hv5_s.rolling(zscore_window, min_periods=10).std().replace(0, np.nan)
               ).fillna(0.0).values

    # ── Hurst exponent ────────────────────────────────────────────────
    print("    Hurst exponent (this may take a moment)...")
    hurst = _rolling_hurst(close, hurst_window)

    # ── ADX ──────────────────────────────────────────────────────────
    print("    ADX...")
    adx, pdi, mdi = _compute_adx(high, low, close, adx_period)

    # ── Composite gate: trending regime ──────────────────────────────
    # 1 only when BOTH ADX>25 AND HMM is in a trend state (not sideways)
    is_trending = ((adx > 25) & (hmm_reg != 1)).astype(np.int8)

    out = pd.DataFrame({
        'hmm_regime':        hmm_reg.astype(np.int8),
        'hv5_hv20_ratio':    hv_ratio.astype(np.float32),
        'hv5_zscore':        hv5_zs.astype(np.float32),
        'hurst_exponent':    hurst.astype(np.float32),
        'adx_14':            adx.astype(np.float32),
        'adx_di_plus':       pdi.astype(np.float32),
        'adx_di_minus':      mdi.astype(np.float32),
        'is_trending_regime': is_trending,
    }, index=df.index)

    # Stats
    regime_counts = pd.Series(hmm_reg).value_counts().sort_index()
    print(f"    HMM states — bear(0):{regime_counts.get(0,0):,}  "
          f"sideways(1):{regime_counts.get(1,0):,}  "
          f"bull(2):{regime_counts.get(2,0):,}")
    print(f"    ADX>25 (trending): {(adx>25).sum():,} bars "
          f"({100*(adx>25).mean():.1f}%)")
    print(f"    HV ratio range: {np.nanmin(hv_ratio):.2f} – {np.nanmax(hv_ratio):.2f}")
    print(f"    Hurst range:    {np.nanmin(hurst):.2f} – {np.nanmax(hurst):.2f}")
    print(f"  [regime_engine] Done.")

    return out


# ── Lightweight version for live inference (no HMM, just indicators) ─
def compute_regime_features_live(df: pd.DataFrame) -> dict:
    """
    Fast version for live trading — no HMM refitting (uses last state).
    Returns a dict of scalar regime values for the last bar.
    """
    close = df['Close'].values.astype(np.float64)
    high  = df['High'].values.astype(np.float64)
    low   = df['Low'].values.astype(np.float64)

    lr = _log_returns(close)
    lr_full = np.concatenate([[0.0], lr])

    hv5  = _rolling_hv(lr_full, 5)
    hv20 = _rolling_hv(lr_full, 20)
    hv_r = hv5[-1] / hv20[-1] if hv20[-1] > 1e-8 else 1.0

    adx, pdi, mdi = _compute_adx(high, low, close, 14)

    # Simple regime from rolling return (HMM too slow to refit live)
    roll = lr_full[-20:].sum()
    if roll > 0.005:
        regime = 2
    elif roll < -0.005:
        regime = 0
    else:
        regime = 1

    return {
        'hmm_regime':         regime,
        'hv5_hv20_ratio':     float(hv_r),
        'adx_14':             float(adx[-1]),
        'adx_di_plus':        float(pdi[-1]),
        'adx_di_minus':       float(mdi[-1]),
        'is_trending_regime': int(adx[-1] > 25 and regime != 1),
    }


if __name__ == '__main__':
    # Quick self-test with synthetic data
    np.random.seed(42)
    n    = 500
    idx  = pd.date_range('2023-01-01', periods=n, freq='1h', tz='UTC')
    rng  = np.random.randn(n).cumsum() * 5 + 2000
    df_t = pd.DataFrame({
        'Open':  rng,
        'High':  rng + np.abs(np.random.randn(n)) * 3,
        'Low':   rng - np.abs(np.random.randn(n)) * 3,
        'Close': rng + np.random.randn(n),
        'Volume': np.random.randint(1000, 5000, n),
    }, index=idx)

    result = compute_regime_features(df_t)
    print("\nSample regime output (last 5 rows):")
    print(result.tail())
    print("\nregime_engine.py self-test passed.")
