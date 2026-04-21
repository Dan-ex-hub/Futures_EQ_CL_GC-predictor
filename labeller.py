"""
labeller.py — UPGRADED: Triple Barrier Method

UPGRADE vs original OTE-aware labeller:
  ✦ Triple Barrier labels (López de Prado) replace simple first-touch:
      Upper barrier  = entry + RR * ATR * atr_sl_mult
      Lower barrier  = entry - ATR * atr_sl_mult
      Time barrier   = forward_bars (timeout → label = 0)
      → First barrier touched wins.

  ✦ ATR-normalised RR stored as float column `tb_rr_achieved`:
      Actual forward return divided by stop distance.
      Model can learn QUALITY of wins, not just binary outcome.

  ✦ `tb_timeout` flag: 1 if trade closed by time barrier (no clean resolution).
      Useful for filtering noisy signals in meta-label model.

  ✦ OTE dynamic RR (confluence-based 1:2 / 1:3) preserved exactly.
  ✦ All per-pair settings preserved exactly.
  ✦ All skip logic preserved exactly.

New columns in labelled_features.csv:
    label           — 0 (loss/timeout) or 1 (win)
    tb_rr_achieved  — float: actual RR multiple achieved (0 if loss)
    tb_timeout      — 1 if timeout, 0 if clean win/loss
"""

import os
import pandas as pd
import numpy as np

# ── Per-pair settings (unchanged) ────────────────────────────────────
ATR_SL_MULT  = 1.0
RR           = 1.5
FORWARD_BARS = 24
ENTRY_DELAY  = 1
MIN_ATR      = 1e-6

PAIR_SETTINGS = {
    'GC=F': {'atr_sl_mult': 1.0, 'rr': 1.5, 'forward_bars': 24},
    'ES=F': {'atr_sl_mult': 0.5, 'rr': 1.2, 'forward_bars': 48},
    'NQ=F': {'atr_sl_mult': 0.5, 'rr': 1.2, 'forward_bars': 48},
    'CL=F': {'atr_sl_mult': 0.5, 'rr': 1.2, 'forward_bars': 48},
}

OTE_FORWARD_BARS = {
    'GC=F': 48,
    'ES=F': 60,
    'NQ=F': 60,
    'CL=F': 60,
}


# ═══════════════════════════════════════════════════════════════════════
# TRIPLE BARRIER CORE
# ═══════════════════════════════════════════════════════════════════════

def _triple_barrier(window_bars: pd.DataFrame,
                    entry_price: float,
                    sl_price: float,
                    tp_price: float,
                    is_long: bool) -> tuple[int, float, int]:
    """
    Simulate triple barrier on a window of 5m OHLCV bars.

    Returns
    -------
    (label, rr_achieved, timeout)
      label        : 1=win, 0=loss/timeout
      rr_achieved  : actual RR multiple (exit_price - entry) / sl_dist
                     negative = loss, 0 = timeout
      timeout      : 1 if time barrier hit first, else 0
    """
    sl_dist = abs(entry_price - sl_price)
    if sl_dist < MIN_ATR:
        return 0, 0.0, 1

    for _, bar in window_bars.iterrows():
        bar_high = float(bar['High'])
        bar_low  = float(bar['Low'])

        if is_long:
            if bar_high >= tp_price:
                rr = (tp_price - entry_price) / sl_dist
                return 1, float(rr), 0
            if bar_low <= sl_price:
                rr = (sl_price - entry_price) / sl_dist   # negative
                return 0, float(rr), 0
        else:
            if bar_low <= tp_price:
                rr = (entry_price - tp_price) / sl_dist
                return 1, float(rr), 0
            if bar_high >= sl_price:
                rr = (entry_price - sl_price) / sl_dist   # negative
                return 0, float(rr), 0

    # Time barrier — no clean resolution
    last_close = float(window_bars['Close'].iloc[-1])
    if is_long:
        rr_timeout = (last_close - entry_price) / sl_dist
    else:
        rr_timeout = (entry_price - last_close) / sl_dist
    return 0, float(rr_timeout), 1


# ═══════════════════════════════════════════════════════════════════════
# MAIN LABELLING FUNCTION
# ═══════════════════════════════════════════════════════════════════════

def label_signals(df_signals: pd.DataFrame,
                  df_5m_by_pair: dict) -> pd.DataFrame:
    """
    Labels each signal row using triple barrier method.
    OTE rows: use OTE engine SL/TP with dynamic RR.
    Non-OTE rows: ATR-based SL/TP.
    """
    results = []

    for pair, group in df_signals.groupby('pair'):
        cfg          = PAIR_SETTINGS.get(pair, {
            'atr_sl_mult': ATR_SL_MULT, 'rr': RR, 'forward_bars': FORWARD_BARS})
        pair_sl_mult = cfg['atr_sl_mult']
        pair_rr      = cfg['rr']
        pair_fwd     = cfg['forward_bars']
        ote_fwd      = OTE_FORWARD_BARS.get(pair, pair_fwd * 2)

        print(f"  [{pair}] non-OTE: SL={pair_sl_mult}xATR RR={pair_rr} "
              f"win={pair_fwd*5}min | OTE: win={ote_fwd*5}min")

        df_5m = df_5m_by_pair.get(pair)
        if df_5m is None or df_5m.empty:
            print(f"  WARNING: No 5m data for {pair}, skipping {len(group)} rows")
            g = group.copy()
            g['label'] = g['tb_rr_achieved'] = g['tb_timeout'] = 0
            g['skipped'] = True
            g['label_source'] = 'skip'
            results.append(g)
            continue

        if df_5m.index.tz is None:
            df_5m.index = df_5m.index.tz_localize('UTC')

        df_5m_sorted = df_5m.sort_index()
        labels, rrs, timeouts, skipped, label_sources = [], [], [], [], []

        for _, row in group.iterrows():
            ts = row.name if isinstance(row.name, pd.Timestamp) else pd.Timestamp(row.name)
            if ts.tz is None:
                ts = ts.tz_localize('UTC')

            atr       = max(float(row.get('atr_14_1h', 0.001)), MIN_ATR)
            trade_dir = int(row.get('trade_dir', 1))

            future_bars = df_5m_sorted[df_5m_sorted.index > ts]

            if len(future_bars) < ENTRY_DELAY + 2:
                labels.append(0); rrs.append(0.0); timeouts.append(1)
                skipped.append(True); label_sources.append('skip')
                continue

            entry_bar   = future_bars.iloc[ENTRY_DELAY]
            entry_price = float(entry_bar['Close'])

            # ── Choose OTE or ATR mode ───────────────────────────────
            ote_in_zone  = float(row.get('ote_in_zone', 0.0))
            ote_sl_price = float(row.get('ote_sl_price', 0.0))
            ote_tp_price = float(row.get('ote_tp_price', 0.0))
            ote_direction = float(row.get('ote_direction', 0.0))

            use_ote = (ote_in_zone == 1.0 and ote_sl_price > 0
                       and ote_tp_price > 0 and ote_direction != 0)

            if use_ote:
                confluence = float(row.get('ote_confluence_score', 0.0))
                if confluence < 4.0:
                    labels.append(0); rrs.append(0.0); timeouts.append(0)
                    skipped.append(True); label_sources.append('skip_low_confluence')
                    continue

                rr_mult = 3.0 if confluence >= 6.0 else 2.0
                is_long = (ote_direction == 1.0)
                sl      = ote_sl_price
                sl_dist = abs(entry_price - sl)
                tp      = entry_price + rr_mult * sl_dist if is_long \
                          else entry_price - rr_mult * sl_dist
                fwd_bars   = ote_fwd
                label_src  = f'ote_rr{rr_mult:.0f}'
            else:
                sl_dist = atr * pair_sl_mult
                tp_dist = sl_dist * pair_rr
                is_long = (trade_dir == 1)
                if is_long:
                    sl = entry_price - sl_dist
                    tp = entry_price + tp_dist
                else:
                    sl = entry_price + sl_dist
                    tp = entry_price - tp_dist
                fwd_bars  = pair_fwd
                label_src = 'atr'

            # Sanity check: SL and TP must be on correct side of entry
            if is_long and not (sl < entry_price < tp):
                labels.append(0); rrs.append(0.0); timeouts.append(0)
                skipped.append(True); label_sources.append('skip')
                continue
            if not is_long and not (tp < entry_price < sl):
                labels.append(0); rrs.append(0.0); timeouts.append(0)
                skipped.append(True); label_sources.append('skip')
                continue

            window = future_bars.iloc[ENTRY_DELAY: ENTRY_DELAY + fwd_bars]
            if window.empty:
                labels.append(0); rrs.append(0.0); timeouts.append(1)
                skipped.append(True); label_sources.append('skip')
                continue

            # ── TRIPLE BARRIER ───────────────────────────────────────
            lbl, rr_ach, tout = _triple_barrier(window, entry_price, sl, tp, is_long)

            labels.append(lbl)
            rrs.append(rr_ach)
            timeouts.append(tout)
            skipped.append(False)
            label_sources.append(label_src)

        group             = group.copy()
        group['label']        = labels
        group['tb_rr_achieved'] = rrs
        group['tb_timeout']   = timeouts
        group['skipped']      = skipped
        group['label_source'] = label_sources

        # Per-source stats
        not_skip = group[~group['skipped']]
        for src in not_skip['label_source'].unique():
            sub = not_skip[not_skip['label_source'] == src]
            wr  = sub['label'].mean()
            avg_rr = sub.loc[sub['label'] == 1, 'tb_rr_achieved'].mean()
            avg_rr_disp = 0.0 if (pd.isna(avg_rr) or np.isnan(avg_rr)) else avg_rr
            print(f"    {src}: {len(sub):,}  wr={100*wr:.1f}%  "
                  f"avg_rr={avg_rr_disp:.2f}x")

        wins  = sum(labels)
        total = len(labels)
        print(f"  Labelled {pair}: {wins:,}/{total:,} = "
              f"{100*wins/max(total,1):.1f}% win rate")
        results.append(group)

    return pd.concat(results)


def run_labeller():
    print("Labeller — Triple Barrier Method (UPGRADED)")
    print("=" * 55)

    feat_path = 'features/feature_matrix.csv'
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"Run feature_engineer.py first. {feat_path} not found.")

    df = pd.read_csv(feat_path, index_col='signal_ts', parse_dates=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')

    pairs = df['pair'].unique().tolist()
    print(f"  Loaded {len(df):,} signals for: {pairs}")

    if 'ote_in_zone' in df.columns:
        ote_count = (df['ote_in_zone'] == 1).sum()
        print(f"  OTE in-zone: {ote_count:,} ({100*ote_count/len(df):.1f}%)")

    print("\nFetching 5m data...")
    try:
        from data_pipeline import fetch_mtf_data
        data = fetch_mtf_data(pairs=pairs, years=[2020, 2021, 2022, 2023, 2024])
        df_5m_by_pair = {}
        for pair in pairs:
            if pair in data and '5m' in data[pair]:
                df_5m_by_pair[pair] = data[pair]['5m']
                print(f"  {pair} 5m: {len(df_5m_by_pair[pair]):,} candles")
    except Exception as e:
        raise RuntimeError(f"Could not load 5m data: {e}")

    print("\nRunning triple barrier labelling...")
    df_labelled = label_signals(df, df_5m_by_pair)

    not_skipped = df_labelled[~df_labelled['skipped']]
    wins   = (not_skipped['label'] == 1).sum()
    losses = (not_skipped['label'] == 0).sum()
    skip   = df_labelled['skipped'].sum()
    total  = wins + losses
    wr     = wins / total if total > 0 else 0
    timeouts = not_skipped['tb_timeout'].sum()
    avg_rr_wins = not_skipped.loc[not_skipped['label'] == 1, 'tb_rr_achieved'].mean()

    print(f"\nWIN: {wins:,}  LOSS: {losses:,}  SKIP: {skip:,}  TIMEOUT: {timeouts:,}")
    print(f"Overall win rate:   {100*wr:.1f}%")
    print(f"Avg RR on wins:     {avg_rr_wins:.2f}x")
    print(f"Timeout rate:       {100*timeouts/max(total,1):.1f}%")

    print("\nPer-pair win rates:")
    for pair in pairs:
        p  = not_skipped[not_skipped['pair'] == pair]
        pw = (p['label'] == 1).sum()
        pt = len(p)
        avg_rr = p.loc[p['label']==1, 'tb_rr_achieved'].mean()
        avg_rr_disp = 0.0 if (pt == 0 or pw == 0 or pd.isna(avg_rr)) else avg_rr
        print(f"  {pair}: {pw:,}/{pt:,} = {100*pw/max(pt,1):.1f}%  "
              f"avg_rr={avg_rr_disp:.2f}x")

    # Save (drop internal skipped/label_source cols)
    out_cols = [c for c in df_labelled.columns
                if c not in ('skipped', 'label_source')]
    df_out = df_labelled[out_cols].copy()
    os.makedirs('features', exist_ok=True)
    df_out.to_csv('features/labelled_features.csv')
    print(f"\nSaved features/labelled_features.csv  ({len(df_out):,} rows)")
    print(f"New columns: label, tb_rr_achieved, tb_timeout")

    assert 'label' in df_out.columns
    assert df_out['label'].isin([0, 1]).all()
    assert not df_out['label'].isna().any()
    assert len(df_out) > 1000

    if wr < 0.20:
        print(f"\nWARNING: Win rate {100*wr:.1f}% very low.")
    elif wr > 0.70:
        print(f"\nWARNING: Win rate {100*wr:.1f}% suspiciously high — check for lookahead.")
    else:
        print("\nAll assertions passed.")

    return df_out


if __name__ == '__main__':
    run_labeller()
