"""
diagnose_features.py — ICT + Futures Feature Diagnostic
Fixed version: correct filter direction + trade_dir sanity check
Changes vs previous:
  - poc_distance_atr block REMOVED (column no longer in feature matrix)
  - poc_distance (near, <0.5) removed from concepts dict
  - at_POC filter removed from maybe_filter calls
  - OTE MB size, MB break decisiveness, sweep depth, clean setup blocks ADDED
"""
import pandas as pd
import numpy as np
import os

path = 'features/labelled_features.csv'
if not os.path.exists(path):
    raise FileNotFoundError("Run labeller.py first.")

df = pd.read_csv(path, index_col='signal_ts', parse_dates=True)
print(f"Loaded {len(df):,} labelled signals")
base_wr = df['label'].mean()
print(f"Overall win rate: {100*base_wr:.1f}%")
print(f"Pairs: {df['pair'].unique().tolist()}\n")

# ── SANITY CHECK ─────────────────────────────────────────────────────
print("=" * 60)
print("  SANITY CHECK: trade_dir orientation\n")
long_wr  = df[df['trade_dir'] == 1]['label'].mean()
short_wr = df[df['trade_dir'] == 0]['label'].mean()
print(f"  Longs  (trade_dir=1): {100*long_wr:.1f}%  (n={(df['trade_dir']==1).sum():,})")
print(f"  Shorts (trade_dir=0): {100*short_wr:.1f}%  (n={(df['trade_dir']==0).sum():,})")
aligned_wr = df[((df['trade_dir']==1)&(df['htf_bias']==1))|((df['trade_dir']==0)&(df['htf_bias']==-1))]['label'].mean()
counter_wr = df[((df['trade_dir']==1)&(df['htf_bias']==-1))|((df['trade_dir']==0)&(df['htf_bias']==1))]['label'].mean()
print(f"\n  Aligned with HTF:    {100*aligned_wr:.1f}%")
print(f"  Counter to HTF:      {100*counter_wr:.1f}%")
TRADE_DIR_INVERTED = False
if counter_wr > aligned_wr + 0.05:
    print("\n  *** WARNING: trade_dir IS INVERTED — flipping for diagnostic ***")
    df['trade_dir'] = 1 - df['trade_dir']
    TRADE_DIR_INVERTED = True
else:
    print("  trade_dir orientation looks correct.")
print()

def check(label, col, buckets):
    print("=" * 60)
    print(f"  {label}  (col: {col})")
    print(f"  Base win rate: {100*base_wr:.1f}%\n")
    for bucket_label, mask in buckets:
        sub = df[mask]
        if len(sub) < 30:
            print(f"  {bucket_label:<45}: too few samples ({len(sub)})")
            continue
        wr = sub['label'].mean()
        edge = wr - base_wr
        bars = int(abs(edge) / 0.01)
        arrow = ('▲' * bars) if edge > 0 else ('▼' * bars)
        print(f"  {bucket_label:<45}: {100*wr:.1f}%  (n={len(sub):>6,})  edge={edge*100:+.1f}%  {arrow}")
    print()

check("ICT: HTF Bias Alignment", "htf_bias", [
    ("Long + Bull bias (ALIGNED)",    (df['trade_dir']==1)&(df['htf_bias']==1)),
    ("Long + Range bias",             (df['trade_dir']==1)&(df['htf_bias']==0)),
    ("Long + Bear bias (COUNTER)",    (df['trade_dir']==1)&(df['htf_bias']==-1)),
    ("Short + Bear bias (ALIGNED)",   (df['trade_dir']==0)&(df['htf_bias']==-1)),
    ("Short + Range bias",            (df['trade_dir']==0)&(df['htf_bias']==0)),
    ("Short + Bull bias (COUNTER)",   (df['trade_dir']==0)&(df['htf_bias']==1)),
])
check("ICT: MTF Aligned", "mtf_aligned", [
    ("Aligned (trade matches HTF)",   df['mtf_aligned']==1),
    ("Not aligned",                   df['mtf_aligned']==0),
])
check("ICT: Order Block Present", "ob_quality", [
    ("OB present (quality=10)",       df['ob_quality']==10),
    ("No OB (quality=0)",             df['ob_quality']==0),
])
q33 = df['fvg_size_atr'][df['fvg_size_atr']>0].quantile(0.33)
q66 = df['fvg_size_atr'][df['fvg_size_atr']>0].quantile(0.66)
check("ICT: FVG Size (in ATR units)", "fvg_size_atr", [
    ("No FVG (size=0)",               df['fvg_size_atr']==0),
    (f"Small FVG (0 < size <= {q33:.2f})",  (df['fvg_size_atr']>0)&(df['fvg_size_atr']<=q33)),
    (f"Medium FVG ({q33:.2f} < size <= {q66:.2f})", (df['fvg_size_atr']>q33)&(df['fvg_size_atr']<=q66)),
    (f"Large FVG (size > {q66:.2f})", df['fvg_size_atr']>q66),
])
check("ICT: Displacement Strength", "displacement_strength", [
    ("No displacement (0-1x ATR)",    df['displacement_strength']<=1),
    ("Moderate (1-2x ATR)",           (df['displacement_strength']>1)&(df['displacement_strength']<=2)),
    ("Strong (2-3x ATR)",             (df['displacement_strength']>2)&(df['displacement_strength']<=3)),
    ("Very strong (>3x ATR)",         df['displacement_strength']>3),
])
if 'bos_choch' in df.columns:
    check("ICT: BOS / CHOCH", "bos_choch", [
        ("No BOS/CHOCH (0)",          df['bos_choch']==0),
        ("BOS confirmed (1)",         df['bos_choch']==1),
        ("CHOCH confirmed (2)",       df['bos_choch']==2),
    ])
check("ICT: Liquidity Swept", "liquidity_swept", [
    ("Liquidity swept",               df['liquidity_swept']==1),
    ("No liquidity sweep",            df['liquidity_swept']==0),
])
check("ICT: Session Quality", "session_weight", [
    ("Top sessions (weight >= 1.15)", df['session_weight']>=1.15),
    ("Mid sessions (0.80-1.15)",      (df['session_weight']>=0.80)&(df['session_weight']<1.15)),
    ("Off hours (weight < 0.80)",     df['session_weight']<0.80),
])
check("ICT: AMD Phase", "amd_phase", [
    ("Distribution (2) — NY move",    df['amd_phase']==2),
    ("Manipulation (1) — London",     df['amd_phase']==1),
    ("Accumulation (0) — Asia",       df['amd_phase']==0),
    ("None (-1)",                     df['amd_phase']==-1),
])
has_delta = df['true_delta']!=0
q75 = df.loc[has_delta,'true_delta'].quantile(0.75) if has_delta.sum()>0 else 0
q25 = df.loc[has_delta,'true_delta'].quantile(0.25) if has_delta.sum()>0 else 0
check("FUTURES: True Delta (CME bid/ask)", "true_delta", [
    (f"Delta strongly positive (top 25%, >{q75:.1f})", df['true_delta']>q75),
    ("Delta mildly positive",          (df['true_delta']>0)&(df['true_delta']<=q75)),
    ("Delta zero (no ticks this hour)", df['true_delta']==0),
    ("Delta mildly negative",          (df['true_delta']<0)&(df['true_delta']>=q25)),
    (f"Delta strongly negative (bot 25%, <{q25:.1f})", df['true_delta']<q25),
])
check("FUTURES: Delta Aligned with Trade", "true_delta", [
    ("Long + positive delta (CONFIRMED)",  (df['trade_dir']==1)&(df['true_delta']>0)),
    ("Long + negative delta (DIVERGENCE)", (df['trade_dir']==1)&(df['true_delta']<0)),
    ("Short + negative delta (CONFIRMED)", (df['trade_dir']==0)&(df['true_delta']<0)),
    ("Short + positive delta (DIVERGENCE)",(df['trade_dir']==0)&(df['true_delta']>0)),
])
check("FUTURES: VWAP Deviation", "vwap_deviation", [
    ("Far above VWAP (>+1.5 ATR)",    df['vwap_deviation']>1.5),
    ("Above VWAP (0 to +1.5 ATR)",    (df['vwap_deviation']>0)&(df['vwap_deviation']<=1.5)),
    ("At VWAP (-0.5 to 0)",           (df['vwap_deviation']>=-0.5)&(df['vwap_deviation']<=0)),
    ("Below VWAP (-1.5 to -0.5 ATR)", (df['vwap_deviation']>=-1.5)&(df['vwap_deviation']<-0.5)),
    ("Far below VWAP (<-1.5 ATR)",    df['vwap_deviation']<-1.5),
])
check("FUTURES: VWAP + Trade Direction", "vwap_deviation", [
    ("Long below VWAP (ICT pullback)", (df['trade_dir']==1)&(df['vwap_deviation']<0)),
    ("Long above VWAP (extended)",     (df['trade_dir']==1)&(df['vwap_deviation']>=0)),
    ("Short above VWAP (ICT pullback)",(df['trade_dir']==0)&(df['vwap_deviation']>0)),
    ("Short below VWAP (extended)",    (df['trade_dir']==0)&(df['vwap_deviation']<=0)),
])
abs_q75 = df['absorption_score'].quantile(0.75)
check("FUTURES: Absorption Score", "absorption_score", [
    (f"High absorption (top 25%, >{abs_q75:.1f})", df['absorption_score']>abs_q75),
    ("Normal absorption",              (df['absorption_score']>0)&(df['absorption_score']<=abs_q75)),
    ("Low absorption (<1)",            df['absorption_score']<1),
])
check("FUTURES: Imbalance Ratio (Ask/Bid)", "imbalance_ratio", [
    ("Strong buy imbalance (ratio > 2)",   df['imbalance_ratio']>2),
    ("Mild buy imbalance (1-2)",           (df['imbalance_ratio']>=1)&(df['imbalance_ratio']<=2)),
    ("Balanced (0.5-1)",                   (df['imbalance_ratio']>=0.5)&(df['imbalance_ratio']<1)),
    ("Strong sell imbalance (ratio < 0.5)",df['imbalance_ratio']<0.5),
])
# poc_distance_atr block REMOVED — column no longer in feature matrix

if 'bos_choch' in df.columns and df['bos_choch'].max()>0:
    check("ICT: BOS/CHOCH + Bias", "bos_choch", [
        ("BOS + aligned HTF",          (df['bos_choch']>=1)&(df['mtf_aligned']==1)),
        ("BOS + NOT aligned HTF",      (df['bos_choch']>=1)&(df['mtf_aligned']==0)),
        ("No BOS + aligned HTF",       (df['bos_choch']==0)&(df['mtf_aligned']==1)),
        ("No BOS + not aligned",       (df['bos_choch']==0)&(df['mtf_aligned']==0)),
    ])

# ── NEW: OTE diagnostic blocks ────────────────────────────────────────
if 'ote_mb_size_atr' in df.columns:
    check("OTE: MB Size (ATR)", "ote_mb_size_atr", [
        ("No MB (size=0)",                    df['ote_mb_size_atr']==0),
        ("Small MB (0-0.5 ATR)",              (df['ote_mb_size_atr']>0)&(df['ote_mb_size_atr']<=0.5)),
        ("Medium MB (0.5-1.5 ATR)",           (df['ote_mb_size_atr']>0.5)&(df['ote_mb_size_atr']<=1.5)),
        ("Large MB (>1.5 ATR)",               df['ote_mb_size_atr']>1.5),
    ])

if 'ote_mb_break_atr' in df.columns:
    check("OTE: MB Break Decisiveness", "ote_mb_break_atr", [
        ("MB not broken (=0)",                df['ote_mb_break_atr']==0),
        ("Weak break (0-0.3 ATR past MB)",    (df['ote_mb_break_atr']>0)&(df['ote_mb_break_atr']<=0.3)),
        ("Strong break (>0.3 ATR past MB)",   df['ote_mb_break_atr']>0.3),
    ])

if 'ote_sweep_depth_atr' in df.columns:
    check("OTE: Sweep Depth", "ote_sweep_depth_atr", [
        ("Shallow sweep (<0.3 ATR)",          df['ote_sweep_depth_atr']<0.3),
        ("Normal sweep (0.3-1.0 ATR)",        (df['ote_sweep_depth_atr']>=0.3)&(df['ote_sweep_depth_atr']<1.0)),
        ("Deep sweep (>1.0 ATR)",             df['ote_sweep_depth_atr']>=1.0),
    ])

if 'ote_in_zone' in df.columns and 'ote_mb_conflict' in df.columns and 'ote_mtf_conflict' in df.columns:
    check("OTE: Clean Setup (all filters pass)", "ote_in_zone", [
        ("In zone + MB broken + MTF aligned",
            (df['ote_in_zone']==1)&(df['ote_mb_conflict']==0)&(df['ote_mtf_conflict']==0)),
        ("In zone + MB respected (should fail)",
            (df['ote_in_zone']==1)&(df['ote_mb_conflict']==1)),
        ("In zone + counter-HTF (should fail)",
            (df['ote_in_zone']==1)&(df['ote_mtf_conflict']==1)),
    ])

# ── OTE CONFLUENCE TIERS ─────────────────────────────────────────────
print("=" * 60)
print("  OTE CONFLUENCE TIERS\n")

if 'ote_confluence_score' in df.columns:
    in_zone = df[df['ote_in_zone'] == 1]
    if len(in_zone):
        print(f"  Base OTE win rate (all in-zone): "
              f"{100*in_zone['label'].mean():.1f}%  (n={len(in_zone):,})\n")

        for threshold in [2, 3, 4, 5, 6, 7, 8]:
            sub = in_zone[in_zone['ote_confluence_score'] >= threshold]
            if len(sub) < 30:
                continue
            wr = sub['label'].mean()
            # At 1:2 RR, breakeven is 33.3%. At 1:3, breakeven is 25%.
            pf_12 = (wr * 2.0) / (1.0 - wr) if wr < 1 else float('inf')
            pf_13 = (wr * 3.0) / (1.0 - wr) if wr < 1 else float('inf')
            print(f"  Score >= {threshold}: n={len(sub):>5,}  wr={100*wr:.1f}%  "
                  f"PF@1:2={pf_12:.2f}  PF@1:3={pf_13:.2f}")

        # Show A / A+ setup counts
        if 'ote_setup_A' in df.columns:
            a_count = (in_zone['ote_setup_A'] == 1).sum()
            ap_count = (in_zone['ote_setup_Ap'] == 1).sum() if 'ote_setup_Ap' in df.columns else 0
            print(f"\n  A setups (score>=4):  {a_count:,}  ({100*a_count/len(in_zone):.1f}% of in-zone)")
            print(f"  A+ setups (score>=6): {ap_count:,}  ({100*ap_count/len(in_zone):.1f}% of in-zone)")
    else:
        print("  No OTE in-zone signals found.")
else:
    print("  ote_confluence_score column not found — re-run feature_engineer.py")
print()

# ── Confluence ───────────────────────────────────────────────────────
print("=" * 60)
print(f"  COMBINED: Confluence Stack  (base: {100*base_wr:.1f}%)\n")
def confluence_score(row):
    score = 0
    td = row.get('trade_dir', 1)
    if row.get('fvg_size_atr', 0) > 0:          score += 1
    if row.get('displacement_strength', 0) > 1:  score += 1
    if row.get('bos_choch', 0) >= 1:              score += 1
    if row.get('session_weight', 0) >= 1.15:      score += 1
    if row.get('amd_phase', -1) == 2:             score += 1
    if td==1 and row.get('htf_bias',0)==1:        score += 1
    if td==0 and row.get('htf_bias',0)==-1:       score += 1
    return score
df['confluence'] = df.apply(confluence_score, axis=1)
for i in range(8):
    sub = df[df['confluence']==i]
    if len(sub)<10: continue
    wr = sub['label'].mean()
    print(f"  Confluence {i}/7: {100*wr:.1f}%  (n={len(sub):>6,})  edge={100*(wr-base_wr):+.1f}%")

# ── Summary ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  SUMMARY: Edge per concept\n")
concepts = {
    'fvg_size_atr (any FVG)':          df[df['fvg_size_atr']>0]['label'].mean(),
    'displacement (>2x ATR)':          df[df['displacement_strength']>2]['label'].mean(),
    'bos_choch (BOS=1)':               df[df['bos_choch']==1]['label'].mean() if 'bos_choch' in df.columns else np.nan,
    'session (top >=1.15)':            df[df['session_weight']>=1.15]['label'].mean(),
    'amd_phase (distribution=2)':      df[df['amd_phase']==2]['label'].mean(),
    'htf_bias (aligned longs)':        df[(df['htf_bias']==1)&(df['trade_dir']==1)]['label'].mean(),
    'htf_bias (aligned shorts)':       df[(df['htf_bias']==-1)&(df['trade_dir']==0)]['label'].mean(),
    'ob_quality (present)':            df[df['ob_quality']==10]['label'].mean(),
    'vwap (long below vwap)':          df[(df['trade_dir']==1)&(df['vwap_deviation']<0)]['label'].mean(),
    'vwap (long above vwap)':          df[(df['trade_dir']==1)&(df['vwap_deviation']>=0)]['label'].mean(),
    'true_delta (aligned long)':       df[(df['trade_dir']==1)&(df['true_delta']>0)]['label'].mean(),
    'absorption (high)':               df[df['absorption_score']>abs_q75]['label'].mean(),
    'liquidity_swept (yes)':           df[df['liquidity_swept']==1]['label'].mean(),
}
# OTE clean setup concept (added)
if 'ote_in_zone' in df.columns and 'ote_mb_conflict' in df.columns and 'ote_mtf_conflict' in df.columns:
    clean_mask = (df['ote_in_zone']==1) & (df['ote_mb_conflict']==0) & (df['ote_mtf_conflict']==0)
    if clean_mask.sum() >= 30:
        concepts['ote_clean_setup (in_zone+no_mb+mtf_ok)'] = df[clean_mask]['label'].mean()

for name, wr_val in sorted(concepts.items(), key=lambda x: -x[1]):
    if pd.isna(wr_val): continue
    edge = wr_val - base_wr
    tag = "USEFUL ✓" if edge>=0.03 else ("HARMFUL ✗" if edge<=-0.03 else "NEUTRAL ~")
    print(f"  {name:<45}: {100*wr_val:.1f}%  edge={edge*100:+.1f}%  {tag}")
print(f"\nBase win rate: {100*base_wr:.1f}%")

# ── CORRECT FILTERS ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  CORRECT HARD FILTERS: remove only BELOW-BASE rows\n")
remove_masks = []
def maybe_filter(name, mask):
    wr = df[mask]['label'].mean()
    if wr < base_wr - 0.03:
        print(f"  REMOVE {name}: n={mask.sum():,}  wr={100*wr:.1f}%  edge={100*(wr-base_wr):.1f}%")
        remove_masks.append(mask)
    else:
        print(f"  KEEP   {name}: n={mask.sum():,}  wr={100*wr:.1f}%  (removing would HURT model)")

maybe_filter("no_displacement (strength==0)",   df['displacement_strength']==0)
maybe_filter("amd_accumulation (phase==0)",     df['amd_phase']==0)
# at_POC filter REMOVED — poc_distance_atr no longer in feature matrix
maybe_filter("vwap_long_below",                 (df['trade_dir']==1)&(df['vwap_deviation']<0))
maybe_filter("vwap_short_above",                (df['trade_dir']==0)&(df['vwap_deviation']>0))
c_mask = ((df['trade_dir']==1)&(df['htf_bias']==-1))|((df['trade_dir']==0)&(df['htf_bias']==1))
maybe_filter("counter_HTF",                     c_mask)

if remove_masks:
    combined = remove_masks[0]
    for m in remove_masks[1:]: combined = combined | m
    keep = ~combined
    new_wr = df[keep]['label'].mean()
    print(f"\n  After removing harmful rows:")
    print(f"    Remaining: {keep.sum():,}  removed: {(~keep).sum():,}")
    print(f"    New win rate: {100*new_wr:.1f}%  (was {100*base_wr:.1f}%)")
else:
    print("\n  No clearly harmful rows — train on full dataset.")

if TRADE_DIR_INVERTED:
    print("\n" + "=" * 60)
    print("  *** FIX trade_dir in feature_engineer.py ***\n")
    print("  Run this to see what columns detect_displacement() produces:")
    print('  python -c "from data_pipeline import fetch_mtf_data; from liquidity_engine import detect_displacement; data = fetch_mtf_data([\'GC=F\'], years=[2024]); df = detect_displacement(data[\'GC=F\'][\'1h\']); print([c for c in df.columns if any(x in c.lower() for x in [\'disp\',\'bull\',\'bear\'])])"')

print("\nDone.")
