"""
databento_downloader.py — Download 2025-2026 tick + OHLCV data from Databento

WHAT THIS DOWNLOADS:
  - MBP-1 (tick-level bid/ask) for GC, ES, NQ, CL → true delta computation
  - OHLCV-1m (1-minute bars) → feeds into data_pipeline.py
  - Date range: 2025-01-01 to 2026-04-15 (current date)

SETUP:
  pip install databento
  Set env var: DATABENTO_API_KEY=your_key_here
  Or pass --api-key directly

COST ESTIMATE (approx):
  GC ticks 2025-2026:  ~$2-4   (low volume)
  ES ticks 2025-2026:  ~$15-25 (very high volume — largest file)
  NQ ticks 2025-2026:  ~$12-20
  CL ticks 2025-2026:  ~$5-10
  OHLCV-1m all pairs:  ~$2-5   (small)
  Total:               ~$35-65

  TIP: Download GC first (cheapest). Skip ES ticks if budget is tight —
       your ES feature matrix already has enough data from 2020-2024.

HOW TO RUN:
  # Full download (all pairs, ticks + OHLCV)
  python databento_downloader.py

  # Only GC ticks (cheapest, most impactful)
  python databento_downloader.py --pairs GC --skip-ohlcv

  # Cost preview only (no download)
  python databento_downloader.py --dry-run

  # Custom date range
  python databento_downloader.py --start 2025-01-01 --end 2026-04-15

OUTPUT FILES:
  tick_data/GC_ticks_2025.parquet
  tick_data/GC_ticks_2026.parquet   (partial, up to today)
  tick_data/ES_ticks_2025.parquet
  ...
  raw_ohlcv/GC_1m_2025.csv
  raw_ohlcv/ES_1m_2025.csv
  ...

  Parquet schema matches your existing tick files:
    timestamp (datetime64[ns, UTC]), price (float64), size (int64),
    side (str: 'A'=ask/sell, 'B'=bid/buy, 'N'=neutral)
"""

import os
import sys
import argparse
import datetime
import pandas as pd
import numpy as np
from pathlib import Path

try:
    import databento as db
except ImportError:
    print("ERROR: databento not installed.")
    print("Run: pip install databento")
    sys.exit(1)

# ── Config ──────────────────────────────────────────────────────────────────
TICK_DIR  = Path("tick_data")
OHLCV_DIR = Path("raw_ohlcv")

# Databento dataset for CME futures
DATASET = "GLBX.MDP3"   # CME Globex MDP3 feed

# Symbol map: your pair ticker → Databento continuous contract symbol
# Using front-month continuous (adjusted)
SYMBOL_MAP = {
    "GC=F": "GC.c.0",   # Gold continuous front month
    "ES=F": "ES.c.0",   # S&P 500 E-mini continuous
    "NQ=F": "NQ.c.0",   # Nasdaq E-mini continuous
    "CL=F": "CL.c.0",   # Crude Oil WTI continuous
}

# Default date range — 2025-01-01 to today
DEFAULT_START = "2025-01-01"
DEFAULT_END   = datetime.date.today().strftime("%Y-%m-%d")

# Databento API Key
DATABENTO_API_KEY = "db-KmPJDujRHtMqTWgYpCtnxxRPFNwhR"


# ── Helpers ──────────────────────────────────────────────────────────────────

def get_client(api_key: str | None = None) -> db.Historical:
    """Initialize Databento client from arg or env var."""
    key = api_key or DATABENTO_API_KEY or os.environ.get("DATABENTO_API_KEY")
    if not key:
        print("ERROR: No API key found.")
        print("  Set env: DATABENTO_API_KEY=your_key")
        print("  Or pass: --api-key your_key")
        sys.exit(1)
    return db.Historical(key)


def split_by_year(start: str, end: str) -> list[tuple[str, str]]:
    """Split date range into per-year chunks for smaller files."""
    s = datetime.date.fromisoformat(start)
    e = datetime.date.fromisoformat(end)
    chunks = []
    year = s.year
    while year <= e.year:
        chunk_start = max(s, datetime.date(year, 1, 1))
        chunk_end   = min(e, datetime.date(year, 12, 31))
        chunks.append((chunk_start.isoformat(), chunk_end.isoformat()))
        year += 1
    return chunks


def mbp1_to_tick_df(data) -> pd.DataFrame:
    """
    Convert Databento MBP-1 records to your existing parquet schema.
    MBP-1 = top-of-book bid/ask snapshots triggered by each trade.

    Schema output:
      timestamp  : datetime64[ns, UTC]
      price      : float64  (trade price)
      size       : int64    (trade size in contracts)
      side       : str      ('A'=ask aggressor=sell, 'B'=bid aggressor=buy, 'N'=neutral)
    """
    df = data.to_df()

    if df.empty:
        return pd.DataFrame(columns=["timestamp", "price", "size", "side"])

    # Databento MBP-1 columns: ts_event, price, size, side, action, ...
    # action='T' means trade; filter only trades
    if "action" in df.columns:
        df = df[df["action"] == "T"].copy()

    # Rename to match your schema
    rename = {}
    if "ts_event" in df.columns:
        rename["ts_event"] = "timestamp"
    if "price" in df.columns:
        pass  # already named price
    if "size" in df.columns:
        pass  # already named size

    df = df.rename(columns=rename)

    # Side mapping: Databento uses 'A'=ask side aggressor, 'B'=bid side aggressor
    # This matches your existing 'A'/'B' convention — no remapping needed
    if "side" in df.columns:
        df["side"] = df["side"].map({"A": "A", "B": "B"}).fillna("N")
    else:
        df["side"] = "N"

    # Databento prices are in fixed-point (price * 1e-9 for most futures)
    # Check if price looks like fixed-point (> 1e6 for ES which is ~4000pts)
    if "price" in df.columns and df["price"].mean() > 1e6:
        df["price"] = df["price"] * 1e-9

    # Ensure timestamp is UTC datetime
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp")

    # Keep only the columns your footprint engine needs
    keep_cols = [c for c in ["price", "size", "side"] if c in df.columns]
    df = df[keep_cols].copy()
    df["size"] = df["size"].astype(np.int64)
    df["price"] = df["price"].astype(np.float64)

    return df


def ohlcv_to_1m_df(data) -> pd.DataFrame:
    """
    Convert Databento OHLCV-1m to your existing 1min CSV format.
    Schema: timestamp index, Open, High, Low, Close, Volume
    """
    df = data.to_df()
    if df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    rename = {
        "ts_event": "timestamp",
        "open":  "Open",
        "high":  "High",
        "low":   "Low",
        "close": "Close",
        "volume": "Volume",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp")

    # Fix fixed-point prices
    for col in ["Open", "High", "Low", "Close"]:
        if col in df.columns and df[col].mean() > 1e6:
            df[col] = df[col] * 1e-9

    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    return df[keep].copy()


# ── Cost preview ──────────────────────────────────────────────────────────────

def preview_cost(client: db.Historical, pairs: list[str], start: str, end: str):
    """Query Databento metadata API for cost estimate before downloading."""
    print("\n── COST PREVIEW (no download) ──────────────────────────────")
    total_cost = 0.0

    for pair in pairs:
        symbol = SYMBOL_MAP[pair]
        print(f"\n  {pair} ({symbol}):")

        # Tick cost
        try:
            meta = client.metadata.get_billable_size(
                dataset=DATASET,
                symbols=[symbol],
                schema="mbp-1",
                start=start,
                end=end,
                stype_in="continuous",
            )
            size_gb = meta / (1024 ** 3)
            cost_est = size_gb * 30  # Databento approx $30/GB for CME
            print(f"    Ticks (MBP-1):  {size_gb:.2f} GB  ≈ ${cost_est:.2f}")
            total_cost += cost_est
        except Exception as e:
            print(f"    Ticks: could not estimate ({e})")

        # OHLCV cost
        try:
            meta = client.metadata.get_billable_size(
                dataset=DATASET,
                symbols=[symbol],
                schema="ohlcv-1m",
                start=start,
                end=end,
                stype_in="continuous",
            )
            size_mb = meta / (1024 ** 2)
            cost_est = size_mb / 1024 * 30
            print(f"    OHLCV-1m:       {size_mb:.1f} MB  ≈ ${cost_est:.2f}")
            total_cost += cost_est
        except Exception as e:
            print(f"    OHLCV: could not estimate ({e})")

    print(f"\n  TOTAL ESTIMATE: ~${total_cost:.2f}")
    print("  (Databento bills on actual uncompressed bytes — check your dashboard)")
    print("────────────────────────────────────────────────────────────\n")


# ── Download ticks ────────────────────────────────────────────────────────────

def download_ticks(client: db.Historical, pair: str, start: str, end: str):
    """Download MBP-1 tick data for one pair, split into yearly parquet files."""
    symbol = SYMBOL_MAP[pair]
    ticker = pair.split("=")[0]  # 'GC', 'ES', etc.
    TICK_DIR.mkdir(exist_ok=True)

    chunks = split_by_year(start, end)
    print(f"\n  [{pair}] Downloading ticks ({len(chunks)} year chunk(s))...")

    for chunk_start, chunk_end in chunks:
        year = chunk_start[:4]
        out_path = TICK_DIR / f"{ticker}_ticks_{year}.parquet"

        if out_path.exists():
            print(f"    {out_path.name} already exists — skipping (delete to re-download)")
            continue

        print(f"    {year}: {chunk_start} → {chunk_end} ...", end=" ", flush=True)
        try:
            data = client.timeseries.get_range(
                dataset=DATASET,
                symbols=[symbol],
                schema="mbp-1",
                start=chunk_start,
                end=chunk_end,
                stype_in="continuous",
            )
            df = mbp1_to_tick_df(data)

            if df.empty:
                print(f"WARNING: 0 ticks returned (check symbol/date range)")
                continue

            df.to_parquet(out_path, engine="pyarrow", compression="snappy")
            print(f"saved {len(df):,} ticks → {out_path.name}")

        except Exception as e:
            print(f"\n    ERROR: {e}")
            print(f"    Skipping {pair} {year}. Check symbol name and date range.")


# ── Download OHLCV ────────────────────────────────────────────────────────────

def download_ohlcv(client: db.Historical, pair: str, start: str, end: str):
    """Download OHLCV-1m data for one pair, split into yearly CSV files."""
    symbol = SYMBOL_MAP[pair]
    ticker = pair.split("=")[0]
    OHLCV_DIR.mkdir(exist_ok=True)

    chunks = split_by_year(start, end)
    print(f"\n  [{pair}] Downloading OHLCV-1m ({len(chunks)} year chunk(s))...")

    for chunk_start, chunk_end in chunks:
        year = chunk_start[:4]
        out_path = OHLCV_DIR / f"{ticker}_1m_{year}.csv"

        if out_path.exists():
            print(f"    {out_path.name} already exists — skipping")
            continue

        print(f"    {year}: {chunk_start} → {chunk_end} ...", end=" ", flush=True)
        try:
            data = client.timeseries.get_range(
                dataset=DATASET,
                symbols=[symbol],
                schema="ohlcv-1m",
                start=chunk_start,
                end=chunk_end,
                stype_in="continuous",
            )
            df = ohlcv_to_1m_df(data)

            if df.empty:
                print("WARNING: 0 rows returned")
                continue

            df.to_csv(out_path)
            print(f"saved {len(df):,} rows → {out_path.name}")

        except Exception as e:
            print(f"\n    ERROR: {e}")


# ── Validate output ───────────────────────────────────────────────────────────

def validate_downloads(pairs: list[str]):
    """Quick sanity check on downloaded files."""
    print("\n── VALIDATION ──────────────────────────────────────────────")
    all_ok = True

    for pair in pairs:
        ticker = pair.split("=")[0]

        # Check tick files
        tick_files = sorted(TICK_DIR.glob(f"{ticker}_ticks_*.parquet"))
        for f in tick_files:
            try:
                df = pd.read_parquet(f)
                has_side = "side" in df.columns
                side_vals = df["side"].unique().tolist() if has_side else []
                print(f"  ✓ {f.name}: {len(df):,} ticks  sides={side_vals}")
            except Exception as e:
                print(f"  ✗ {f.name}: CORRUPT — {e}")
                all_ok = False

        # Check OHLCV files
        ohlcv_files = sorted(OHLCV_DIR.glob(f"{ticker}_1m_*.csv"))
        for f in ohlcv_files:
            try:
                df = pd.read_csv(f, index_col=0, nrows=5)
                print(f"  ✓ {f.name}: columns={df.columns.tolist()}")
            except Exception as e:
                print(f"  ✗ {f.name}: CORRUPT — {e}")
                all_ok = False

    if all_ok:
        print("\n  All files valid.")
    else:
        print("\n  Some files failed validation — re-run download for those pairs.")
    print("────────────────────────────────────────────────────────────\n")


# ── Instructions for integrating into your pipeline ──────────────────────────

INTEGRATION_NOTE = """
──────────────────────────────────────────────────────────────────────────────
INTEGRATION: How to use these files in your existing pipeline
──────────────────────────────────────────────────────────────────────────────

1. OHLCV files → data_pipeline.py
   Move raw_ohlcv/GC_1m_2025.csv → your existing 1min CSV directory
   (wherever your 2020-2024 CSVs are stored, e.g. data/GC/)
   data_pipeline.py will auto-detect them by year.

2. Tick parquets → feature_engineer.py
   Move tick_data/GC_ticks_2025.parquet → your tick_data/ directory
   feature_engineer.py loads GC_ticks_YYYY.parquet automatically.

3. Re-run the pipeline with 2025 data:
   python data_pipeline.py
   python feature_engineer.py
   python labeller.py
   python diagnose_features.py
   python train_xgboost.py   # retrain with 2025 data included

4. The 2025 data matters because:
   - Post-COVID regime: different volatility patterns
   - 2022-2023 rate hike cycle is now in the past
   - GC had a major structural breakout in 2024-2025
   - More recent data = better generalization for live trading
──────────────────────────────────────────────────────────────────────────────
"""


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Download Databento futures data 2025-2026")
    parser.add_argument("--api-key",   default=None,          help="Databento API key (or set DATABENTO_API_KEY env)")
    parser.add_argument("--pairs",     default="GC,ES,NQ,CL", help="Comma-separated pairs (default: GC,ES,NQ,CL)")
    parser.add_argument("--start",     default=DEFAULT_START,  help=f"Start date (default: {DEFAULT_START})")
    parser.add_argument("--end",       default=DEFAULT_END,    help=f"End date (default: {DEFAULT_END})")
    parser.add_argument("--dry-run",   action="store_true",    help="Preview cost only, no download")
    parser.add_argument("--skip-ticks",action="store_true",    help="Skip tick data (download OHLCV only)")
    parser.add_argument("--skip-ohlcv",action="store_true",    help="Skip OHLCV (download ticks only)")
    parser.add_argument("--validate",  action="store_true",    help="Validate existing files only")
    args = parser.parse_args()

    # Parse pairs
    raw_pairs = [p.strip().upper() for p in args.pairs.split(",")]
    pairs = []
    for p in raw_pairs:
        # Accept both 'GC' and 'GC=F'
        if "=" not in p:
            p = p + "=F"
        if p not in SYMBOL_MAP:
            print(f"WARNING: Unknown pair '{p}'. Valid: {list(SYMBOL_MAP.keys())}")
            continue
        pairs.append(p)

    if not pairs:
        print("ERROR: No valid pairs specified.")
        sys.exit(1)

    print(f"Databento Downloader — Futures 2025-2026")
    print(f"  Pairs:  {pairs}")
    print(f"  Range:  {args.start} → {args.end}")
    print(f"  Output: ticks → {TICK_DIR}/  OHLCV → {OHLCV_DIR}/")

    # Validate only
    if args.validate:
        validate_downloads(pairs)
        return

    # Init client
    client = get_client(args.api_key)

    # Dry run — cost preview only
    if args.dry_run:
        preview_cost(client, pairs, args.start, args.end)
        return

    # Download
    print(f"\nStarting download...")

    for pair in pairs:
        if not args.skip_ticks:
            download_ticks(client, pair, args.start, args.end)

        if not args.skip_ohlcv:
            download_ohlcv(client, pair, args.start, args.end)

    # Validate output
    validate_downloads(pairs)

    print(INTEGRATION_NOTE)


if __name__ == "__main__":
    main()
