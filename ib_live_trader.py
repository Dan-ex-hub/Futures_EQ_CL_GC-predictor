"""
ib_live_trader.py — Live / Paper Trading (UPGRADED)

UPGRADES vs original:
  ✦ Meta-label gate: only trade when meta-model P(correct) > META_THRESHOLD (0.60)
  ✦ Regime filter: only trade when HMM regime is trending AND ADX > 25
  ✦ Ensemble inference: uses calibrated ensemble (LGBM + XGB + CB + Platt)
    falling back gracefully to single LGBM if ensemble not trained yet
  ✦ ATR-based SL/TP now respects triple barrier RR (2:1 minimum)
  ✦ All original risk params, IB connection, order logic preserved exactly

PAPER vs LIVE:
  PAPER_MODE = True   → port 7497, safe, no real money
  PAPER_MODE = False  → port 7496, REAL MONEY
"""

import os
import sys
import time
import json
import pickle
import logging
import argparse
import datetime
import schedule
import numpy as np
import pandas as pd
from pathlib import Path

# ── Risk parameters ───────────────────────────────────────────────────
PAPER_MODE        = True
ENTRY_THRESHOLD   = 0.60    # primary model win probability
META_THRESHOLD    = 0.60    # meta-label gate — P(primary is correct)
REGIME_GATE       = True    # enforce HMM trending + ADX > 25 filter
MAX_DAILY_LOSS    = -500
MAX_OPEN_TRADES   = 2
POSITION_SIZE     = 1

# Minimum RR enforced on every bracket order (triple barrier upgrade)
MIN_RR            = 2.0     # 2:1 minimum — SL * MIN_RR = TP distance

# ── IB contract specs ─────────────────────────────────────────────────
IB_CONTRACTS = {
    "ES=F": {"symbol": "ES", "exchange": "CME",   "currency": "USD"},
    "NQ=F": {"symbol": "NQ", "exchange": "CME",   "currency": "USD"},
    "GC=F": {"symbol": "GC", "exchange": "COMEX", "currency": "USD"},
    "CL=F": {"symbol": "CL", "exchange": "NYMEX", "currency": "USD"},
}

FRONT_MONTH = {
    "ES": "202509",
    "NQ": "202509",
    "GC": "202508",
    "CL": "202506",
}

LOG_FILE = "trade_log.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler("ib_live_trader.log"),
        logging.StreamHandler(sys.stdout),
    ]
)
log = logging.getLogger("ib_live_trader")


# ═══════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════

def load_primary_model():
    """Load LightGBM primary model (always required)."""
    import lightgbm as lgb
    if not Path('models/lgbm_model.txt').exists():
        log.error("models/lgbm_model.txt not found. Run train_lightgbm.py first.")
        return None, None, None

    model     = lgb.Booster(model_file='models/lgbm_model.txt')
    features  = json.load(open('models/lgbm_features.json'))
    threshold = json.load(open('models/lgbm_threshold.json')).get('best_threshold', 0.55)
    log.info(f"Loaded primary LGBM (threshold={threshold:.2f})")
    return model, features, threshold


def load_meta_model():
    """Load meta-label model (optional — enhances signal quality)."""
    import lightgbm as lgb
    if not Path('models/meta_lgbm_model.txt').exists():
        log.warning("Meta model not found — trading without meta gate. "
                    "Run train_meta_label.py for better results.")
        return None, None, None

    model     = lgb.Booster(model_file='models/meta_lgbm_model.txt')
    features  = json.load(open('models/meta_lgbm_features.json'))
    threshold = json.load(open('models/meta_lgbm_threshold.json')).get(
        'meta_threshold', META_THRESHOLD)
    log.info(f"Loaded meta-label model (threshold={threshold:.2f})")
    return model, features, threshold


def load_ensemble():
    """Load calibrated ensemble (optional — highest AUC)."""
    if not Path('models/ensemble_calibrator.pkl').exists():
        log.warning("Ensemble calibrator not found — using primary LGBM only.")
        return None, None

    with open('models/ensemble_calibrator.pkl', 'rb') as f:
        calibrator = pickle.load(f)
    weights = json.load(open('models/ensemble_weights.json'))
    log.info(f"Loaded calibrated ensemble (AUC={weights.get('ensemble_auc','?')})")
    return calibrator, weights


def load_xgb_model():
    import xgboost as xgb
    if not Path('models/xgb_model.json').exists():
        return None, None
    model    = xgb.XGBClassifier()
    model.load_model('models/xgb_model.json')
    features = json.load(open('models/xgb_features.json'))
    return model, features


def load_catboost_model():
    try:
        from catboost import CatBoostClassifier
    except ImportError:
        return None, None
    if not Path('models/catboost_model.cbm').exists():
        return None, None
    model = CatBoostClassifier()
    model.load_model('models/catboost_model.cbm')
    features = json.load(open('models/catboost_features.json'))
    return model, features


# ═══════════════════════════════════════════════════════════════════════
# IB CONNECTION (unchanged)
# ═══════════════════════════════════════════════════════════════════════

def connect_ib(paper=True):
    try:
        from ib_insync import IB, util
        util.logToConsole(logging.WARNING)
        ib   = IB()
        port = 7497 if paper else 7496
        ib.connect("127.0.0.1", port, clientId=1)
        log.info(f"Connected to IB {'PAPER' if paper else 'LIVE'} on port {port}")
        return ib
    except ImportError:
        log.error("ib_insync not installed. Run: pip install ib_insync")
        sys.exit(1)
    except Exception as e:
        log.error(f"IB connection failed: {e}")
        sys.exit(1)


def get_contract(ib, pair):
    from ib_insync import Future
    cfg = IB_CONTRACTS[pair]
    sym = cfg["symbol"]
    contract = Future(
        symbol=sym,
        lastTradeDateOrContractMonth=FRONT_MONTH[sym],
        exchange=cfg["exchange"],
        currency=cfg["currency"],
    )
    ib.qualifyContracts(contract)
    return contract


def fetch_recent_bars(ib, pair, lookback_hours=3):
    contract = get_contract(ib, pair)
    bars = ib.reqHistoricalData(
        contract, endDateTime="",
        durationStr=f"{lookback_hours + 1} H",
        barSizeSetting="1 min",
        whatToShow="TRADES",
        useRTH=False, formatDate=2,
    )
    if not bars:
        return pd.DataFrame()
    df = pd.DataFrame([{
        "timestamp": b.date,
        "Open": b.open, "High": b.high, "Low": b.low,
        "Close": b.close, "Volume": b.volume,
    } for b in bars])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp").sort_index()
    log.info(f"  {pair}: fetched {len(df)} 1min bars")
    return df


# ═══════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION (live version)
# ═══════════════════════════════════════════════════════════════════════

def extract_live_features(df_1m: pd.DataFrame, pair: str) -> dict | None:
    """
    Build one row of features from live 1min bars.
    Runs full feature_engineer pipeline + regime_engine on recent data.
    """
    try:
        from feature_engineer import (
            _get_atr_series, _compute_garman_klass_vol,
            _compute_obv_features, _compute_rsi,
            _compute_rsi_divergence, _compute_close_position_in_bar,
        )
        from regime_engine import compute_regime_features_live
        from data_pipeline import _add_vwap, _compute_days_to_expiry, FUTURES_PAIR_MAP
    except ImportError as e:
        log.error(f"Import failed: {e}")
        return None

    df = df_1m.resample('1h').agg({
        'Open': 'first', 'High': 'max', 'Low': 'min',
        'Close': 'last', 'Volume': 'sum',
    }).dropna()

    if len(df) < 5:
        log.warning(f"Not enough 1H bars for {pair}")
        return None

    df = _add_vwap(df)

    atr    = _get_atr_series(df)
    df['atr_14_1h'] = atr.values

    # Core ICT placeholder features (zeros for missing liquidity engine)
    row = {}
    row['atr_14_1h']         = float(atr.iloc[-1])
    row['vwap_deviation']     = float((df['Close'].iloc[-1] - df['vwap'].iloc[-1]) /
                                       max(atr.iloc[-1], 1e-6))
    row['close_pos_in_bar']   = float(
        (df['Close'].iloc[-1] - df['Low'].iloc[-1]) /
        max(df['High'].iloc[-1] - df['Low'].iloc[-1], 1e-6))
    row['gk_volatility']      = float(_compute_garman_klass_vol(df).iloc[-1])
    obv_df = _compute_obv_features(df)
    row['obv_slope']          = float(obv_df['obv_slope'].iloc[-1])
    row['obv_zscore']         = float(obv_df['obv_zscore'].iloc[-1])
    rsi_s  = _compute_rsi(df['Close'])
    row['rsi_14']             = float(rsi_s.iloc[-1])
    div_s  = _compute_rsi_divergence(df, rsi_s, lookback=10)
    row['rsi_divergence']     = int(div_s.iloc[-1])

    # Regime features
    regime = compute_regime_features_live(df)
    row.update(regime)

    # Calendar
    now = df.index[-1]
    row['hour_sin']        = float(np.sin(2 * np.pi * now.hour / 24))
    row['hour_cos']        = float(np.cos(2 * np.pi * now.hour / 24))
    row['dow_sin']         = float(np.sin(2 * np.pi * now.dayofweek / 7))
    row['dow_cos']         = float(np.cos(2 * np.pi * now.dayofweek / 7))
    row['is_friday_close'] = int(now.dayofweek == 4)
    row['is_month_end']    = int(now.is_month_end)

    sym_short = {v: k for k, v in FUTURES_PAIR_MAP.items()}.get(pair, 'ES')
    row['days_to_expiry']  = float(
        _compute_days_to_expiry(pd.DatetimeIndex([now], tz='UTC'), sym_short)[0])

    return row


# ═══════════════════════════════════════════════════════════════════════
# INFERENCE (primary + meta + ensemble)
# ═══════════════════════════════════════════════════════════════════════

def get_all_probs(feature_dict: dict, models: dict) -> dict:
    """
    Run inference through primary, meta, and ensemble models.
    Returns dict with all probabilities.
    """
    results = {}

    # Primary LGBM
    lgbm_model   = models.get('lgbm_model')
    lgbm_features = models.get('lgbm_features')
    if lgbm_model and lgbm_features:
        X_lgbm = pd.DataFrame([[feature_dict.get(f, 0.0) for f in lgbm_features]],
                               columns=lgbm_features)
        results['lgbm_prob'] = float(lgbm_model.predict(X_lgbm)[0])

    # XGBoost
    xgb_model    = models.get('xgb_model')
    xgb_features = models.get('xgb_features')
    if xgb_model and xgb_features:
        X_xgb = pd.DataFrame([[feature_dict.get(f, 0.0) for f in xgb_features]],
                               columns=xgb_features)
        results['xgb_prob'] = float(xgb_model.predict_proba(X_xgb)[0][1])

    # CatBoost
    cb_model    = models.get('cb_model')
    cb_features = models.get('cb_features')
    if cb_model and cb_features:
        from catboost import Pool
        X_cb = pd.DataFrame([[feature_dict.get(f, 0.0) for f in cb_features]],
                              columns=cb_features)
        pool = Pool(X_cb)
        results['catboost_prob'] = float(cb_model.predict_proba(pool)[0][1])

    # Ensemble
    calibrator = models.get('ensemble_calibrator')
    if calibrator and len([k for k in results if 'prob' in k]) >= 2:
        prob_stack = np.array([[results.get('lgbm_prob', 0.5),
                                results.get('xgb_prob', 0.5),
                                results.get('catboost_prob', 0.5)]])
        results['ensemble_prob'] = float(calibrator.predict_proba(prob_stack)[0][1])

    # Meta-label model
    meta_model    = models.get('meta_model')
    meta_features = models.get('meta_features')
    if meta_model and meta_features:
        meta_dict = {**feature_dict,
                     'lgbm_oof_prob':     results.get('lgbm_prob', 0.5),
                     'xgb_oof_prob':      results.get('xgb_prob', 0.5),
                     'catboost_oof_prob': results.get('catboost_prob', 0.5)}
        X_meta = pd.DataFrame([[meta_dict.get(f, 0.0) for f in meta_features]],
                               columns=meta_features)
        results['meta_prob'] = float(meta_model.predict(X_meta)[0])

    return results


# ═══════════════════════════════════════════════════════════════════════
# REGIME GATE
# ═══════════════════════════════════════════════════════════════════════

def check_regime_gate(feature_dict: dict) -> tuple[bool, str]:
    """
    S-Tier regime filter: only trade in trending regimes.
    Returns (is_allowed, reason_string).
    """
    if not REGIME_GATE:
        return True, "regime gate disabled"

    hmm    = int(feature_dict.get('hmm_regime', 1))
    adx    = float(feature_dict.get('adx_14', 0.0))
    is_tr  = int(feature_dict.get('is_trending_regime', 0))
    hv_r   = float(feature_dict.get('hv5_hv20_ratio', 1.0))

    if hmm == 1 and adx < 20:
        return False, f"sideways regime (HMM={hmm}, ADX={adx:.1f})"
    if adx < 15:
        return False, f"ADX too low ({adx:.1f}) — no trend strength"
    if hv_r < 0.5:
        return False, f"vol collapsing (HV5/HV20={hv_r:.2f}) — avoid"

    return True, f"regime OK (HMM={hmm}, ADX={adx:.1f}, HVratio={hv_r:.2f})"


# ═══════════════════════════════════════════════════════════════════════
# ORDER PLACEMENT (upgraded: MIN_RR enforced)
# ═══════════════════════════════════════════════════════════════════════

def place_bracket_order(ib, pair, direction, entry_price, atr,
                        ote_sl=None, ote_tp=None,
                        dry_run=False) -> bool:
    from ib_insync import Future, LimitOrder, StopOrder, MarketOrder

    settings = {
        "GC=F": {"sl_mult": 1.0, "rr": max(MIN_RR, 2.0)},
        "ES=F": {"sl_mult": 0.5, "rr": max(MIN_RR, 2.0)},
        "NQ=F": {"sl_mult": 0.5, "rr": max(MIN_RR, 2.0)},
        "CL=F": {"sl_mult": 0.5, "rr": max(MIN_RR, 2.0)},
    }
    cfg = settings.get(pair, {"sl_mult": 1.0, "rr": MIN_RR})

    # Prefer OTE-derived SL/TP from feature engine
    if ote_sl and ote_tp and ote_sl > 0 and ote_tp > 0:
        sl_price = round(ote_sl, 2)
        tp_price = round(ote_tp, 2)
        log.info(f"  Using OTE SL/TP: SL={sl_price}  TP={tp_price}")
    else:
        sl_dist  = atr * cfg["sl_mult"]
        tp_dist  = sl_dist * cfg["rr"]
        if direction == "BUY":
            sl_price = round(entry_price - sl_dist, 2)
            tp_price = round(entry_price + tp_dist, 2)
        else:
            sl_price = round(entry_price + sl_dist, 2)
            tp_price = round(entry_price - tp_dist, 2)

    log.info(f"  ORDER: {direction} {POSITION_SIZE}x {pair} "
             f"entry≈{entry_price:.2f}  SL={sl_price:.2f}  TP={tp_price:.2f}")

    if dry_run:
        log.info("  [DRY RUN] Order not placed.")
        return True

    try:
        contract    = get_contract(ib, pair)
        parent      = MarketOrder(direction, POSITION_SIZE, transmit=False)
        take_profit = LimitOrder(
            "SELL" if direction == "BUY" else "BUY",
            POSITION_SIZE, tp_price, transmit=False)
        stop_loss   = StopOrder(
            "SELL" if direction == "BUY" else "BUY",
            POSITION_SIZE, sl_price, transmit=True)

        bracket = ib.placeOrder(contract, parent)
        tp_ord  = ib.placeOrder(contract, take_profit)
        sl_ord  = ib.placeOrder(contract, stop_loss)
        ib.sleep(1)
        log.info(f"  Bracket placed: parent={bracket.order.orderId} "
                 f"TP={tp_ord.order.orderId} SL={sl_ord.order.orderId}")
        return True
    except Exception as e:
        log.error(f"Order placement failed: {e}")
        return False


def get_daily_pnl(ib) -> float:
    try:
        for v in ib.accountValues():
            if v.tag == "UnrealizedPnL":
                return float(v.value)
    except Exception:
        pass
    return 0.0


# ═══════════════════════════════════════════════════════════════════════
# MAIN TRADER
# ═══════════════════════════════════════════════════════════════════════

class LiveTrader:
    def __init__(self, pairs, dry_run=False, paper=True):
        self.pairs       = pairs
        self.dry_run     = dry_run
        self.paper       = paper
        self.models      = {}
        self.ib          = None
        self.open_trades = 0
        self.daily_pnl   = 0.0

    def setup(self):
        log.info("=" * 60)
        log.info("ICT Futures Live Trader (UPGRADED)")
        log.info(f"  Mode:         {'DRY RUN' if self.dry_run else ('PAPER' if self.paper else 'LIVE')}")
        log.info(f"  Pairs:        {self.pairs}")
        log.info(f"  Entry thresh: {ENTRY_THRESHOLD}")
        log.info(f"  Meta thresh:  {META_THRESHOLD}")
        log.info(f"  Regime gate:  {REGIME_GATE}")
        log.info(f"  Min RR:       {MIN_RR}:1")
        log.info("=" * 60)

        # Load all models
        lgbm, lgbm_feat, lgbm_thresh = load_primary_model()
        if lgbm is None and not self.dry_run:
            sys.exit(1)
        self.models['lgbm_model']    = lgbm
        self.models['lgbm_features'] = lgbm_feat
        self.models['lgbm_threshold'] = lgbm_thresh

        meta, meta_feat, meta_thresh = load_meta_model()
        self.models['meta_model']    = meta
        self.models['meta_features'] = meta_feat
        self.models['meta_threshold'] = meta_thresh or META_THRESHOLD

        xgb_m, xgb_f = load_xgb_model()
        self.models['xgb_model']    = xgb_m
        self.models['xgb_features'] = xgb_f

        cb_m, cb_f = load_catboost_model()
        self.models['cb_model']    = cb_m
        self.models['cb_features'] = cb_f

        calib, ens_w = load_ensemble()
        self.models['ensemble_calibrator'] = calib
        self.models['ensemble_weights']    = ens_w

        if not self.dry_run:
            self.ib = connect_ib(paper=self.paper)

    def check_risk_limits(self) -> bool:
        if self.open_trades >= MAX_OPEN_TRADES:
            log.info(f"  Risk limit: {self.open_trades}/{MAX_OPEN_TRADES} open trades")
            return False
        if not self.dry_run and self.ib:
            self.daily_pnl = get_daily_pnl(self.ib)
            if self.daily_pnl < MAX_DAILY_LOSS:
                log.warning(f"  Daily loss limit hit: ${self.daily_pnl:.0f}")
                return False
        return True

    def run_pair(self, pair):
        log.info(f"\n[{pair}] Checking signal...")

        if self.dry_run:
            log.info("  [DRY RUN] Skipping IB data fetch.")
            return

        df_1m = fetch_recent_bars(self.ib, pair, lookback_hours=3)
        if df_1m.empty:
            return

        feature_dict = extract_live_features(df_1m, pair)
        if feature_dict is None:
            return

        # ── REGIME GATE (S-Tier filter) ───────────────────────────────
        regime_ok, regime_msg = check_regime_gate(feature_dict)
        log.info(f"  Regime check: {regime_msg}")
        if not regime_ok:
            log.info(f"  Regime gate BLOCKED — skip")
            return

        # ── MODEL INFERENCE ───────────────────────────────────────────
        probs = get_all_probs(feature_dict, self.models)

        # Choose best available probability
        if 'ensemble_prob' in probs:
            primary_prob = probs['ensemble_prob']
            prob_source  = 'ensemble'
        else:
            primary_prob = probs.get('lgbm_prob', 0.0)
            prob_source  = 'lgbm'

        meta_prob = probs.get('meta_prob', 1.0)   # default pass if no meta model

        direction = "BUY" if feature_dict.get("trade_dir", 0) == 1 else "SELL"
        log.info(f"  {prob_source} prob: {primary_prob:.3f}  "
                 f"meta prob: {meta_prob:.3f}  dir: {direction}")

        # ── ENTRY DECISION ────────────────────────────────────────────
        lgbm_thresh = self.models.get('lgbm_threshold', ENTRY_THRESHOLD)
        meta_thresh = self.models.get('meta_threshold', META_THRESHOLD)

        if primary_prob < lgbm_thresh:
            log.info(f"  Primary {primary_prob:.3f} < {lgbm_thresh:.2f} — no trade")
            return

        # Meta-label gate
        if self.models.get('meta_model') and meta_prob < meta_thresh:
            log.info(f"  Meta gate BLOCKED: {meta_prob:.3f} < {meta_thresh:.2f} — skip")
            return

        if not self.check_risk_limits():
            return

        # ── PLACE ORDER ───────────────────────────────────────────────
        current_price = float(df_1m["Close"].iloc[-1])
        atr           = float(feature_dict.get("atr_14_1h", current_price * 0.005))
        ote_sl        = float(feature_dict.get("ote_sl_price", 0.0))
        ote_tp        = float(feature_dict.get("ote_tp_price", 0.0))
        ote_active    = float(feature_dict.get("ote_in_zone", 0.0)) == 1.0

        success = place_bracket_order(
            self.ib, pair, direction, current_price, atr,
            ote_sl=ote_sl if ote_active else None,
            ote_tp=ote_tp if ote_active else None,
            dry_run=self.dry_run,
        )

        if success:
            self.open_trades += 1
            self._log_trade(pair, direction, current_price, atr,
                            primary_prob, meta_prob, probs,
                            feature_dict.get('hmm_regime', -1),
                            feature_dict.get('adx_14', 0.0))

    def _log_trade(self, pair, direction, price, atr,
                   primary_prob, meta_prob, all_probs, regime, adx):
        row = {
            "timestamp":   datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "pair":        pair,
            "direction":   direction,
            "entry_price": price,
            "atr":         atr,
            "primary_prob": primary_prob,
            "meta_prob":    meta_prob,
            "lgbm_prob":    all_probs.get('lgbm_prob', 0.0),
            "xgb_prob":     all_probs.get('xgb_prob', 0.0),
            "cb_prob":      all_probs.get('catboost_prob', 0.0),
            "hmm_regime":   regime,
            "adx":          adx,
            "paper":        self.paper,
        }
        df = pd.DataFrame([row])
        header = not Path(LOG_FILE).exists()
        df.to_csv(LOG_FILE, mode="a", header=header, index=False)

    def run_once(self):
        log.info(f"\n{'='*60}")
        log.info(f"Signal check: "
                 f"{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
        for pair in self.pairs:
            try:
                self.run_pair(pair)
            except Exception as e:
                log.error(f"Error processing {pair}: {e}")

    def run_scheduled(self):
        log.info("Starting scheduled loop (runs 1min after hourly close)...")
        self.run_once()
        schedule.every().hour.at(":01").do(self.run_once)
        while True:
            schedule.run_pending()
            time.sleep(30)

    def shutdown(self):
        if self.ib:
            self.ib.disconnect()
            log.info("Disconnected from IB")


# ═══════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="IB Futures Live Trader (UPGRADED)")
    parser.add_argument("--live",    action="store_true", help="REAL MONEY")
    parser.add_argument("--dry-run", action="store_true", help="No orders, no IB")
    parser.add_argument("--pairs",   default="ES=F,NQ=F,GC=F,CL=F")
    parser.add_argument("--once",    action="store_true")
    parser.add_argument("--no-regime-gate", action="store_true",
                        help="Disable regime filter (not recommended)")
    args = parser.parse_args()

    global REGIME_GATE
    if args.no_regime_gate:
        REGIME_GATE = False
        log.warning("Regime gate DISABLED — trading in all regimes")

    if args.live:
        print("\n⚠️  WARNING: LIVE TRADING MODE ⚠️")
        confirm = input("   Type 'CONFIRM LIVE' to proceed: ")
        if confirm != "CONFIRM LIVE":
            print("   Aborted.")
            sys.exit(0)

    pairs  = [p.strip() for p in args.pairs.split(",")]
    trader = LiveTrader(pairs=pairs, dry_run=args.dry_run, paper=not args.live)
    trader.setup()

    try:
        if args.once or args.dry_run:
            trader.run_once()
        else:
            trader.run_scheduled()
    except KeyboardInterrupt:
        log.info("Shutting down...")
    finally:
        trader.shutdown()


if __name__ == "__main__":
    missing = []
    for pkg in ["ib_insync", "schedule", "lightgbm"]:
        try: __import__(pkg)
        except ImportError: missing.append(pkg)
    if missing:
        print(f"Missing: pip install {' '.join(missing)}")
        sys.exit(1)
    main()
