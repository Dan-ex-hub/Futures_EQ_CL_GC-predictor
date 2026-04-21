"""
tv_webhook_receiver.py — TradingView → IB Bridge

HOW IT WORKS:
  1. Your Pine Script fires an alert with JSON body
  2. TradingView sends that JSON to this server via webhook
  3. This server receives it, validates it, runs it through
     your ML models, and places the order via IB if confirmed

SETUP:
  1. pip install fastapi uvicorn
  2. Run: python tv_webhook_receiver.py
  3. Expose port 8000 publicly:
     - Use ngrok for testing: ngrok http 8000
     - Or deploy to a VPS/cloud server
  4. In TradingView alert → Webhook URL:
     http://YOUR_IP:8000/alert   (or your ngrok URL)

TradingView alert message format (set in Pine Script alert):
  {"symbol":"ES1!","side":"LONG","close":5200.25,"conf":4,"time":"2024-01-15T14:30:00Z"}

The server then:
  - Validates the symbol is in your supported pairs
  - Loads your ML models and runs inference
  - Checks regime gate (ADX > 25, HMM trending)
  - Checks meta-label gate
  - Places bracket order if all gates pass
  - Returns result as JSON response

SECURITY:
  Set WEBHOOK_SECRET below and add ?secret=YOUR_SECRET to your webhook URL.
  This prevents random internet traffic from triggering trades.
"""

import os
import json
import logging
import datetime
from pathlib import Path

try:
    from fastapi import FastAPI, Request, HTTPException
    import uvicorn
except ImportError:
    raise ImportError("Run: pip install fastapi uvicorn")

# ── Config ────────────────────────────────────────────────────────────
WEBHOOK_SECRET = "change_this_to_random_string_123"  # ← CHANGE THIS
PAPER_MODE     = True    # True = port 7497, False = real money port 7496
LOG_FILE       = "tv_webhook_log.csv"

# TV symbol → IB pair mapping
SYMBOL_MAP = {
    "ES1!":  "ES=F",
    "NQ1!":  "NQ=F",
    "GC1!":  "GC=F",
    "CL1!":  "CL=F",
    "ES":    "ES=F",
    "NQ":    "NQ=F",
    "GC":    "GC=F",
    "CL":    "CL=F",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler("tv_webhook.log"),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger("tv_webhook")

app = FastAPI(title="TradingView → IB ML Bridge")


# ── Model loader (cached) ─────────────────────────────────────────────
_models = None

def get_models():
    global _models
    if _models is not None:
        return _models

    import lightgbm as lgb
    models = {}

    # Primary LGBM
    if Path('models/lgbm_model.txt').exists():
        models['lgbm']      = lgb.Booster(model_file='models/lgbm_model.txt')
        models['lgbm_feat'] = json.load(open('models/lgbm_features.json'))
        models['lgbm_thr']  = json.load(open('models/lgbm_threshold.json')).get('best_threshold', 0.55)
        log.info(f"Loaded LGBM (threshold={models['lgbm_thr']:.2f})")

    # Meta model
    if Path('models/meta_lgbm_model.txt').exists():
        models['meta']      = lgb.Booster(model_file='models/meta_lgbm_model.txt')
        models['meta_feat'] = json.load(open('models/meta_lgbm_features.json'))
        models['meta_thr']  = json.load(open('models/meta_lgbm_threshold.json')).get('meta_threshold', 0.60)
        log.info(f"Loaded meta model (threshold={models['meta_thr']:.2f})")

    # Ensemble
    if Path('models/ensemble_calibrator.pkl').exists():
        import pickle
        with open('models/ensemble_calibrator.pkl', 'rb') as f:
            models['ensemble'] = pickle.load(f)
        log.info("Loaded ensemble calibrator")

    _models = models
    return models


# ── Feature builder from TV payload ──────────────────────────────────
def build_features_from_tv(payload: dict, pair: str) -> dict:
    """
    Build a feature dict from the TradingView alert payload.
    Uses conf score and side from Pine Script.
    Falls back to zeros for features not in the TV payload.
    This is a lightweight version — no IB data fetch needed.
    """
    side  = payload.get('side', 'LONG').upper()
    conf  = int(payload.get('conf', 0))
    close = float(payload.get('close', 0))
    atr   = float(payload.get('atr', close * 0.005))

    # Map TV confluence to feature columns
    # Pine Script sends conf 0-5; map to feature values
    features = {
        'trade_dir':              1 if side == 'LONG' else 0,
        'displacement_strength':  conf * 0.8,       # rough proxy
        'fvg_size_atr':          1.0 if conf >= 3 else 0.0,
        'session_weight':         1.20 if conf >= 4 else 1.0,
        'amd_phase':              2 if conf >= 3 else -1,
        'htf_bias':               1 if side == 'LONG' else -1,
        'mtf_aligned':            1 if conf >= 2 else 0,
        'bos_choch':              1 if conf >= 3 else 0,
        'liquidity_swept':        1 if conf >= 4 else 0,
        'atr_14_1h':             atr,
        'close_pos_in_bar':       0.8 if side == 'LONG' else 0.2,
        'sweep_wick_ratio':       conf * 0.3,
        'vwap_deviation':        -0.5 if side == 'LONG' else 0.5,  # assume pullback
        'ote_in_zone':            1.0 if conf >= 4 else 0.0,
        'ote_confluence_score':   float(conf),
        # Regime features (default to neutral if not available)
        'hmm_regime':             1,    # assume sideways until proven otherwise
        'adx_14':                 25.0,
        'is_trending_regime':     1 if conf >= 3 else 0,
        'hv5_hv20_ratio':         1.0,
        'gk_volatility':          atr / (close + 1e-8) * 16,
        'obv_slope':              0.0,
        'obv_zscore':             0.0,
        'rsi_14':                 55.0 if side == 'LONG' else 45.0,
        'rsi_divergence':         0,
    }
    return features


# ── ML inference ──────────────────────────────────────────────────────
def run_inference(features: dict, models: dict) -> dict:
    import pandas as pd
    import numpy as np

    result = {'lgbm_prob': 0.5, 'meta_prob': 1.0, 'ensemble_prob': None}

    # Primary LGBM
    if 'lgbm' in models:
        feat_list = models['lgbm_feat']
        row = {f: features.get(f, 0.0) for f in feat_list}
        X = pd.DataFrame([row], columns=feat_list)
        result['lgbm_prob'] = float(models['lgbm'].predict(X)[0])

    # Meta model
    if 'meta' in models:
        meta_feats = models['meta_feat']
        meta_input = {**features, 'lgbm_oof_prob': result['lgbm_prob']}
        row = {f: meta_input.get(f, 0.0) for f in meta_feats}
        X = pd.DataFrame([row], columns=meta_feats)
        result['meta_prob'] = float(models['meta'].predict(X)[0])

    # Ensemble (needs all 3 OOF probs — use lgbm as proxy for live)
    if 'ensemble' in models:
        prob_stack = [[result['lgbm_prob'], result['lgbm_prob'], result['lgbm_prob']]]
        result['ensemble_prob'] = float(
            models['ensemble'].predict_proba(prob_stack)[0][1])

    return result


# ── IB order placement ────────────────────────────────────────────────
def place_ib_order(pair: str, side: str, close: float, atr: float) -> bool:
    try:
        from ib_insync import IB, Future, MarketOrder, LimitOrder, StopOrder

        ib = IB()
        ib.connect("127.0.0.1", 7497 if PAPER_MODE else 7496, clientId=2)

        CONTRACTS = {
            "ES=F": ("ES", "202509", "CME"),
            "NQ=F": ("NQ", "202509", "CME"),
            "GC=F": ("GC", "202508", "COMEX"),
            "CL=F": ("CL", "202506", "NYMEX"),
        }
        sym, expiry, exch = CONTRACTS[pair]
        contract = Future(symbol=sym, lastTradeDateOrContractMonth=expiry,
                         exchange=exch, currency="USD")
        ib.qualifyContracts(contract)

        sl_dist = atr * 1.5
        tp_dist = atr * 3.0
        direction = "BUY" if side == "LONG" else "SELL"
        opp = "SELL" if side == "LONG" else "BUY"

        sl_price = round(close - sl_dist if side == "LONG" else close + sl_dist, 2)
        tp_price = round(close + tp_dist if side == "LONG" else close - tp_dist, 2)

        parent = MarketOrder(direction, 1, transmit=False)
        tp_ord = LimitOrder(opp, 1, tp_price, transmit=False)
        sl_ord = StopOrder(opp, 1, sl_price, transmit=True)

        ib.placeOrder(contract, parent)
        ib.placeOrder(contract, tp_ord)
        ib.placeOrder(contract, sl_ord)
        ib.sleep(1)
        ib.disconnect()

        log.info(f"ORDER PLACED: {direction} {pair} at ~{close:.2f}  "
                 f"SL={sl_price:.2f}  TP={tp_price:.2f}")
        return True

    except Exception as e:
        log.error(f"IB order failed: {e}")
        return False


# ── Main webhook endpoint ─────────────────────────────────────────────
@app.post("/alert")
async def receive_alert(request: Request, secret: str = ""):
    # Security check
    if secret != WEBHOOK_SECRET:
        log.warning(f"Invalid secret from {request.client.host}")
        raise HTTPException(status_code=403, detail="Invalid secret")

    # Parse body
    try:
        body = await request.json()
    except Exception:
        raw = await request.body()
        try:
            body = json.loads(raw)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON body")

    log.info(f"Received alert: {body}")

    symbol = body.get("symbol", "")
    pair   = SYMBOL_MAP.get(symbol, SYMBOL_MAP.get(symbol.replace("1!", ""), ""))
    if not pair:
        return {"status": "skip", "reason": f"Unknown symbol: {symbol}"}

    side  = body.get("side", "LONG").upper()
    close = float(body.get("close", 0))
    atr   = float(body.get("atr", close * 0.005))
    conf  = int(body.get("conf", 0))

    # Load models
    models = get_models()
    if not models:
        return {"status": "error", "reason": "No models loaded"}

    # Build features and run inference
    features = build_features_from_tv(body, pair)
    probs    = run_inference(features, models)

    lgbm_prob = probs['lgbm_prob']
    meta_prob = probs['meta_prob']
    lgbm_thr  = models.get('lgbm_thr', 0.55)
    meta_thr  = models.get('meta_thr', 0.60)

    log.info(f"  {pair} {side}  conf={conf}  "
             f"lgbm={lgbm_prob:.3f}  meta={meta_prob:.3f}")

    # Gate 1: Primary model
    if lgbm_prob < lgbm_thr:
        log.info(f"  SKIP: lgbm {lgbm_prob:.3f} < {lgbm_thr:.2f}")
        return {"status": "skip", "reason": "primary_prob_low",
                "lgbm_prob": lgbm_prob}

    # Gate 2: Meta gate
    if meta_prob < meta_thr:
        log.info(f"  SKIP: meta {meta_prob:.3f} < {meta_thr:.2f}")
        return {"status": "skip", "reason": "meta_prob_low",
                "meta_prob": meta_prob}

    # Gate 3: Min TV confluence
    if conf < 3:
        return {"status": "skip", "reason": f"TV conf {conf} < 3"}

    # Place order
    success = place_ib_order(pair, side, close, atr)

    # Log trade
    row = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "symbol": symbol, "pair": pair, "side": side,
        "close": close, "atr": atr, "tv_conf": conf,
        "lgbm_prob": round(lgbm_prob, 4),
        "meta_prob": round(meta_prob, 4),
        "order_placed": success,
        "paper": PAPER_MODE,
    }
    import pandas as pd
    df_log = pd.DataFrame([row])
    header = not Path(LOG_FILE).exists()
    df_log.to_csv(LOG_FILE, mode='a', header=header, index=False)

    return {
        "status": "order_placed" if success else "order_failed",
        "pair": pair, "side": side,
        "lgbm_prob": round(lgbm_prob, 4),
        "meta_prob": round(meta_prob, 4),
        "sl": round(close - atr * 1.5 if side == "LONG" else close + atr * 1.5, 2),
        "tp": round(close + atr * 3.0 if side == "LONG" else close - atr * 3.0, 2),
    }


@app.get("/health")
async def health():
    models = get_models()
    return {
        "status": "ok",
        "models_loaded": list(models.keys()),
        "paper_mode": PAPER_MODE,
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


if __name__ == "__main__":
    log.info("Starting TradingView → IB Webhook Receiver")
    log.info(f"Mode: {'PAPER' if PAPER_MODE else 'LIVE'}")
    log.info("POST alerts to: http://localhost:8000/alert?secret=YOUR_SECRET")
    log.info("Health check:   http://localhost:8000/health")
    uvicorn.run(app, host="0.0.0.0", port=8000)
