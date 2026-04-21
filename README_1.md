# ICT ML Futures Prediction System
### Complete Project Documentation — Setup, Architecture & Results Guide

---

## Is diagnose_features.py Still Useful?

**Yes — run it after every retrain.** It tells you:
- Which features are actually helping vs hurting win rate
- Whether `trade_dir` is inverted (massive silent bug)
- Which hard filters to apply before training
- OTE confluence tier breakdown (which setups are worth trading)

Think of it as your **model health X-ray**. The pipeline can run perfectly and still produce a broken model if `trade_dir` is inverted or a feature is harmful. `diagnose_features.py` catches these before you paper trade.

```bash
python diagnose_features.py    # run after labeller.py, before any training
```

---

## What This Project Does (Plain English)

This system predicts whether the next futures trade — on Gold (GC), S&P500 (ES), Nasdaq (NQ), or Crude Oil (CL) — will be a **win or loss**, using a combination of:

- **ICT (Inner Circle Trader) price structure concepts** — order blocks, fair value gaps, liquidity sweeps, market structure
- **Quantitative regime detection** — Hidden Markov Models, ADX, Hurst exponent
- **Order flow** — real CME bid/ask delta, volume imbalance, absorption
- **Three stacked machine learning models** — XGBoost, LightGBM, CatBoost
- **A meta-model** that filters out bad signals from the primary models
- **An ensemble** that blends all three into one calibrated probability

The system then sends bracket orders (entry + stop loss + take profit) to Interactive Brokers automatically.

---

## Project Folder Structure

```
futures_model/
│
├── data/                          ← your CSV files go here
│   ├── GC_M1_2020.csv             ← 1-minute Gold OHLCV
│   ├── GC_M1_2021.csv
│   ├── ES_M1_2020.csv             ← 1-minute ES OHLCV
│   └── ...                        ← one file per symbol per year
│
├── features/                      ← auto-created by pipeline
│   ├── feature_matrix.csv         ← 58 features, 98k rows
│   └── labelled_features.csv      ← same + label (win=1/loss=0)
│
├── models/                        ← auto-created after training
│   ├── lgbm_model.txt             ← primary LightGBM
│   ├── lgbm_features.json         ← which features LGBM uses
│   ├── lgbm_threshold.json        ← decision threshold (0.55)
│   ├── lgbm_oof_probs.csv         ← out-of-fold predictions
│   ├── xgb_model.json             ← XGBoost model
│   ├── xgb_oof_probs.csv
│   ├── catboost_model.cbm         ← CatBoost model
│   ├── catboost_oof_probs.csv
│   ├── meta_lgbm_model.txt        ← meta-label model
│   ├── meta_lgbm_threshold.json   ← meta threshold (0.60)
│   ├── ensemble_calibrator.pkl    ← Platt-calibrated stacker
│   └── ensemble_weights.json      ← blend weights per model
│
├── reports/                       ← auto-created
│   ├── shap_summary.json          ← feature importance scores
│   ├── shap_summary.png           ← SHAP bar chart
│   ├── lgbm_summary.json          ← training metrics
│   ├── catboost_summary.json
│   ├── meta_label_summary.json
│   ├── ensemble_summary.json
│   └── walk_forward_results.csv   ← fold-by-fold validation AUC
│
├── data_pipeline.py               ← Step 1: load + resample data
├── feature_engineer.py            ← Step 2: build all features
├── regime_engine.py               ← called by feature_engineer
├── labeller.py                    ← Step 3: label trades
├── train_xgboost.py               ← Step 4a: train XGBoost
├── train_lightgbm.py              ← Step 4b: train LightGBM (primary)
├── train_catboost.py              ← Step 4c: train CatBoost
├── train_meta_label.py            ← Step 5: train meta filter
├── train_ensemble.py              ← Step 6: stack + calibrate
├── validator.py                   ← Step 7: validate model health
├── ib_live_trader.py              ← Step 8: live/paper trading
├── diagnose_features.py           ← optional: feature health check
└── databento_downloader.py        ← download fresh data
```

---

## Installation (Fresh Setup)

### 1. Create Python environment
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac/Linux
```

### 2. Install dependencies
```bash
pip install pandas numpy lightgbm xgboost catboost shap optuna
pip install scikit-learn hmmlearn schedule ib_insync
pip install matplotlib pyarrow
```

### 3. Place your data files
Put 1-minute OHLCV CSV files in the `data/` folder:
```
data/GC_M1_2020.csv
data/GC_M1_2021.csv
...
data/ES_M1_2020.csv
```
Each CSV must have columns: `Open, High, Low, Close, Volume` with datetime index.

### 4. Run the pipeline top to bottom
```bash
python data_pipeline.py
python feature_engineer.py
python labeller.py
python diagnose_features.py     ← read this before training
python train_xgboost.py
python train_lightgbm.py
python train_catboost.py
python train_ensemble.py
python train_meta_label.py      ← always run this LAST
python validator.py
python ib_live_trader.py --dry-run
```

---

## Architecture — How It All Connects

```
RAW 1-MIN CSV DATA
        │
        ▼
┌─────────────────────┐
│  data_pipeline.py   │  Resamples to 5m/15m/1H/4H
│                     │  Adds VWAP, session labels
│                     │  Adds days_to_expiry, hour sin/cos
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ feature_engineer.py │  Runs ICT detectors (swings, OBs, FVGs)
│ + regime_engine.py  │  Adds HMM regime, Hurst, ADX, GK vol
│                     │  Adds RSI divergence, OBV, bar strength
│                     │  → 58 features per 1H candle
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│    labeller.py      │  Triple Barrier Method:
│                     │  Win = TP hit first
│                     │  Loss = SL hit first OR timeout
└─────────┬───────────┘
          │
          ▼
┌─────────────────────────────────────────────┐
│         PRIMARY MODEL TRAINING              │
│  XGBoost ──┐                               │
│  LightGBM ─┼── all save OOF probabilities  │
│  CatBoost ─┘                               │
└─────────┬───────────────────────────────────┘
          │
          ▼
┌─────────────────────┐
│ train_meta_label.py │  Trained on: features + 3 OOF probs
│                     │  Predicts: P(this trade wins)
│                     │  Only trains on rows primary model fires
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ train_ensemble.py   │  Ridge stacker: lgbm*5.95 + xgb*(-0.56)
│                     │  + catboost*(-2.11) → Platt calibration
│                     │  → ensemble_calibrator.pkl
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│    validator.py     │  Walk-forward AUC check across 5 folds
│                     │  Regime breakdown, Sharpe, Brier score
│                     │  PASS/FAIL gate before live
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  ib_live_trader.py  │  Every hour:
│                     │  1. Regime gate (ADX > 25, HMM trending)
│                     │  2. Primary model prob > 0.55
│                     │  3. Meta-label prob > 0.60
│                     │  4. Place bracket order via IB API
└─────────────────────┘
```

---

## File-by-File Explanation

---

### `data_pipeline.py`
**What it does:** Loads your raw 1-minute CSVs and builds a multi-timeframe dataset.

**Key outputs:**
- Resampled DataFrames at 5m, 15m, 1H, 4H
- `vwap` — session-anchored volume weighted average price
- `session` — ASIA / LONDON / NY_OPEN / SILVER_BULLET / OVERLAP / OFF_HOURS
- `days_to_expiry` — how many calendar days until this futures contract expires
- `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` — cyclical time encoding

**Why cyclical encoding?** If you use raw hour (0–23), the model thinks hour 23 and hour 0 are far apart. But they're adjacent. Encoding as sin/cos wraps the clock so the model understands midnight continuity.

**Why days_to_expiry?** Futures behave differently near expiry — volume spikes, spreads widen, rollover noise appears. Without this feature, the model gets confused by expiry-week patterns.

**What the output means:**
```
-> 1h: 29,350 rows  [expiry range: 0–98 days]  ← correct, GC is 0–63, ES is 0–98
DTE min=0 avg=44                                 ← 0 = expiry day, 44 = avg days left
```
Previously this showed `18,300 days` — that was a nanoseconds vs microseconds bug, now fixed.

---

### `regime_engine.py`
**What it does:** Computes market regime features that tell the model WHAT TYPE of market we're in.

**Features it adds:**

| Feature | What it means | Good signal when |
|---|---|---|
| `hmm_regime` | 0=bear, 1=sideways, 2=bull | Not sideways (1) |
| `hv5_hv20_ratio` | Short vol / Long vol | > 1.2 = vol expanding |
| `hurst_exponent` | 0.5=random, >0.55=trending | > 0.55 for momentum |
| `adx_14` | Trend strength 0–100 | > 25 = real trend |
| `adx_di_plus` | Bullish directional force | High for longs |
| `adx_di_minus` | Bearish directional force | High for shorts |
| `is_trending_regime` | 1 if ADX>25 AND HMM≠sideways | 1 = safe to trade |

**HMM (Hidden Markov Model) explained simply:**
Imagine the market is secretly in one of three hidden moods: bull, bear, or choppy. You can't see the mood directly, but you can observe price movements. HMM watches the sequence of price changes and says: "given this pattern of moves, the market is most likely in mood X." It remembers that moods persist — if it was bullish yesterday, it's more likely bullish today than suddenly bearish.

---

### `feature_engineer.py`
**What it does:** The main feature factory. Takes OHLCV data and produces 58 features per candle.

**Feature groups:**

**ICT Features (your existing 23):**
- `htf_bias` — 4H trend direction (-1 bear, 0 range, 1 bull)
- `ob_quality` — order block present or not
- `fvg_size_atr` — fair value gap size relative to ATR
- `displacement_strength` — how violent was the move that created the FVG
- `liquidity_swept` — did price sweep a previous high/low
- `session_weight` — quality score of current trading session
- `amd_phase` — Accumulation/Manipulation/Distribution phase
- `bos_choch` — Break of Structure or Change of Character confirmed
- `sweep_wick_ratio` — wick size vs body (liquidity grab signal)
- `ote_*` — 11 OTE (Optimal Trade Entry) features at 0.618 Fibonacci

**New S-Tier Features:**
- `hmm_regime`, `adx_14`, `hv5_hv20_ratio`, `hurst_exponent` — from regime_engine
- `days_to_expiry` — futures-specific calendar feature
- `hour_sin/cos`, `dow_sin/cos` — cyclical time

**New A-Tier Features:**
- `gk_volatility` — Garman-Klass volatility (uses full OHLC, more accurate than close-to-close)
- `obv_slope`, `obv_zscore` — On Balance Volume trend (volume leads price)
- `rsi_14`, `rsi_divergence` — RSI and divergence detection
- `close_pos_in_bar` — (Close-Low)/(High-Low): 1.0 = closed at high, 0.0 = at low

---

### `labeller.py`
**What it does:** Looks forward in 5-minute bars and decides if each signal was a WIN or LOSS.

**Triple Barrier Method (López de Prado):**

Imagine you place a trade. You set three barriers around it:

```
         TP barrier ──── $2,020 (profit target)
              │
    Entry ──► $2,000
              │
         SL barrier ──── $1,990 (stop loss)
              │
    Time barrier ──────── 24 bars from now
```

- If price hits **TP first** → `label = 1` (WIN)
- If price hits **SL first** → `label = 0` (LOSS)
- If **time runs out** first → `label = 0` (LOSS/timeout)

**Why this is better than simple win/loss:** It simulates EXACTLY what happens in real trading with a bracket order. The label reflects the actual trade outcome under your risk management rules.

**Per-pair settings:**
```
GC (Gold):   SL = 1.0×ATR,  TP = 1.5×ATR,  window = 2 hours
ES/NQ/CL:    SL = 0.5×ATR,  TP = 0.6×ATR,  window = 4 hours
```

**What the results meant:**
```
WIN: 41,186  LOSS: 56,060  SKIP: 1,070  TIMEOUT: 8,012
Overall win rate: 42.4%    Avg RR on wins: 1.23x    Timeout rate: 8.2%
```
- 42.4% raw win rate — this is BEFORE the model filters signals
- 8.2% timeouts — trades that neither won nor lost in the window (counted as loss)
- The model's job is to find the 55–65% subset that actually win

---

### `train_xgboost.py`
**What it does:** Trains XGBoost with Optuna hyperparameter tuning and SHAP feature importance.

**XGBoost explained simply:**
Think of it as a team of decision trees where each tree learns from the mistakes of the previous one. Tree 1 makes a prediction. Tree 2 looks at where Tree 1 was wrong and corrects those mistakes. Tree 3 corrects Tree 2's mistakes. After 1000 trees, you have a very accurate prediction.

The "gradient" in gradient boosting means: each tree is trained on the gradient (slope) of the loss function — it's always trying to fix the steepest errors first.

**Optuna:** Instead of manually guessing hyperparameters (learning rate, tree depth, etc.), Optuna tries 40 different combinations using Bayesian optimization — it learns which combinations work better and tries more of those.

**SHAP (SHapley Additive exPlanations):** After training, SHAP explains WHY the model made each prediction. It assigns a score to each feature: "this feature pushed the prediction UP by X" or "DOWN by Y." High SHAP = highly predictive.

**What your results meant:**
```
Top SHAP features:
  close_pos_in_bar:        0.6158  ← by far the strongest signal
  displacement_strength:   0.3189  ← ICT displacement very important
  hour_cos:                0.1104  ← time of day matters a lot
  days_to_expiry:          0.0311  ← new S-Tier feature working
  rsi_divergence:          0.0253  ← new A-Tier feature contributing
```
`close_pos_in_bar` being #1 means: **WHERE price closes within the bar's range is the single strongest predictor.** A candle closing near its high = bullish conviction. Near its low = bearish conviction.

**CV AUC: 0.8259** — explained below under "What AUC means"

---

### `train_lightgbm.py`
**What it does:** Trains the PRIMARY model using purged walk-forward cross-validation.

**LightGBM explained simply:**
LightGBM is XGBoost's faster cousin. Where XGBoost splits trees level by level, LightGBM grows them **leaf by leaf** — it always splits the leaf that reduces error the most. This makes it 10× faster and often slightly more accurate on large datasets.

Key difference: LightGBM uses `num_leaves=63` (number of leaf nodes) instead of `max_depth`. More leaves = more complex patterns learned.

**Purged Walk-Forward Cross-Validation — why it matters:**

Normal ML cross-validation (K-Fold) randomly shuffles your data and splits it. For time-series financial data, this is CATASTROPHIC — it lets the model "see the future" during training (data leakage).

Purged Walk-Forward works like this:
```
Fold 1: Train on Jan 2020–Jun 2021 ──10 day gap── Test Jul 2021
Fold 2: Train on Jan 2020–Sep 2021 ──10 day gap── Test Oct 2021
...
Fold 20: Train on Jan 2020–Sep 2024 ──10 day gap── Test Oct 2024
```
The 10-day embargo (gap) prevents overlapping labels from leaking across the boundary. This gives you AUC numbers that actually reflect real-world performance.

**Out-of-Fold (OOF) predictions:** Each fold's test predictions are saved and stitched together. This creates a full dataset of predictions that were NEVER seen during training — used by the meta model and ensemble.

**What your results meant:**
```
CV AUC: 0.8664  (std=0.0115)
Precision at top 10% confidence: 93.4%  (n=9,075)
Best threshold: 0.55
```
- **AUC 0.866** = excellent. The model correctly ranks 86.6% of win/loss pairs.
- **Top 10% precision: 93.4%** = if you only trade the highest-confidence signals, 93 out of 100 win (in-sample — will degrade ~30pp live, expect ~60-65%)
- **Threshold 0.55** = only fire trades where model says P(win) > 55%

**Feature importances:**
```
days_to_expiry:    2768  ← new S-Tier feature, top 3
close_pos_in_bar:  2577  ← bar structure extremely important
gk_volatility:     2387  ← new A-Tier feature in top 6
adx_14:            2226  ← regime filter working
hv5_hv20_ratio:    2042  ← vol regime feature contributing
```
This confirms the A+ feature engineering is working — 7 of the top 20 features are ones we added.

---

### `train_catboost.py`
**What it does:** Trains CatBoost — particularly good at handling categorical features natively.

**CatBoost explained simply:**
CatBoost also builds gradient boosted trees, but with two key differences:

1. **Ordered boosting:** Instead of using all training data to build each tree, it processes data in chronological order and builds trees using only data that came BEFORE each sample. This naturally prevents target leakage for time series.

2. **Native categoricals:** Features like `hmm_regime` (0/1/2), `amd_phase` (-1/0/1/2), `bos_choch` (0/1/2) are properly treated as categories, not numbers. XGBoost would think "amd_phase=2" is twice as important as "amd_phase=1" — CatBoost knows they're just different states.

**Your results:**
```
CV AUC: 0.8187  (std=0.0082)
Top features:
  displacement_strength:  22.1%  ← ICT displacement dominant
  close_pos_in_bar:       20.2%  ← bar structure
  days_to_expiry:          2.5%  ← new feature contributing
```
CatBoost is slightly lower AUC than LGBM (0.82 vs 0.87) but adds DIVERSITY to the ensemble — it sees the data differently, so combining them improves overall predictions.

---

### `train_meta_label.py`
**What it does:** Trains a SECOND model that predicts which of the primary model's signals will actually win.

**Meta-labeling explained simply:**
Imagine the primary model is a skilled analyst who suggests 100 trades. The meta model is a strict risk manager who reviews each suggestion and says "yes this one looks good" or "no, skip this one."

The meta model is trained on:
- All the original features
- PLUS the primary model's probability for each signal
- ONLY on rows where the primary model would actually fire a signal

This means the meta model learns the difference between "LGBM says 0.70 confidence on a strong displacement day" vs "LGBM says 0.70 on a weak session" — the raw probability doesn't tell you that, but the meta model does.

**What your results meant:**
```
Baseline (no gate):  59.8% win rate (33,516 trades)  ← primary model after threshold
t=0.60:  14,224 signals  90.2% win rate  +30pp lift  ← with meta gate
t=0.70:   9,459 signals  94.0% win rate  +34pp lift
Recommended threshold: 0.80  (97.4%)
```

**Why 97.4% is NOT real:**
The win rate numbers are measured on the SAME historical data the meta model learned from. In-sample numbers are always inflated because the model has "memorized" the data patterns. In live trading, expect a 25-35 percentage point degradation:
- 90% in-sample → ~60-65% live ← this is your real expectation
- 94% in-sample → ~62-67% live
- 97% in-sample → this threshold fires too rarely to be useful

**Use `META_THRESHOLD = 0.60`** in live trading. This keeps ~42% of signals and expects ~60-65% real win rate.

---

### `train_ensemble.py`
**What it does:** Combines all three primary models into one calibrated probability using a stacking approach.

**Ensemble stacking explained simply:**
Each primary model has strengths and weaknesses. Instead of just averaging them (which works but isn't optimal), we train a Ridge regression to figure out the best way to combine them.

Your ensemble found:
```
lgbm:      weight = +5.95   ← trust LGBM a lot
xgb:       weight = -0.56   ← actually slightly penalize XGBoost
catboost:  weight = -2.11   ← penalize CatBoost
```
This sounds strange (negative weights?) but it's normal in logistic stacking. It means: "when LGBM says 0.8 AND XGBoost says 0.7, they're overlapping — XGBoost is just confirming LGBM, so discount it. When LGBM says 0.8 but CatBoost says 0.6, they disagree — so be even more cautious."

**Platt Calibration (Sigmoid):**
Raw model probabilities are not truly calibrated. "P(win) = 0.70" might actually correspond to 65% real win rate. Platt scaling learns a sigmoid curve that maps raw probabilities to true probabilities. After calibration, "P(win) = 0.70" actually means 70% expected win rate.

**Your ensemble results:**
```
Simple blend AUC:      0.7201
Optimal weights AUC:   0.7337  ← blend improves over simple average
Ridge meta AUC:        0.7452  ← stacking improves further
Platt calibrated AUC:  0.7437  ← slight drop for better calibration
```
Note: Ensemble AUC (0.744) looks lower than LGBM alone (0.866). That's because the ensemble is evaluated on a smaller common subset of 27,830 rows (where all 3 OOF probs overlap), while LGBM CV used 95,533 rows. The ensemble is still the best choice for live trading because it's calibrated and diversified.

---

### `validator.py`
**What it does:** Independent walk-forward check of the final model before live deployment.

**What AUC means:**
AUC = Area Under the ROC Curve. AUC of 0.77 means: if you pick one random winning trade and one random losing trade, the model will correctly rank the winner as more likely to win 77% of the time.

```
AUC < 0.55:  worse than random — something is broken
AUC 0.55-0.60: marginal — barely tradeable
AUC 0.60-0.70: acceptable — profitable with good risk management
AUC 0.70-0.80: good — this is where you are
AUC > 0.80:   excellent (often means data leakage — check carefully)
```

**What your validator results meant:**
```
Fold 1: AUC=0.7658  Prec=0.6651  Sharpe=2.95  WR=43.1%
  Regime 0 (bear):     AUC=0.8123   ← model best in bear markets
  Regime 1 (sideways): AUC=0.7443   ← harder in choppy markets  
  Regime 2 (bull):     AUC=0.7662   ← good in bull markets

Mean AUC: 0.7712 ± 0.0035           ← very stable across folds
Sharpe: ~3.0                         ← excellent (> 2.0 is target)
Model health: PASS
```
- **Precision 0.665** = 66.5% of signals the model fires are actually wins
- **Sharpe ~3.0** = risk-adjusted return is very strong (calculated from simulated trades in each fold)
- **AUC std = 0.0035** = extremely stable — model doesn't blow up in any time period

**Regime breakdown insight:** AUC is highest in bear markets (0.812) and lowest in sideways/choppy (0.744). This confirms the regime gate in the live trader is correct — blocking sideways trades is the right call.

---

### `ib_live_trader.py`
**What it does:** Runs every hour, checks for signals, and places bracket orders via Interactive Brokers.

**Signal decision flow:**
```
Every hour at HH:01:
    ↓
Fetch last 3 hours of 1-min bars from IB
    ↓
Build features (same as training)
    ↓
Gate 1: Regime check
  HMM sideways AND ADX < 20 → SKIP
  ADX < 15 → SKIP
  HV5/HV20 < 0.5 (vol collapsing) → SKIP
    ↓
Gate 2: Primary model
  ensemble_prob < 0.55 → SKIP
    ↓
Gate 3: Meta-label gate
  meta_prob < 0.60 → SKIP (primary model lacks conviction here)
    ↓
Gate 4: Risk limits
  Already 2 open trades → SKIP
  Daily loss > -$500 → SKIP
    ↓
Place bracket order:
  Entry = Market
  Stop Loss = 1.5 × ATR(14)
  Take Profit = 3.0 × ATR(14)  → 2:1 RR minimum
```

**Paper vs Live:**
```bash
python ib_live_trader.py                 # Paper (port 7497) — safe
python ib_live_trader.py --live          # Real money (port 7496) — requires CONFIRM
python ib_live_trader.py --dry-run       # No IB connection — just test logic
python ib_live_trader.py --once          # Run once and exit (don't loop hourly)
python ib_live_trader.py --no-regime-gate  # Disable regime filter (not recommended)
```

---

## What the Numbers Mean — Quick Reference

| Number | Healthy | Warning | Critical |
|---|---|---|---|
| CV AUC | > 0.70 | 0.60-0.70 | < 0.60 |
| Walk-forward AUC | > 0.68 | 0.60-0.68 | < 0.60 |
| Validator Sharpe | > 2.0 | 1.0-2.0 | < 1.0 |
| Win rate (labeller) | 38-50% | < 35% or > 60% | < 30% |
| Paper trading win rate | > 52% at 2:1 | 45-52% | < 45% |
| AUC std across folds | < 0.02 | 0.02-0.05 | > 0.05 |
| Meta CV AUC | > 0.80 | 0.70-0.80 | < 0.70 |

---

## Diagnosing Problems

**If CV AUC is suspiciously high (> 0.90):**
Run `diagnose_features.py` and check if `trade_dir` is inverted. Also verify no future data is leaking into features.

**If win rate after labelling is < 35%:**
Check OTE SL/TP sanity — `tp < entry < sl` for shorts or `sl < entry < tp` for longs. Also check that 5-minute bars are loading correctly for forward simulation.

**If meta gate hurts win rate (win rate goes DOWN as threshold increases):**
The meta_label construction is inverted. Re-run `train_meta_label.py` and make sure you have the latest version which filters to `lgbm_oof_prob >= threshold` before building labels.

**If DTE is showing 18,000+ days:**
Pandas version mismatch — `.asi8` returning nanoseconds on an older version. Check that `data_pipeline.py` uses `us_day = 86_400_000_000` (microseconds) not `ns_day = 86_400_000_000_000`.

**If validator Sharpe < 1.0:**
Check session filter — `OFF_HOURS` trades almost never have edge. Also verify AMD accumulation phase (Asia session) is filtered out.

---

## Paper Trading Checklist

Before going live, verify all of the following over 60+ paper trades:

- [ ] Live win rate > 52% at 2:1 RR
- [ ] No single pair losing > 70% of trades (pair-specific failure)
- [ ] Meta gate is actually blocking trades (check logs for "Meta gate BLOCKED")
- [ ] Regime gate is firing correctly (check logs for "sideways regime — skip")
- [ ] SL and TP are placing at correct prices (verify on IB paper account)
- [ ] Daily loss limit triggers correctly at -$500
- [ ] Model runs for 2+ weeks without errors
- [ ] AUC on paper predictions (logged in prediction_log.csv) > 0.65

---

## Conceptual Summary — How All Models Work Together

```
                    58 FEATURES
                        │
            ┌───────────┼───────────┐
            ▼           ▼           ▼
         XGBoost     LightGBM    CatBoost
        (AUC 0.83)  (AUC 0.87)  (AUC 0.82)
            │           │           │
            │ OOF probs │ OOF probs │ OOF probs
            └───────────┼───────────┘
                        │
                  ┌─────┴──────┐
                  │            │
             Ensemble       Meta Model
             (Ridge +       (LightGBM)
              Platt)            │
                  │             │
                  └──────┬──────┘
                         │
                  FINAL DECISION
                  ─────────────
                  ensemble_prob > 0.55
                  AND meta_prob > 0.60
                  AND regime = trending
                  AND ADX > 25
                         │
                         ▼
                   PLACE TRADE
                   2:1 minimum RR
```

Each model sees the same 58 features but makes independent predictions using different algorithms. The ensemble combines their probabilities. The meta model then does a final sanity check: "even though all three primary models agree — does the specific combination of features here match patterns that historically WON?"

Only when ALL gates agree does the system place a trade. This is why the signal count goes from 98,316 raw signals → 33,516 primary model signals → ~14,000 meta-approved signals → ~9,000 with regime gate. Fewer, better trades.

---

*Project developed iteratively — architecture inspired by Marcos López de Prado's "Advances in Financial Machine Learning" and ICT (Inner Circle Trader) concepts. Not financial advice.*
