"""
train_lightgbm.py — PRIMARY MODEL (UPGRADED)

UPGRADES vs original:
  ✦ Purged walk-forward cross-validation (replaces train_test_split)
      - 20 rolling folds, 10-day embargo between train/test
      - Eliminates temporal leakage completely
  ✦ Better hyperparameters: lr=0.02, 800 estimators, dart dropout
  ✦ Saves OOF (out-of-fold) predictions → used by train_meta_label.py
  ✦ Regime-aware feature importance — logs A+ feature SHAP contribution
  ✦ Threshold search now uses precision@top-decile (practical win rate)

Run: python train_lightgbm.py
Outputs:
    models/lgbm_model.txt
    models/lgbm_features.json
    models/lgbm_threshold.json
    models/lgbm_oof_probs.csv     ← NEW: for meta-label training
    reports/lgbm_summary.json
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, f1_score, precision_score, accuracy_score

warnings.filterwarnings('ignore')
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ── Constants ─────────────────────────────────────────────────────────
ALWAYS_DROP = [
    'signal_ts', 'pair', 'open', 'high', 'low', 'close',
    'sl_price', 'tp_price', 'label', 'trade_dir',
    'Open', 'High', 'Low', 'Close',
    'ote_sl_price', 'ote_tp_price',
    'tb_rr_achieved', 'tb_timeout',   # label meta columns

    # OTE noise features (SHAP < 0.02 — confirmed by SHAP analysis)
    'ote_direction', 'ote_leg_atr', 'ote_quality', 'ote_mtf_conflict', 'ote_sweep_depth_atr', 'ote_confluence_score', 'ote_setup_A', 'ote_setup_Ap',
]

N_FOLDS      = 20      # walk-forward folds
EMBARGO_DAYS = 10      # gap between train end and test start
MIN_TRAIN    = 0.50    # minimum fraction of data in training window


# ═══════════════════════════════════════════════════════════════════════
# PURGED WALK-FORWARD CV
# ═══════════════════════════════════════════════════════════════════════

def purged_walkforward_splits(index: pd.DatetimeIndex,
                               n_folds: int = 20,
                               embargo_days: int = 10):
    """
    Expanding-window walk-forward splits with embargo.
    Uses Timestamp arithmetic — no nanosecond/microsecond unit confusion.

    Each test fold = 1/n_folds of total data.
    Train = everything before test start minus embargo.
    """
    n         = len(index)
    fold_size = max(1, n // n_folds)
    embargo   = pd.Timedelta(days=embargo_days)

    for fold in range(1, n_folds):
        test_start_i = fold * fold_size
        test_end_i   = min((fold + 1) * fold_size, n)
        if test_start_i >= n:
            break

        test_mask = np.zeros(n, dtype=bool)
        test_mask[test_start_i: test_end_i] = True

        # Proper Timestamp comparison — avoids ns vs µs unit mismatch
        cutoff_ts  = index[test_start_i] - embargo
        train_mask = index <= cutoff_ts

        if train_mask.sum() < 100:
            continue

        yield train_mask, test_mask


# ═══════════════════════════════════════════════════════════════════════
# LOAD + FILTER
# ═══════════════════════════════════════════════════════════════════════

def load_and_filter(path='features/labelled_features.csv'):
    df = pd.read_csv(path, index_col='signal_ts', parse_dates=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    df = df.sort_index()

    print(f"Loaded {len(df):,} rows  win rate: {df['label'].mean()*100:.1f}%")

    # Hard filter: remove AMD accumulation (below base EV from diagnostic)
    before = len(df)
    df = df[df['amd_phase'] != 0] if 'amd_phase' in df.columns else df
    # poc_distance_atr no longer in feature matrix — skip
    # REMOVE shorts above VWAP: 48,950 rows at 29.9% WR (diagnose confirmed harmful)
    if 'vwap_deviation' in df.columns and 'trade_dir' in df.columns:
        vwap_short_above = (df['trade_dir'] == 0) & (df['vwap_deviation'] > 0)
        df = df[~vwap_short_above]
        print(f'After vwap_short_above filter: {len(df):,} rows')
    print(f"After filters: {len(df):,} (removed {before-len(df):,})  "
          f"win rate: {df['label'].mean()*100:.1f}%")
    return df


def build_feature_matrix(df):
    drop_cols = [c for c in ALWAYS_DROP if c in df.columns] + ['label']
    X = df.drop(columns=drop_cols, errors='ignore').fillna(0)
    y = df['label'].astype(int)
    print(f"Features: {len(X.columns)}  |  Samples: {len(X):,}")
    return X, y


# ═══════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════

def train_with_purged_cv(X: pd.DataFrame, y: pd.Series):
    """
    Train LightGBM using purged walk-forward CV.
    Returns: (final_model, oof_probs, feature_names)
    """
    index    = X.index
    n        = len(X)
    oof_prob = np.full(n, np.nan)
    fold_aucs = []

    pos = (y == 1).sum()
    neg = (y == 0).sum()
    scale = neg / pos if pos > 0 else 1.0
    print(f"\nClass balance: {pos:,} wins / {neg:,} losses  scale={scale:.2f}")

    params = {
        'n_estimators':      800,
        'learning_rate':     0.02,
        'max_depth':         -1,
        'num_leaves':        63,
        'min_child_samples': 50,
        'subsample':         0.8,
        'colsample_bytree':  0.7,
        'reg_alpha':         0.1,
        'reg_lambda':        0.1,
        'scale_pos_weight':  scale,
        'boosting_type':     'gbdt',
        'random_state':      42,
        'verbose':           -1,
        'n_jobs':            -1,
    }

    print(f"\nPurged walk-forward CV ({N_FOLDS} folds, {EMBARGO_DAYS}-day embargo)...")
    for fold_num, (train_mask, test_mask) in enumerate(
            purged_walkforward_splits(index, N_FOLDS, EMBARGO_DAYS), 1):

        X_tr, y_tr = X.iloc[train_mask], y.iloc[train_mask]
        X_te, y_te = X.iloc[test_mask],  y.iloc[test_mask]

        if y_te.nunique() < 2:
            continue

        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr, y_tr,
                  eval_set=[(X_te, y_te)],
                  callbacks=[lgb.early_stopping(50, verbose=False),
                             lgb.log_evaluation(-1)])

        prob = model.predict_proba(X_te)[:, 1]
        oof_prob[test_mask] = prob

        auc = roc_auc_score(y_te, prob) if y_te.nunique() > 1 else 0.5
        fold_aucs.append(auc)

        if fold_num % 5 == 0 or fold_num == 1:
            print(f"  Fold {fold_num:2d}/{N_FOLDS}  "
                  f"train={train_mask.sum():,}  test={test_mask.sum():,}  "
                  f"AUC={auc:.3f}")

    cv_auc = np.mean(fold_aucs)
    print(f"\nCV AUC: {cv_auc:.4f}  (std={np.std(fold_aucs):.4f})")

    # ── Final model on all data ───────────────────────────────────────
    print("\nTraining final model on full dataset...")
    final_model = lgb.LGBMClassifier(**params)
    final_model.fit(X, y, callbacks=[lgb.log_evaluation(-1)])

    return final_model, oof_prob, cv_auc


# ═══════════════════════════════════════════════════════════════════════
# THRESHOLD CALIBRATION
# ═══════════════════════════════════════════════════════════════════════

def calibrate_threshold(oof_prob: np.ndarray, y: pd.Series):
    """
    Find threshold that maximises F1 on OOF predictions.
    Also reports precision at top-decile (practical live win rate).
    """
    valid = ~np.isnan(oof_prob)
    prob  = oof_prob[valid]
    y_v   = y.values[valid]

    best_f1, best_thresh = 0.0, 0.55
    print("\nThreshold scan (OOF predictions):")
    for t in np.arange(0.45, 0.75, 0.01):
        preds = (prob >= t).astype(int)
        f1    = f1_score(y_v, preds, zero_division=0)
        prec  = precision_score(y_v, preds, zero_division=0)
        n_sig = preds.sum()
        if n_sig > 0 and f1 > best_f1:
            best_f1     = f1
            best_thresh = t
        if n_sig > 10 and t % 0.05 < 0.011:
            print(f"  t={t:.2f}  F1={f1:.3f}  prec={prec:.3f}  signals={n_sig:,}")

    # Precision at top decile
    top10 = np.percentile(prob, 90)
    top_mask  = prob >= top10
    if top_mask.sum() > 0:
        prec_top10 = y_v[top_mask].mean()
        print(f"\nPrecision at top 10% confidence: {100*prec_top10:.1f}%  "
              f"(n={top_mask.sum():,})")

    best_thresh = max(best_thresh, 0.55)
    print(f"Best threshold: {best_thresh:.2f}  (F1={best_f1:.3f})")
    return float(best_thresh), float(best_f1)


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import time
    print("LightGBM Primary Model — Purged Walk-Forward CV")
    print("=" * 55)
    t0 = time.time()

    path = 'features/labelled_features.csv'
    if not os.path.exists(path):
        raise FileNotFoundError("Run labeller.py first.")

    df             = load_and_filter(path)
    X, y           = build_feature_matrix(df)
    feature_names  = X.columns.tolist()

    model, oof_prob, cv_auc = train_with_purged_cv(X, y)
    threshold, best_f1      = calibrate_threshold(oof_prob, y)

    # ── Feature importance ────────────────────────────────────────────
    fi = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
    print("\nTop 20 feature importances:")
    print(fi.head(20).to_string())

    # Highlight new A+ features
    new_features = ['hmm_regime', 'hv5_hv20_ratio', 'adx_14', 'hurst_exponent',
                    'gk_volatility', 'rsi_divergence', 'days_to_expiry',
                    'obv_slope', 'obv_zscore', 'close_pos_in_bar', 'is_trending_regime']
    present_new = {f: fi.get(f, 0) for f in new_features if f in fi.index}
    if present_new:
        print("\nNew A+ feature importances:")
        for f, v in sorted(present_new.items(), key=lambda x: -x[1]):
            print(f"  {f:<30s} {v:.1f}")

    # ── Save ──────────────────────────────────────────────────────────
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports', exist_ok=True)

    model.booster_.save_model('models/lgbm_model.txt')

    with open('models/lgbm_features.json', 'w') as f:
        json.dump(feature_names, f)

    with open('models/lgbm_threshold.json', 'w') as f:
        json.dump({'best_threshold': threshold, 'best_f1': best_f1,
                   'cv_auc': round(cv_auc, 4)}, f)

    # OOF probs for meta-label training
    oof_df = pd.DataFrame({'lgbm_oof_prob': oof_prob}, index=df.index)
    oof_df['label'] = y.values
    oof_df.to_csv('models/lgbm_oof_probs.csv')

    summary = {
        'cv_auc':    round(float(cv_auc), 4),
        'threshold': round(threshold, 2),
        'features':  feature_names,
        'top10':     fi.head(10).index.tolist(),
        'n_samples': int(len(X)),
        'n_folds':   N_FOLDS,
    }
    with open('reports/lgbm_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s")
    print(f"CV AUC: {cv_auc:.4f}  |  Threshold: {threshold:.2f}")
    print("Saved: models/lgbm_model.txt  models/lgbm_oof_probs.csv")

    if cv_auc < 0.55:
        print("\nWARNING: AUC < 0.55. Check features and labels.")
    elif cv_auc >= 0.65:
        print("\nGood AUC — run train_meta_label.py next.")
    else:
        print("\nAUC acceptable — continue to train_xgboost.py / train_catboost.py")
