"""
train_catboost.py — CatBoost (UPGRADED)

UPGRADES vs original:
  ✦ Purged walk-forward CV (replaces 80/20 static split)
  ✦ Saves OOF predictions → models/catboost_oof_probs.csv
  ✦ Better hyperparams: lr=0.02, 1200 iterations
"""

import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, precision_score, confusion_matrix

try:
    from catboost import CatBoostClassifier, Pool
except ImportError:
    raise ImportError("Run: pip install catboost")

ALWAYS_DROP = [
    'signal_ts', 'pair', 'open', 'high', 'low', 'close',
    'sl_price', 'tp_price', 'label', 'trade_dir',
    'Open', 'High', 'Low', 'Close',
    'ote_sl_price', 'ote_tp_price',
    'tb_rr_achieved', 'tb_timeout',
    # OTE noise (SHAP < 0.02)
    'ote_direction', 'ote_leg_atr', 'ote_quality',
    'ote_mtf_conflict', 'ote_sweep_depth_atr',
    'ote_confluence_score', 'ote_setup_A', 'ote_setup_Ap',
]

CAT_FEATURES = [
    'htf_bias', 'amd_phase', 'bos_choch', 'mtf_aligned',
    'candle_pos_in_4h', 'hmm_regime', 'is_trending_regime',
    'is_friday_close', 'is_month_end',
]

N_FOLDS      = 20
EMBARGO_DAYS = 10


# ═══════════════════════════════════════════════════════════════════════
# PURGED WALK-FORWARD
# ═══════════════════════════════════════════════════════════════════════

def purged_walkforward_splits(index, n_folds=20, embargo_days=10):
    """
    Expanding-window walk-forward splits with embargo.
    Uses Timestamp arithmetic — no unit mismatch.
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

        # Proper Timestamp comparison — no nanosecond/microsecond unit confusion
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

    before = len(df)
    if 'amd_phase' in df.columns:
        df = df[df['amd_phase'] != 0]
    # poc_distance_atr no longer in feature matrix — skip
    # REMOVE shorts above VWAP: 48,950 rows at 29.9% WR (diagnose confirmed harmful)
    if 'vwap_deviation' in df.columns and 'trade_dir' in df.columns:
        vwap_short_above = (df['trade_dir'] == 0) & (df['vwap_deviation'] > 0)
        df = df[~vwap_short_above]
        print(f'After vwap_short_above filter: {len(df):,} rows')
    print(f"After filters: {len(df):,} (removed {before-len(df):,})")
    return df


def build_feature_matrix(df):
    drop_cols = [c for c in ALWAYS_DROP if c in df.columns] + ['label']
    X = df.drop(columns=drop_cols, errors='ignore').fillna(0)
    y = df['label'].astype(int)

    cat_cols_present = [c for c in CAT_FEATURES if c in X.columns]
    for col in cat_cols_present:
        X[col] = X[col].fillna(0).astype(int)

    print(f"Features: {len(X.columns)}  Cat features: {cat_cols_present}")
    return X, y, cat_cols_present


# ═══════════════════════════════════════════════════════════════════════
# TRAINING WITH PURGED CV
# ═══════════════════════════════════════════════════════════════════════

def train_with_purged_cv(X, y, cat_cols):
    pos   = (y == 1).sum()
    neg   = (y == 0).sum()
    scale = neg / pos if pos > 0 else 1.0
    print(f"\nClass balance: {pos:,} wins / {neg:,} losses  scale={scale:.2f}")

    cat_indices = [X.columns.tolist().index(c) for c in cat_cols if c in X.columns]

    params = {
        'iterations':            1200,
        'learning_rate':         0.02,
        'depth':                 6,
        'l2_leaf_reg':           3.0,
        'min_data_in_leaf':      30,
        'random_seed':           42,
        'eval_metric':           'AUC',
        'loss_function':         'Logloss',
        'scale_pos_weight':      scale,
        'verbose':               False,
        'early_stopping_rounds': 80,
        'use_best_model':        True,
    }

    n        = len(X)
    oof_prob = np.full(n, np.nan)
    fold_aucs = []
    X_arr = X.values
    y_arr = y.values

    print(f"\nPurged walk-forward CV ({N_FOLDS} folds, {EMBARGO_DAYS}-day embargo)...")
    for fold_num, (train_mask, test_mask) in enumerate(
            purged_walkforward_splits(X.index, N_FOLDS, EMBARGO_DAYS), 1):

        X_tr = pd.DataFrame(X_arr[train_mask], columns=X.columns)
        y_tr = pd.Series(y_arr[train_mask])
        X_te = pd.DataFrame(X_arr[test_mask],  columns=X.columns)
        y_te = pd.Series(y_arr[test_mask])

        if y_te.nunique() < 2:
            continue

        for col in cat_cols:
            if col in X_tr.columns:
                X_tr[col] = X_tr[col].astype(int)
                X_te[col] = X_te[col].astype(int)

        train_pool = Pool(X_tr, y_tr, cat_features=cat_indices)
        eval_pool  = Pool(X_te, y_te, cat_features=cat_indices)

        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=eval_pool, verbose=False)

        test_pool = Pool(X_te, cat_features=cat_indices)
        prob      = model.predict_proba(test_pool)[:, 1]
        oof_prob[test_mask] = prob
        auc = roc_auc_score(y_te, prob)
        fold_aucs.append(auc)

        if fold_num % 5 == 0 or fold_num == 1:
            print(f"  Fold {fold_num:2d}/{N_FOLDS}  "
                  f"train={train_mask.sum():,}  AUC={auc:.3f}")

    cv_auc = np.mean(fold_aucs)
    print(f"\nCV AUC: {cv_auc:.4f}  (std={np.std(fold_aucs):.4f})")

    # Final model on all data
    # use_best_model=True requires eval_set — strip it for full-data fit
    print("Training final model on full data...")
    for col in cat_cols:
        if col in X.columns:
            X[col] = X[col].astype(int)
    final_params = {k: v for k, v in params.items()
                    if k not in ('use_best_model', 'early_stopping_rounds')}
    full_pool   = Pool(X, y, cat_features=cat_indices)
    final_model = CatBoostClassifier(**final_params)
    final_model.fit(full_pool, verbose=100)

    return final_model, oof_prob, cv_auc, cat_indices


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def run():
    print("CatBoost — Purged Walk-Forward CV")
    print("=" * 50)
    t0 = time.time()

    path = 'features/labelled_features.csv'
    if not os.path.exists(path):
        raise FileNotFoundError("Run labeller.py first.")

    df = load_and_filter(path)
    X, y, cat_cols = build_feature_matrix(df)
    model, oof_prob, cv_auc, cat_indices = train_with_purged_cv(X, y, cat_cols)

    # Threshold search on OOF
    valid  = ~np.isnan(oof_prob)
    prob_v = oof_prob[valid]
    y_v    = y.values[valid]
    best_f1, best_thresh = 0.0, 0.55
    for t in np.arange(0.45, 0.75, 0.01):
        preds = (prob_v >= t).astype(int)
        f1    = f1_score(y_v, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1; best_thresh = t
    best_thresh = max(best_thresh, 0.55)
    print(f"\nOOF threshold: {best_thresh:.2f}  (F1={best_f1:.3f})")

    # Feature importance
    fi = pd.Series(model.get_feature_importance(),
                   index=X.columns).sort_values(ascending=False)
    print("\nTop 15 CatBoost feature importances:")
    print(fi.head(15).to_string())

    # ── Save ──────────────────────────────────────────────────────────
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports', exist_ok=True)

    model.save_model('models/catboost_model.cbm')
    with open('models/catboost_features.json', 'w') as f:
        json.dump(X.columns.tolist(), f)
    with open('models/catboost_threshold.json', 'w') as f:
        json.dump({'threshold': best_thresh, 'cat_features': cat_cols,
                   'cv_auc': round(cv_auc, 4)}, f)

    # OOF probs
    oof_df = pd.DataFrame({'catboost_oof_prob': oof_prob}, index=df.index)
    oof_df['label'] = y.values
    oof_df.to_csv('models/catboost_oof_probs.csv')

    summary = {
        'cv_auc':        round(float(cv_auc), 4),
        'threshold':     round(best_thresh, 2),
        'n_samples':     int(len(X)),
        'features':      X.columns.tolist(),
        'cat_features':  cat_cols,
        'top_features':  fi.head(10).index.tolist(),
    }
    with open('reports/catboost_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s  CV AUC: {cv_auc:.4f}")
    print("Saved: models/catboost_model.cbm  models/catboost_oof_probs.csv")
    return model


if __name__ == '__main__':
    run()
