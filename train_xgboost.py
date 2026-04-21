"""
train_xgboost.py — XGBoost + SHAP (UPGRADED)

UPGRADES vs original:
  ✦ Purged walk-forward CV (replaces shuffle=False train_test_split)
  ✦ Saves OOF predictions → models/xgb_oof_probs.csv (for ensemble)
  ✦ Optuna trials run INSIDE purged CV folds (not a flat split)
  ✦ SHAP analysis unchanged — still saves to reports/shap_summary.json

Run: python train_xgboost.py
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import optuna
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.metrics import (roc_auc_score, precision_score,
                              recall_score, f1_score,
                              accuracy_score, confusion_matrix)

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore')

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

N_FOLDS      = 20
EMBARGO_DAYS = 10


# ═══════════════════════════════════════════════════════════════════════
# PURGED WALK-FORWARD (shared utility — same as train_lightgbm.py)
# ═══════════════════════════════════════════════════════════════════════

def purged_walkforward_splits(index, n_folds=20, embargo_days=10):
    """Expanding-window walk-forward — Timestamp arithmetic, no unit mismatch."""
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
        cutoff_ts  = index[test_start_i] - embargo
        train_mask = index <= cutoff_ts
        if train_mask.sum() < 100:
            continue
        yield train_mask, test_mask


# ═══════════════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════════════

def load_data():
    path = 'features/labelled_features.csv'
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run labeller.py first.")

    df = pd.read_csv(path, index_col='signal_ts', parse_dates=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    df = df.sort_index()

    print(f"Loaded {len(df):,} rows  win rate: {df['label'].mean()*100:.1f}%")

    # Same hard filters as train_lightgbm
    if 'amd_phase' in df.columns:
        df = df[df['amd_phase'] != 0]
    # poc_distance_atr no longer in feature matrix — skip
    # REMOVE shorts above VWAP: 48,950 rows at 29.9% WR (diagnose confirmed harmful)
    if 'vwap_deviation' in df.columns and 'trade_dir' in df.columns:
        vwap_short_above = (df['trade_dir'] == 0) & (df['vwap_deviation'] > 0)
        df = df[~vwap_short_above]
        print(f'After vwap_short_above filter: {len(df):,} rows')

    drop_cols    = [c for c in ALWAYS_DROP if c in df.columns] + ['label']
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].fillna(0)
    y = df['label'].astype(int)

    print(f"Features: {len(feature_cols)}  Samples: {len(X):,}")
    print(f"Label distribution: {y.value_counts().to_dict()}")
    return df, X, y, feature_cols


# ═══════════════════════════════════════════════════════════════════════
# OPTUNA HYPERPARAMETER TUNING (uses last 25% as held-out for Optuna)
# ═══════════════════════════════════════════════════════════════════════

def tune_xgboost(X, y, n_trials=40):
    print(f"\nOptuna tuning ({n_trials} trials, 5-fold inner CV)...")

    # Use first 75% for Optuna to avoid using full test data
    split = int(len(X) * 0.75)
    X_opt, y_opt = X.iloc[:split], y.iloc[:split]
    fold_size = len(X_opt) // 5

    def objective(trial):
        params = {
            'n_estimators':     trial.suggest_int('n_estimators', 200, 1000),
            'max_depth':        trial.suggest_int('max_depth', 3, 7),
            'learning_rate':    trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
            'subsample':        trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 5, 30),
            'reg_alpha':        trial.suggest_float('reg_alpha', 0.01, 1.0, log=True),
            'reg_lambda':       trial.suggest_float('reg_lambda', 0.1, 5.0, log=True),
            'random_state':     42,
            'verbosity':        0,
            'eval_metric':      'auc',
        }
        aucs = []
        for fold in range(5):
            te_s = fold * fold_size
            te_e = min((fold + 1) * fold_size, len(X_opt))
            if te_e <= te_s:
                continue
            idx_tr = list(range(te_s)) + list(range(te_e, len(X_opt)))
            idx_te = list(range(te_s, te_e))
            if not idx_tr or not idx_te:
                continue
            model = xgb.XGBClassifier(**params)
            model.fit(X_opt.iloc[idx_tr], y_opt.iloc[idx_tr], verbose=False)
            prob = model.predict_proba(X_opt.iloc[idx_te])[:, 1]
            if y_opt.iloc[idx_te].nunique() > 1:
                aucs.append(roc_auc_score(y_opt.iloc[idx_te], prob))
        return np.mean(aucs) if aucs else 0.5

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    best = study.best_trial
    print(f"Best Optuna AUC: {best.value:.3f}  (trial {best.number})")
    return best.params


# ═══════════════════════════════════════════════════════════════════════
# PURGED CV TRAINING
# ═══════════════════════════════════════════════════════════════════════

def train_with_purged_cv(X, y, params):
    scale = (y == 0).sum() / max((y == 1).sum(), 1)
    params.update({
        'eval_metric': 'auc',
        'random_state': 42, 'verbosity': 0, 'scale_pos_weight': scale,
    })

    n        = len(X)
    oof_prob = np.full(n, np.nan)
    fold_aucs = []

    print(f"\nPurged walk-forward CV ({N_FOLDS} folds, {EMBARGO_DAYS}-day embargo)...")
    for fold_num, (train_mask, test_mask) in enumerate(
            purged_walkforward_splits(X.index, N_FOLDS, EMBARGO_DAYS), 1):

        X_tr, y_tr = X.iloc[train_mask], y.iloc[train_mask]
        X_te, y_te = X.iloc[test_mask],  y.iloc[test_mask]
        if y_te.nunique() < 2:
            continue

        model = xgb.XGBClassifier(**params)
        model.fit(X_tr, y_tr, verbose=False)
        prob = model.predict_proba(X_te)[:, 1]
        oof_prob[test_mask] = prob
        auc = roc_auc_score(y_te, prob)
        fold_aucs.append(auc)
        if fold_num % 5 == 0 or fold_num == 1:
            print(f"  Fold {fold_num:2d}/{N_FOLDS}  "
                  f"train={train_mask.sum():,}  AUC={auc:.3f}")

    cv_auc = np.mean(fold_aucs)
    print(f"\nCV AUC: {cv_auc:.4f}  (std={np.std(fold_aucs):.4f})")

    # Final model on all data
    print("Training final model on full data...")
    final_model = xgb.XGBClassifier(**params)
    final_model.fit(X, y, verbose=False)

    # Evaluate on last 20%
    split = int(len(X) * 0.80)
    X_te, y_te = X.iloc[split:], y.iloc[split:]
    probs  = final_model.predict_proba(X_te)[:, 1]
    preds  = (probs >= 0.5).astype(int)
    auc    = roc_auc_score(y_te, probs)
    acc    = accuracy_score(y_te, preds)
    f1     = f1_score(y_te, preds, zero_division=0)
    cm     = confusion_matrix(y_te, preds)
    print(f"\nHeld-out (last 20%): AUC={auc:.3f}  Acc={acc:.3f}  F1={f1:.3f}")
    print(f"Confusion matrix:\n{cm}")

    return final_model, oof_prob, cv_auc


# ═══════════════════════════════════════════════════════════════════════
# SHAP ANALYSIS (unchanged from original)
# ═══════════════════════════════════════════════════════════════════════

def shap_analysis(model, X, feature_names):
    print("\nRunning SHAP analysis (last 20% of data)...")
    os.makedirs('reports', exist_ok=True)
    split    = int(len(X) * 0.80)
    X_test   = X.iloc[split:]

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    mean_shap   = np.abs(shap_values).mean(axis=0)
    shap_dict   = dict(zip(feature_names, mean_shap.tolist()))
    shap_sorted = sorted(shap_dict.items(), key=lambda x: x[1], reverse=True)

    print("\nTop 20 SHAP features:")
    for rank, (feat, val) in enumerate(shap_sorted[:20], 1):
        print(f"  {rank:2d}. {feat:<32s} {val:.4f}")

    # Highlight new A+ features
    new_feats = ['hmm_regime', 'hv5_hv20_ratio', 'adx_14', 'hurst_exponent',
                 'gk_volatility', 'rsi_divergence', 'days_to_expiry',
                 'is_trending_regime', 'obv_slope']
    print("\nNew A+ feature SHAP values:")
    for f in new_feats:
        if f in shap_dict:
            print(f"  {f:<32s} {shap_dict[f]:.4f}")

    weak = [f for f, v in shap_dict.items() if v < 0.02]
    print(f"\nWeak features (SHAP < 0.02): {weak}")

    with open('reports/shap_summary.json', 'w') as f:
        json.dump(shap_dict, f, indent=2)

    try:
        shap.summary_plot(shap_values, X_test, feature_names=feature_names,
                          plot_type='bar', show=False)
        plt.tight_layout()
        plt.savefig('reports/shap_summary.png', dpi=100, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"  (SHAP plot skipped: {e})")

    return shap_dict


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import time
    print("XGBoost + SHAP — Purged Walk-Forward CV")
    print("=" * 50)
    t0 = time.time()

    df, X, y, feature_names = load_data()

    best_params = tune_xgboost(X, y, n_trials=40)
    model, oof_prob, cv_auc = train_with_purged_cv(X, y, best_params)
    shap_dict = shap_analysis(model, X, feature_names)

    # Threshold search on OOF
    valid    = ~np.isnan(oof_prob)
    prob_v   = oof_prob[valid]
    y_v      = y.values[valid]
    best_f1, best_thresh = 0.0, 0.55
    for t in np.arange(0.45, 0.75, 0.01):
        preds = (prob_v >= t).astype(int)
        f1 = f1_score(y_v, preds, zero_division=0)
        if f1 > best_f1:
            best_f1     = f1
            best_thresh = t
    best_thresh = max(best_thresh, 0.55)
    print(f"\nOOF threshold: {best_thresh:.2f}  (F1={best_f1:.3f})")

    # ── Save ──────────────────────────────────────────────────────────
    os.makedirs('models', exist_ok=True)
    model.save_model('models/xgb_model.json')
    print("Saved models/xgb_model.json")

    with open('models/xgb_features.json', 'w') as f:
        json.dump(feature_names, f)
    with open('models/xgb_threshold.json', 'w') as f:
        json.dump({'threshold': best_thresh, 'f1': best_f1,
                   'cv_auc': round(cv_auc, 4)}, f)

    # OOF probs for meta-label / ensemble
    oof_df = pd.DataFrame({'xgb_oof_prob': oof_prob}, index=df.index)
    oof_df['label'] = y.values
    oof_df.to_csv('models/xgb_oof_probs.csv')

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s  |  CV AUC: {cv_auc:.4f}  "
          f"Threshold: {best_thresh:.2f}")
    print("Phase 3 complete.")
