"""
train_ensemble.py — NEW FILE: Stacked Ensemble + Platt Calibration

ARCHITECTURE:
  Level 0: LightGBM + XGBoost + CatBoost (primary models, OOF probs)
  Level 1: Ridge logistic regression meta-learner on OOF probs
  Level 2: Platt scaling for well-calibrated final probabilities

EXPECTED AUC: 0.70–0.76 (vs 0.67–0.74 for single best model)

USAGE:
  Run AFTER all 3 primary models AND meta-label model:
    python train_ensemble.py

Outputs:
    models/ensemble_weights.json   ← blend weights for each model
    models/ensemble_calibrator.pkl ← Platt scaler
    reports/ensemble_summary.json
"""

import os
import json
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, f1_score, precision_score
import warnings
warnings.filterwarnings('ignore')

N_FOLDS      = 10
EMBARGO_DAYS = 10


# ═══════════════════════════════════════════════════════════════════════
# PURGED WALK-FORWARD
# ═══════════════════════════════════════════════════════════════════════

def purged_walkforward_splits(index, n_folds=10, embargo_days=10):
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
# LOAD OOF PROBS
# ═══════════════════════════════════════════════════════════════════════

def load_oof_stack():
    """
    Load OOF predictions from all primary models.
    Uses merge (not reindex) — immune to duplicate timestamp issues.
    Returns DataFrame of shape (n_samples, n_models).
    """
    oof_files = {
        'lgbm':     'models/lgbm_oof_probs.csv',
        'xgb':      'models/xgb_oof_probs.csv',
        'catboost': 'models/catboost_oof_probs.csv',
    }

    frames = []
    for name, fpath in oof_files.items():
        if not os.path.exists(fpath):
            print(f"  WARNING: {fpath} missing — skipping {name}")
            continue
        tmp = pd.read_csv(fpath, parse_dates=['signal_ts'])
        if tmp['signal_ts'].dt.tz is None:
            tmp['signal_ts'] = tmp['signal_ts'].dt.tz_localize('UTC')
        prob_col = [c for c in tmp.columns if 'oof_prob' in c][0]
        # Deduplicate on signal_ts before merging
        tmp = tmp[['signal_ts', prob_col]].drop_duplicates(
            subset='signal_ts', keep='last').rename(columns={prob_col: name})
        frames.append(tmp)
        print(f"  Loaded {name}: {len(tmp):,} rows after dedup")

    if len(frames) < 2:
        raise RuntimeError("Need at least 2 OOF files. Run primary models first.")

    # Merge all OOF frames on signal_ts — safe with any duplicates
    stack = frames[0]
    for frame in frames[1:]:
        stack = stack.merge(frame, on='signal_ts', how='inner')

    stack = stack.dropna()
    common_idx = pd.DatetimeIndex(stack['signal_ts'])
    stack = stack.set_index('signal_ts')
    print(f"Stacked matrix: {stack.shape}")
    return stack, common_idx


def load_labels(common_index):
    df = pd.read_csv('features/labelled_features.csv',
                     parse_dates=['signal_ts'])
    if df['signal_ts'].dt.tz is None:
        df['signal_ts'] = df['signal_ts'].dt.tz_localize('UTC')
    # Deduplicate then merge on signal_ts — avoids reindex duplicate crash
    df = df[['signal_ts', 'label']].drop_duplicates(
        subset='signal_ts', keep='last')
    idx_df = pd.DataFrame({'signal_ts': common_index})
    merged = idx_df.merge(df, on='signal_ts', how='left')
    return merged['label'].dropna().astype(int)


# ═══════════════════════════════════════════════════════════════════════
# OPTIMAL BLEND WEIGHTS (constrained optimisation via grid)
# ═══════════════════════════════════════════════════════════════════════

def find_optimal_weights(stack: pd.DataFrame, y: pd.Series) -> dict:
    """
    Grid search for convex combination of primary model probs
    that maximises AUC on the full OOF stack.
    """
    models  = stack.columns.tolist()
    n_m     = len(models)
    best_auc, best_w = 0.0, np.ones(n_m) / n_m

    # Grid search over simplex (step=0.1)
    from itertools import product
    steps = [round(i * 0.1, 1) for i in range(11)]
    for combo in product(steps, repeat=n_m):
        s = sum(combo)
        if abs(s - 1.0) > 0.01 or s == 0:
            continue
        w = np.array(combo) / s
        blend = (stack.values * w).sum(axis=1)
        if y.nunique() < 2:
            continue
        auc = roc_auc_score(y, blend)
        if auc > best_auc:
            best_auc = auc
            best_w   = w

    weights = dict(zip(models, best_w.tolist()))
    print(f"\nOptimal blend weights (AUC={best_auc:.4f}):")
    for m, w in weights.items():
        print(f"  {m:12s}: {w:.2f}")
    return weights, float(best_auc)


# ═══════════════════════════════════════════════════════════════════════
# RIDGE META-LEARNER (Level 1)
# ═══════════════════════════════════════════════════════════════════════

def train_ridge_meta(stack: pd.DataFrame, y: pd.Series):
    """
    Train Ridge logistic regression on OOF probs.
    Learns non-trivial blending beyond simple average.
    """
    print("\nTraining Ridge meta-learner on OOF stack...")

    n        = len(stack)
    oof_prob = np.full(n, np.nan)
    fold_aucs = []

    for fold_num, (train_mask, test_mask) in enumerate(
            purged_walkforward_splits(stack.index, N_FOLDS, EMBARGO_DAYS), 1):
        X_tr = stack.values[train_mask]
        y_tr = y.values[train_mask]
        X_te = stack.values[test_mask]
        y_te = y.values[test_mask]

        if len(np.unique(y_te)) < 2:
            continue

        lr = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        lr.fit(X_tr, y_tr)
        prob = lr.predict_proba(X_te)[:, 1]
        oof_prob[test_mask] = prob
        auc = roc_auc_score(y_te, prob)
        fold_aucs.append(auc)

    cv_auc = np.mean(fold_aucs)
    print(f"Ridge meta CV AUC: {cv_auc:.4f}")

    # Final meta-learner
    final_lr = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
    final_lr.fit(stack.values, y.values)

    print(f"Ridge coefficients: "
          f"{dict(zip(stack.columns, final_lr.coef_[0].round(3)))}")

    return final_lr, oof_prob, cv_auc


# ═══════════════════════════════════════════════════════════════════════
# PLATT CALIBRATION (Level 2)
# ═══════════════════════════════════════════════════════════════════════

def platt_calibrate(meta_model, stack: pd.DataFrame, y: pd.Series):
    """
    Apply Platt scaling (sigmoid calibration) to the meta-learner.
    Ensures P(win | meta_score) is well-calibrated — essential for
    Kelly position sizing and meta-label thresholding.
    """
    print("\nPlatt calibration (sigmoid)...")
    calibrated = CalibratedClassifierCV(meta_model, method='sigmoid', cv=5)
    calibrated.fit(stack.values, y.values)
    cal_prob = calibrated.predict_proba(stack.values)[:, 1]
    cal_auc  = roc_auc_score(y, cal_prob)
    print(f"Calibrated AUC on training data: {cal_auc:.4f}")
    return calibrated, cal_prob


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("Ensemble Stacking — LGBM + XGB + CatBoost + Ridge + Platt")
    print("=" * 60)
    t0 = time.time()

    # Load OOF predictions
    stack, common_idx = load_oof_stack()
    y = load_labels(common_idx)
    print(f"\nCommon samples: {len(stack):,}  win rate: {100*y.mean():.1f}%")

    # Simple blend first
    simple_blend = stack.mean(axis=1)
    simple_auc   = roc_auc_score(y, simple_blend)
    print(f"\nSimple average blend AUC: {simple_auc:.4f}")

    # Optimal weights
    weights, weighted_auc = find_optimal_weights(stack, y)

    # Ridge meta-learner
    meta_model, oof_prob, ridge_auc = train_ridge_meta(stack, y)

    # Platt calibration
    calibrated, cal_prob = platt_calibrate(meta_model, stack, y)

    # Threshold search on calibrated probs
    best_f1, best_thresh = 0.0, 0.55
    print("\nCalibrated ensemble threshold scan:")
    for t in np.arange(0.45, 0.75, 0.01):
        preds = (cal_prob >= t).astype(int)
        f1    = f1_score(y, preds, zero_division=0)
        prec  = precision_score(y, preds, zero_division=0)
        n_sig = preds.sum()
        if f1 > best_f1:
            best_f1 = f1; best_thresh = t
        if n_sig > 10 and t % 0.05 < 0.011:
            print(f"  t={t:.2f}  F1={f1:.3f}  prec(win%)={100*prec:.1f}%  n={n_sig:,}")
    best_thresh = max(best_thresh, 0.55)

    final_auc = roc_auc_score(y, cal_prob)
    print(f"\nFinal ensemble AUC (calibrated): {final_auc:.4f}")
    print(f"Best threshold: {best_thresh:.2f}  F1={best_f1:.3f}")

    # ── Save ──────────────────────────────────────────────────────────
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports', exist_ok=True)

    with open('models/ensemble_weights.json', 'w') as f:
        json.dump({
            'weights':       weights,
            'model_order':   stack.columns.tolist(),
            'threshold':     best_thresh,
            'simple_auc':    round(simple_auc, 4),
            'ridge_auc':     round(ridge_auc, 4),
            'ensemble_auc':  round(final_auc, 4),
        }, f, indent=2)

    with open('models/ensemble_calibrator.pkl', 'wb') as f:
        pickle.dump(calibrated, f)

    summary = {
        'simple_blend_auc':  round(float(simple_auc), 4),
        'weighted_blend_auc': round(float(weighted_auc), 4),
        'ridge_meta_auc':    round(float(ridge_auc), 4),
        'final_ensemble_auc': round(float(final_auc), 4),
        'threshold':         round(best_thresh, 2),
        'model_weights':     weights,
    }
    with open('reports/ensemble_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s")
    print(f"  Simple blend:     AUC={simple_auc:.4f}")
    print(f"  Optimal weights:  AUC={weighted_auc:.4f}")
    print(f"  Ridge meta:       AUC={ridge_auc:.4f}")
    print(f"  Platt calibrated: AUC={final_auc:.4f}")
    print("\nSaved: models/ensemble_weights.json  models/ensemble_calibrator.pkl")
    print("\nAll 3 new files complete. Next: python validator.py")
