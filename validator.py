"""
validator.py — PHASE 7: Walk-Forward Validation & Model Monitoring (UPGRADED)

Tests the model on time periods it has never seen.
Monitors live prediction accuracy and triggers retraining when needed.

UPGRADES (all existing logic preserved):
  NEW 1 — Proper purged walk-forward with embargo (same as training).
           The old version had no embargo gap — now correctly mirrors the
           training pipeline's WF setup to prevent leakage in validation too.

  NEW 2 — Per-regime AUC breakdown (hmm_regime column if present).
           Tells you exactly which market state the model struggles in.

  NEW 3 — Additional metrics per window:
           Precision (expected win rate), Brier score (calibration quality),
           estimated strategy Sharpe Ratio using triple barrier return proxy.

  NEW 4 — Retrain pipeline updated to include train_catboost.py and
           train_meta_label.py/train_ensemble.py if they exist.

  EXISTING — All monitoring, health check, retrain trigger, CSV output preserved.

Run:
    python validator.py

Outputs:
    reports/walk_forward_results.csv
    reports/live_monitor.csv
    logs/validator.log
"""

import os
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score,
                              precision_score, brier_score_loss)

os.makedirs("logs",     exist_ok=True)
os.makedirs("reports",  exist_ok=True)
os.makedirs("features", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(stream=sys.stdout),
        logging.FileHandler("logs/validator.log", mode="a", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

FEATURES_PATH   = "features/labelled_features.csv"
PRED_LOG_PATH   = "prediction_log.csv"
WF_RESULTS_PATH = "reports/walk_forward_results.csv"
MONITOR_PATH    = "reports/live_monitor.csv"
FEATURES_JSON   = "models/lgbm_features.json"
THRESHOLD_JSON  = "models/lgbm_threshold.json"

# Walk-forward config — must match training pipeline
N_FOLDS      = 5
EMBARGO_BARS = 10
MIN_TRAIN    = 500

_DROP_COLS = [
    "signal_ts", "pair", "open", "high", "low", "close",
    "sl_price", "tp_price", "trade_dir", "label",
    # OTE price levels (leakage risk)
    "ote_sl_price", "ote_tp_price",
    # OTE noise (SHAP < 0.02 — keep ote_in_zone, ote_fib_pos, ote_retrace_depth)
    "ote_direction", "ote_leg_atr", "ote_quality", "ote_mtf_conflict",
    "ote_sweep_depth_atr", "ote_confluence_score", "ote_setup_A", "ote_setup_Ap",
    # Triple barrier diagnostics
    "tb_rr_achieved", "tb_timeout",
    "barrier_hit", "bars_to_exit", "label_3class",
    "skipped", "label_source",
]


# ════════════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════════════

def _load_labelled_data() -> tuple:
    if not Path(FEATURES_PATH).exists():
        raise FileNotFoundError(f"{FEATURES_PATH} not found. Run labeller.py first.")

    df = pd.read_csv(FEATURES_PATH)

    # Remove skipped rows
    if "skipped" in df.columns:
        df = df[df["skipped"] != True].copy()

    ts_col = next((c for c in ["signal_ts", "timestamp"] if c in df.columns), None)
    if ts_col:
        df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
        df = df.sort_values(ts_col).reset_index(drop=True)

    if "label" not in df.columns:
        raise ValueError("labelled_features.csv is missing 'label' column.")

    y = df["label"].astype(int)

    drop = [c for c in _DROP_COLS if c in df.columns]
    X    = df.drop(columns=drop)

    if Path(FEATURES_JSON).exists():
        with open(FEATURES_JSON) as f:
            kept = json.load(f)
        available = [c for c in kept if c in X.columns]
        X = X[available]
        log.info(f"Using {len(available)} trained features from lgbm_features.json")
    else:
        log.warning("lgbm_features.json not found — using all numeric columns.")
        X = X.select_dtypes(include=[np.number])

    return X, y, list(X.columns), df


def _train_lgbm(X_train: pd.DataFrame, y_train: pd.Series) -> LGBMClassifier:
    model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        min_child_samples=10,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    return model


def _safe_auc(y_true, y_prob) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return 0.5
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return 0.5


# NEW: Purged Walk-Forward CV (same as training pipeline)
def _purged_wf_splits(n: int):
    fold_size = n // (N_FOLDS + 1)
    for i in range(N_FOLDS):
        test_start = fold_size * (i + 1)
        test_end   = min(test_start + fold_size, n)
        train_end  = test_start - EMBARGO_BARS
        if train_end < MIN_TRAIN:
            continue
        yield np.arange(0, train_end), np.arange(test_start, test_end)


# ════════════════════════════════════════════════════════════════════
#  COMPONENT 1: walk_forward_validate (UPGRADED)
# ════════════════════════════════════════════════════════════════════

def walk_forward_validate(n_windows: int = N_FOLDS) -> list:
    """
    UPGRADED: Purged walk-forward with embargo gap.
    Old version had no embargo — leaking forward bar labels into training.

    Per-window metrics: AUC, Precision, Brier Score, estimated Sharpe.
    Regime breakdown per window if hmm_regime exists.

    Saves results to reports/walk_forward_results.csv.
    Returns list of AUC scores.
    """
    log.info("=" * 60)
    log.info("  WALK-FORWARD VALIDATION (Purged + Embargo)")
    log.info("=" * 60)

    X, y, feature_names, df_full = _load_labelled_data()
    n = len(X)

    if n < MIN_TRAIN:
        log.error(f"Only {n} rows — need at least {MIN_TRAIN} for walk-forward.")
        return []

    log.info(f"Dataset: {n:,} rows, {len(feature_names)} features, "
             f"embargo={EMBARGO_BARS} bars")

    results    = []
    auc_scores = []
    X_arr = X.values
    y_arr = y.values

    for fold_i, (train_idx, test_idx) in enumerate(_purged_wf_splits(n), start=1):
        X_train = pd.DataFrame(X_arr[train_idx], columns=feature_names)
        y_train = pd.Series(y_arr[train_idx])
        X_test  = pd.DataFrame(X_arr[test_idx],  columns=feature_names)
        y_test  = pd.Series(y_arr[test_idx])

        if len(X_test) < 5 or len(y_test.unique()) < 2:
            log.warning(f"Fold {fold_i}: not enough test diversity — skipping.")
            auc_scores.append(0.5)
            continue

        model  = _train_lgbm(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.55).astype(int)

        auc      = _safe_auc(y_test.values, y_prob)
        acc      = float(accuracy_score(y_test, y_pred))
        prec     = float(precision_score(y_test, y_pred, zero_division=0))
        brier    = float(brier_score_loss(y_test, y_prob))
        win_rate = float(y_test.mean())

        # Estimated strategy Sharpe: use label * (2*label-1) as proxy return
        # (win = +RR, loss = -1)
        fired_mask = y_pred == 1
        if fired_mask.sum() > 5:
            returns = np.where(y_test.values[fired_mask] == 1, 1.5, -1.0)
            sharpe  = (returns.mean() / (returns.std() + 1e-8)) * np.sqrt(252 / 6)
        else:
            sharpe = 0.0

        auc_scores.append(auc)
        log.info(
            f"  Fold {fold_i}: "
            f"Train={len(train_idx):,}  Test={len(test_idx):,}  "
            f"AUC={auc:.4f}  Prec={prec:.4f}  "
            f"Brier={brier:.4f}  Sharpe={sharpe:.2f}  "
            f"WR={win_rate:.1%}"
        )

        row = {
            "fold":        fold_i,
            "train_rows":  len(train_idx),
            "test_rows":   len(test_idx),
            "auc":         round(auc, 4),
            "accuracy":    round(acc, 4),
            "precision":   round(prec, 4),
            "brier":       round(brier, 4),
            "sharpe":      round(sharpe, 2),
            "win_rate":    round(win_rate, 4),
            "timestamp":   datetime.now(timezone.utc).isoformat(),
        }

        # NEW: regime breakdown
        if "hmm_regime" in df_full.columns:
            regime_arr = df_full["hmm_regime"].values[test_idx]
            for regime in np.unique(regime_arr):
                mask = (regime_arr == regime)
                if mask.sum() > 10 and len(np.unique(y_test.values[mask])) > 1:
                    r_auc = _safe_auc(y_test.values[mask], y_prob[mask])
                    row[f"auc_regime_{int(regime)}"] = round(r_auc, 4)
                    log.info(f"    Regime {int(regime)}: n={mask.sum():,}  AUC={r_auc:.4f}")

        results.append(row)

    df_res = pd.DataFrame(results)
    df_res.to_csv(WF_RESULTS_PATH, index=False)
    log.info(f"\nWalk-forward results → {WF_RESULTS_PATH}")

    if auc_scores:
        log.info(f"Mean AUC: {np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}")

    return auc_scores


# ════════════════════════════════════════════════════════════════════
#  COMPONENT 2: check_model_health (unchanged logic, extended output)
# ════════════════════════════════════════════════════════════════════

def check_model_health(auc_scores: list, min_auc: float = 0.55) -> dict:
    if not auc_scores:
        log.warning("No AUC scores to evaluate.")
        return {"pass": False, "min_auc_seen": 0.0, "avg_auc": 0.0}

    valid_scores = [s for s in auc_scores if s > 0]
    if not valid_scores:
        return {"pass": False, "min_auc_seen": 0.0, "avg_auc": 0.0}

    min_auc_seen = float(min(valid_scores))
    avg_auc      = float(np.mean(valid_scores))
    passed       = all(s >= min_auc for s in valid_scores)

    log.info(f"Model health: min_auc={min_auc_seen:.4f}  avg_auc={avg_auc:.4f}  "
             f"threshold={min_auc}  => {'PASS' if passed else 'FAIL'}")

    if not passed:
        log.warning("  !! HEALTH FAIL: One or more WF windows below AUC threshold.")
        log.warning("  Check for regime change or data quality issues.")

    return {
        "pass":         passed,
        "min_auc_seen": round(min_auc_seen, 4),
        "avg_auc":      round(avg_auc, 4),
    }


# ════════════════════════════════════════════════════════════════════
#  COMPONENT 3: monitor_live_predictions (unchanged)
# ════════════════════════════════════════════════════════════════════

def monitor_live_predictions(log_csv: str = PRED_LOG_PATH) -> dict:
    log.info("-- LIVE PREDICTION MONITOR --")

    if not Path(log_csv).exists():
        log.warning(f"  {log_csv} not found — no live predictions logged yet.")
        return {"live_accuracy": None, "total_fired": 0,
                "correct": 0, "retrain_needed": False}

    df = pd.read_csv(log_csv)
    if "signal_fired" not in df.columns:
        log.warning("  prediction_log.csv missing 'signal_fired' column.")
        return {"live_accuracy": None, "total_fired": 0,
                "correct": 0, "retrain_needed": False}

    fired = df[df["signal_fired"].astype(str).str.lower().isin(["true", "1", "yes"])]
    fired = fired[fired["entry_price"].notna() & (fired["entry_price"].astype(float) != 0)]

    total_fired = len(fired)
    log.info(f"  Total signals fired: {total_fired}")

    if total_fired == 0:
        pd.DataFrame(columns=["timestamp", "pair", "direction", "win_prob",
                               "adjusted_prob", "entry_price", "outcome"]
                     ).to_csv(MONITOR_PATH, index=False)
        return {"live_accuracy": None, "total_fired": 0,
                "correct": 0, "retrain_needed": False}

    eval_window = fired.tail(20).copy()

    correct_list = []
    for _, row in eval_window.iterrows():
        try:
            direction  = str(row.get("direction", "")).lower()
            htf_bias   = float(row.get("htf_bias", 0))
            adj_prob   = float(row.get("adjusted_prob", 0.5))
            threshold  = float(row.get("threshold", 0.55))
            direction_match      = (
                (direction == "long"  and htf_bias >= 0) or
                (direction == "short" and htf_bias <= 0)
            )
            prob_above_threshold = adj_prob >= threshold
            correct_list.append(int(direction_match and prob_above_threshold))
        except Exception:
            correct_list.append(0)

    correct  = sum(correct_list)
    accuracy = correct / len(eval_window) if len(eval_window) > 0 else 0.0
    retrain_needed = (len(eval_window) >= 20) and (accuracy < 0.50)

    log.info(f"  Correct: {correct}/{len(eval_window)}  Live accuracy: {accuracy:.1%}")
    if retrain_needed:
        log.warning("  !! RETRAIN ALERT: Live accuracy < 50% over last 20 signals.")
    else:
        log.info("  Live accuracy is acceptable.")

    eval_window["correct"] = correct_list
    eval_window["outcome"] = eval_window["correct"].map({1: "correct", 0: "incorrect"})
    eval_window.to_csv(MONITOR_PATH, index=False)
    log.info(f"  Live monitor → {MONITOR_PATH}")

    return {
        "live_accuracy":  round(accuracy, 4),
        "total_fired":    total_fired,
        "correct":        correct,
        "retrain_needed": retrain_needed,
    }


# ════════════════════════════════════════════════════════════════════
#  COMPONENT 4: retrain_trigger (UPGRADED pipeline)
# ════════════════════════════════════════════════════════════════════

def retrain_trigger(health: dict, monitor: dict) -> bool:
    should_retrain = (
        not health.get("pass", True) or
        monitor.get("retrain_needed", False)
    )

    if not should_retrain:
        log.info("-- No retraining needed. Model is healthy. --")
        return False

    log.warning("=" * 60)
    log.warning("  RETRAIN TRIGGERED")
    log.warning("=" * 60)

    # UPGRADED: full pipeline including new models
    # Optional scripts only run if they exist
    required_pipeline = [
        "feature_engineer.py",
        "labeller.py",
        "train_xgboost.py",
        "train_lightgbm.py",
        "train_catboost.py",
    ]
    optional_pipeline = [
        "train_meta_label.py",
        "train_ensemble.py",
    ]

    for script in required_pipeline + optional_pipeline:
        if not Path(script).exists():
            if script in optional_pipeline:
                log.info(f"  Optional {script} not found — skipping.")
                continue
            log.error(f"  Cannot retrain: {script} not found.")
            return False

        log.info(f"  Running {script}...")
        result = subprocess.run(
            [sys.executable, script],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            log.error(f"  {script} FAILED:\n{result.stderr[-500:]}")
            return False
        for line in result.stdout.strip().splitlines()[-5:]:
            log.info(f"    {line}")

    new_threshold = "unknown"
    if Path(THRESHOLD_JSON).exists():
        with open(THRESHOLD_JSON) as f:
            new_threshold = json.load(f)
    log.info(f"  Retrain complete. New threshold: {new_threshold}")
    return True


# ════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 60)
    log.info("  ICT-ML Validator — Phase 7 (Upgraded)")
    log.info("=" * 60)

    auc_scores = walk_forward_validate(n_windows=N_FOLDS)
    health     = check_model_health(auc_scores, min_auc=0.55)
    monitor    = monitor_live_predictions(log_csv=PRED_LOG_PATH)
    retrained  = retrain_trigger(health, monitor)

    print()
    log.info("-- VALIDATION SUMMARY --")
    log.info(f"  Walk-forward AUC scores : {[round(s, 3) for s in auc_scores]}")
    log.info(f"  Model health            : {'PASS' if health['pass'] else 'FAIL'}")
    log.info(f"  Min AUC across folds    : {health.get('min_auc_seen', 'N/A')}")
    log.info(f"  Avg AUC                 : {health.get('avg_auc', 'N/A')}")

    if monitor.get("live_accuracy") is not None:
        log.info(f"  Live accuracy           : {monitor['live_accuracy']:.1%}  "
                 f"({monitor['correct']}/{monitor['total_fired']} signals)")
    else:
        log.info("  Live accuracy           : not yet available")

    log.info(f"  Retrain triggered       : {'Yes' if retrained else 'No'}")
    log.info("--------------------------------------------------------")

    print()
    if health["pass"] and not monitor.get("retrain_needed"):
        print("PASS — Model is robust. Cleared for live trading.")
        print("  Set AUTO_TRADE = True in ib_live_trader.py after 2+ weeks paper.")
    else:
        print("WARNING — Model needs attention. Review logs before going live.")

    print(f"\nReports saved to:")
    print(f"  {WF_RESULTS_PATH}")
    print(f"  {MONITOR_PATH}")


if __name__ == "__main__":
    main()
