"""
retrain.py — Automated Weekly Retrain Pipeline
Called by cron every Sunday at 2am UTC.

Runs: labeller → xgboost → lightgbm → catboost → ensemble → meta → validator
Skips feature_engineer.py (slow, only needed when raw data changes)
Sends alert if validator fails.
"""

import subprocess
import sys
import json
import os
import datetime
import smtplib
from email.mime.text import MIMEText
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────
PYTHON      = sys.executable
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR     = Path(PROJECT_DIR) / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Optional email alert — fill in to get notified on retrain failure
EMAIL_FROM    = ""   # e.g. "bot@gmail.com"
EMAIL_TO      = ""   # e.g. "you@gmail.com"
EMAIL_PASS    = ""   # gmail app password
SEND_EMAIL    = EMAIL_FROM != ""

# Retrain sequence — skips feature_engineer (run manually when data changes)
PIPELINE = [
    "labeller.py",
    "train_xgboost.py",
    "train_lightgbm.py",
    "train_catboost.py",
    "train_ensemble.py",
    "train_meta_label.py",
    "validator.py",
]


def send_alert(subject, body):
    if not SEND_EMAIL:
        return
    try:
        msg = MIMEText(body)
        msg['Subject'] = subject
        msg['From']    = EMAIL_FROM
        msg['To']      = EMAIL_TO
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as s:
            s.login(EMAIL_FROM, EMAIL_PASS)
            s.send_message(msg)
        print(f"  Email sent: {subject}")
    except Exception as e:
        print(f"  Email failed: {e}")


def run_step(script):
    log_path = LOG_DIR / f"{script.replace('.py','')}.log"
    print(f"  Running {script}...")
    start = datetime.datetime.now()

    result = subprocess.run(
        [PYTHON, script],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        timeout=7200,   # 2 hour max per step
    )

    elapsed = (datetime.datetime.now() - start).seconds
    with open(log_path, 'w') as f:
        f.write(result.stdout)
        f.write(result.stderr)

    if result.returncode != 0:
        print(f"  FAILED ({elapsed}s): {script}")
        print(f"  Last lines: {result.stderr[-500:]}")
        return False, elapsed

    print(f"  OK ({elapsed}s): {script}")
    return True, elapsed


def check_validator_passed():
    """Check if validator wrote PASS to its summary."""
    report = Path(PROJECT_DIR) / "reports" / "walk_forward_results.csv"
    if not report.exists():
        return False, 0.0
    import pandas as pd
    df = pd.read_csv(report)
    if 'auc' in df.columns:
        avg_auc = df['auc'].mean()
        return avg_auc >= 0.70, avg_auc
    return False, 0.0


def run_retrain():
    now = datetime.datetime.now(datetime.timezone.utc)
    print(f"\nWeekly Retrain — {now.strftime('%Y-%m-%d %H:%M UTC')}")
    print("=" * 55)

    results = {}
    failed  = []

    for script in PIPELINE:
        ok, elapsed = run_step(script)
        results[script] = {'ok': ok, 'seconds': elapsed}
        if not ok:
            failed.append(script)
            break   # stop pipeline on failure

    passed, auc = check_validator_passed()

    print(f"\nResults:")
    for script, r in results.items():
        status = "✓" if r['ok'] else "✗"
        print(f"  {status} {script:<30} ({r['seconds']}s)")

    if failed:
        body = f"Retrain FAILED at: {failed[0]}\n\nCheck: {LOG_DIR}/{failed[0]}"
        print(f"\nRETRAIN FAILED: {failed[0]}")
        send_alert("⚠ Futures Model Retrain FAILED", body)
        sys.exit(1)

    if not passed:
        body = f"Retrain completed but validator AUC {auc:.3f} < 0.70 threshold.\nCheck reports/walk_forward_results.csv"
        print(f"\nWARNING: Validator AUC {auc:.3f} below threshold")
        send_alert("⚠ Futures Model AUC Below Threshold", body)
    else:
        body = f"Weekly retrain completed successfully.\nValidator AUC: {auc:.3f}\nAll {len(PIPELINE)} steps passed."
        print(f"\nRetrain complete. AUC: {auc:.3f} PASS")
        send_alert("✓ Futures Model Retrain OK", body)

    # Save retrain summary
    summary = {
        "timestamp":  now.isoformat(),
        "auc":        round(auc, 4),
        "passed":     passed,
        "steps":      results,
    }
    with open(Path(PROJECT_DIR) / "reports" / "last_retrain.json", 'w') as f:
        json.dump(summary, f, indent=2)

    return passed


if __name__ == "__main__":
    success = run_retrain()
    sys.exit(0 if success else 1)
