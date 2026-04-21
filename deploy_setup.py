"""
deploy_setup.py — Cloud Server Auto-Deployment Script
Run this ONCE on your fresh Ubuntu server to set everything up.

What this does:
  1. Installs all Python dependencies
  2. Sets up IB Gateway with IBC (auto-login, headless)
  3. Creates systemd services for:
       - ib_gateway.service     (IB Gateway, always running)
       - ib_live_trader.service (your trading bot, always running)
       - tv_webhook.service     (TradingView webhook receiver)
  4. Sets up daily cron job for model health check
  5. Configures log rotation

Run as: sudo python3 deploy_setup.py
"""

import os
import subprocess
import sys

# ── Config — CHANGE THESE ────────────────────────────────────────────
IB_USERNAME   = "your_ib_username"      # ← your IB paper account username
IB_PASSWORD   = "your_ib_password"      # ← your IB paper account password
IB_ACCOUNT    = "paper"                 # "paper" or "live"
PROJECT_DIR   = "/home/ubuntu/futures_model"  # where your code lives on server
PYTHON_PATH   = "/home/ubuntu/futures_model/.venv/bin/python"
WEBHOOK_SECRET = "change_this_abc123"   # same as in tv_webhook_receiver.py

def run(cmd, check=True):
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.stdout: print(f"    {result.stdout.strip()}")
    if result.stderr and check: print(f"    ERR: {result.stderr.strip()}")
    return result

def write_file(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(content)
    print(f"  Written: {path}")

# ── STEP 1: System packages ───────────────────────────────────────────
def install_system_deps():
    print("\n[1] Installing system packages...")
    run("apt-get update -qq")
    run("apt-get install -y python3-pip python3-venv xvfb x11vnc wget unzip curl git screen")
    run("apt-get install -y libxrender1 libxtst6 libxi6 libxrandr2")  # Java GUI deps
    print("  Done.")

# ── STEP 2: Java (required for IB Gateway) ───────────────────────────
def install_java():
    print("\n[2] Installing Java 11...")
    run("apt-get install -y openjdk-11-jre-headless")
    result = run("java -version", check=False)
    print("  Java installed.")

# ── STEP 3: IB Gateway + IBC ─────────────────────────────────────────
def install_ib_gateway():
    print("\n[3] Installing IB Gateway...")
    
    # Download IB Gateway installer
    run("wget -q https://download2.interactivebrokers.com/installers/ibgateway/stable-standalone/ibgateway-stable-standalone-linux-x64.sh "
        "-O /tmp/ibgateway.sh")
    run("chmod +x /tmp/ibgateway.sh")
    # Silent install
    run("/tmp/ibgateway.sh -q -dir /opt/ibgateway")
    
    # Download IBC (automated login controller)
    run("wget -q https://github.com/IbcAlpha/IBC/releases/download/3.18.0/IBCLinux-3.18.0.zip "
        "-O /tmp/ibc.zip")
    run("unzip -q /tmp/ibc.zip -d /opt/ibc")
    run("chmod +x /opt/ibc/*.sh")
    
    # Write IBC config
    ibc_config = f"""# IBC Configuration
IbLoginId={IB_USERNAME}
IbPassword={IB_PASSWORD}
TradingMode={'paper' if IB_ACCOUNT == 'paper' else 'live'}
AcceptNonBrokerageAccountWarning=yes
AutoLogoffTime=
AutoRestartTime=11:59
ReadOnlyLogin=no
MinimizeMainWindow=yes
ExistingSessionDetectedAction=primary
AcceptIncomingConnectionAction=accept
ShowAllTrades=no
ForceTwsApiPort=7497
"""
    write_file("/opt/ibc/config.ini", ibc_config)
    print("  IB Gateway + IBC installed.")

# ── STEP 4: Python environment ────────────────────────────────────────
def setup_python_env():
    print("\n[4] Setting up Python environment...")
    run(f"python3 -m venv {PROJECT_DIR}/.venv")
    pip = f"{PROJECT_DIR}/.venv/bin/pip"
    packages = [
        "pandas numpy lightgbm xgboost catboost shap optuna",
        "scikit-learn hmmlearn schedule ib_insync",
        "fastapi uvicorn matplotlib pyarrow",
    ]
    for pkg in packages:
        run(f"{pip} install -q {pkg}")
    print("  Python env ready.")

# ── STEP 5: Systemd services ──────────────────────────────────────────
def create_systemd_services():
    print("\n[5] Creating systemd services...")

    # IB Gateway service
    ib_gw_service = f"""[Unit]
Description=Interactive Brokers Gateway
After=network.target
StartLimitIntervalSec=60
StartLimitBurst=3

[Service]
Type=simple
User=ubuntu
Environment=DISPLAY=:1
ExecStartPre=/usr/bin/Xvfb :1 -screen 0 1024x768x24 &
ExecStart=/opt/ibc/gatewaystart.sh \\
    -g /opt/ibgateway \\
    -cs /opt/ibc/config.ini \\
    -ibc /opt/ibc
Restart=always
RestartSec=30
StandardOutput=append:/var/log/ib_gateway.log
StandardError=append:/var/log/ib_gateway.log

[Install]
WantedBy=multi-user.target
"""

    # Live trader service
    trader_service = f"""[Unit]
Description=ICT ML Futures Live Trader
After=network.target ib_gateway.service
Wants=ib_gateway.service
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=simple
User=ubuntu
WorkingDirectory={PROJECT_DIR}
ExecStartPre=/bin/sleep 60
ExecStart={PYTHON_PATH} ib_live_trader.py
Restart=on-failure
RestartSec=60
StandardOutput=append:/var/log/ib_trader.log
StandardError=append:/var/log/ib_trader.log

[Install]
WantedBy=multi-user.target
"""

    # TradingView webhook service
    webhook_service = f"""[Unit]
Description=TradingView Webhook Receiver
After=network.target
StartLimitIntervalSec=60
StartLimitBurst=3

[Service]
Type=simple
User=ubuntu
WorkingDirectory={PROJECT_DIR}
ExecStart={PYTHON_PATH} -m uvicorn tv_webhook_receiver:app --host 0.0.0.0 --port 8000
Restart=always
RestartSec=10
StandardOutput=append:/var/log/tv_webhook.log
StandardError=append:/var/log/tv_webhook.log

[Install]
WantedBy=multi-user.target
"""

    write_file("/etc/systemd/system/ib_gateway.service",   ib_gw_service)
    write_file("/etc/systemd/system/ib_trader.service",    trader_service)
    write_file("/etc/systemd/system/tv_webhook.service",   webhook_service)

    run("systemctl daemon-reload")
    run("systemctl enable ib_gateway ib_trader tv_webhook")
    print("  Services created and enabled.")

# ── STEP 6: Log rotation ──────────────────────────────────────────────
def setup_log_rotation():
    print("\n[6] Setting up log rotation...")
    logrotate_config = """/var/log/ib_*.log /var/log/tv_webhook.log {
    daily
    rotate 30
    compress
    missingok
    notifempty
    copytruncate
}
"""
    write_file("/etc/logrotate.d/ib_trader", logrotate_config)
    print("  Log rotation configured.")

# ── STEP 7: Weekly retraining cron ───────────────────────────────────
def setup_cron():
    print("\n[7] Setting up cron jobs...")
    cron_content = f"""# ICT ML Futures Model — Automated Schedule
# Validator runs daily at 6am UTC
0 6 * * * cd {PROJECT_DIR} && {PYTHON_PATH} validator.py >> /var/log/validator.log 2>&1

# Full retrain every Sunday at 2am UTC (after weekly data)
0 2 * * 0 cd {PROJECT_DIR} && {PYTHON_PATH} retrain.py >> /var/log/retrain.log 2>&1

# Webhook health check every 5 minutes
*/5 * * * * curl -sf http://localhost:8000/health > /dev/null || systemctl restart tv_webhook
"""
    write_file("/etc/cron.d/ib_trader", cron_content)
    run("chmod 644 /etc/cron.d/ib_trader")
    print("  Cron jobs configured.")

# ── STEP 8: Firewall ──────────────────────────────────────────────────
def setup_firewall():
    print("\n[8] Configuring firewall...")
    run("ufw allow 22/tcp")    # SSH
    run("ufw allow 8000/tcp")  # TradingView webhook
    run("ufw --force enable")
    print("  Firewall configured (SSH + webhook port open).")

if __name__ == "__main__":
    if os.geteuid() != 0:
        print("Run as root: sudo python3 deploy_setup.py")
        sys.exit(1)
    
    print("ICT ML Futures — Cloud Deployment Setup")
    print("=" * 50)
    install_system_deps()
    install_java()
    install_ib_gateway()
    setup_python_env()
    create_systemd_services()
    setup_log_rotation()
    setup_cron()
    setup_firewall()

    print("\n" + "=" * 50)
    print("SETUP COMPLETE. Next steps:")
    print("  1. Copy your project files to:", PROJECT_DIR)
    print("  2. Copy your trained models/ and features/ folders")
    print("  3. Start services:")
    print("     sudo systemctl start ib_gateway")
    print("     sudo systemctl start ib_trader")
    print("     sudo systemctl start tv_webhook")
    print("  4. Check logs:")
    print("     tail -f /var/log/ib_trader.log")
    print("  5. Set TradingView webhook URL to:")
    print("     http://YOUR_SERVER_IP:8000/alert?secret=" + WEBHOOK_SECRET)
