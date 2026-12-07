#!/usr/bin/env bash
# Install (or refresh) the systemd timer that runs deploy/auto-update.sh every 5 minutes.
# Run as root on the server. Safe to run again; every deploy runs it to pick up changes.
set -euo pipefail

cat > /etc/systemd/system/relay-update.service <<'UNIT'
[Unit]
Description=Deploy the newest tested Session Relay commit
After=docker.service network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/opt/relay/app/deploy/auto-update.sh
StandardOutput=append:/var/log/relay-deploy.log
StandardError=append:/var/log/relay-deploy.log
UNIT

cat > /etc/systemd/system/relay-update.timer <<'UNIT'
[Unit]
Description=Check for a new tested Session Relay commit every 5 minutes

[Timer]
OnActiveSec=30s
OnBootSec=2min
OnUnitActiveSec=5min

[Install]
WantedBy=timers.target
UNIT

systemctl daemon-reload
systemctl enable --now relay-update.timer >/dev/null 2>&1
