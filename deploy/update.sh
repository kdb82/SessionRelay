#!/usr/bin/env bash
# Run on the server to deploy a newer version: sudo /opt/relay/app/deploy/update.sh [git-ref]
set -euo pipefail
cd /opt/relay/app
git fetch --depth 1 origin "${1:-main}"
git checkout -q FETCH_HEAD
relay-compose up -d --build
relay-compose ps
