#!/usr/bin/env bash
# Deploy the newest tested commit, if there is one. Run every few minutes by a systemd timer
# (deploy/install-timer.sh), and by hand through deploy/update.sh.
#
#   auto-update.sh                  deploy the "deploy" branch if it moved since the last deploy
#   auto-update.sh --force [ref]    deploy that branch or tag now, even if nothing changed
#
# GitHub Actions moves the "deploy" branch only after the tests pass (.github/workflows/deploy.yml),
# so this server pulls tested commits and nothing has to reach in from outside. After a
# deploy the service's health check must answer; if it doesn't, the previous commit is put
# back and the bad one is not tried again until a newer commit arrives.
#
# The whole script is one function so bash has read all of it before a deploy replaces this file.
main() {
  set -euo pipefail
  local force=false
  if [ "${1:-}" = "--force" ]; then force=true; shift; fi
  local ref="${1:-${RELAY_DEPLOY_REF:-deploy}}"

  APP="${RELAY_APP_DIR:-/opt/relay/app}"
  STATE="${RELAY_STATE_DIR:-/opt/relay}"
  COMPOSE="${RELAY_COMPOSE:-/usr/local/bin/relay-compose}"
  INSTALL_TIMER="${RELAY_INSTALL_TIMER:-$APP/deploy/install-timer.sh}"
  LOCK="${RELAY_LOCK_DIR:-/run/relay-deploy.lock}"   # not local: the exit trap runs after main returns

  if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +30 2>/dev/null)" ]; then
    log "clearing a stale lock left by a deploy that never finished"
    rmdir "$LOCK" 2>/dev/null || true
  fi
  if ! mkdir "$LOCK" 2>/dev/null; then
    log "a deploy is already running; leaving it alone"
    exit 0
  fi
  trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

  cd "$APP"
  local previous target deployed failed
  previous="$(git rev-parse HEAD)"
  git fetch --quiet --depth 1 origin "$ref"
  target="$(git rev-parse FETCH_HEAD)"
  deployed="$(cat "$STATE/deployed-commit" 2>/dev/null || true)"
  failed="$(cat "$STATE/failed-commit" 2>/dev/null || true)"

  if ! $force; then
    if [ "$target" = "$deployed" ]; then exit 0; fi
    if [ "$target" = "$failed" ]; then exit 0; fi   # tried already; wait for a newer commit
  fi

  log "deploying ${target:0:7} from $ref (running: ${deployed:0:7})"
  if deploy "$target"; then
    echo "$target" > "$STATE/deployed-commit"
    rm -f "$STATE/failed-commit"
    log "deployed ${target:0:7}"
    return 0
  fi

  echo "$target" > "$STATE/failed-commit"
  if [ "$previous" != "$target" ] && deploy "$previous"; then
    log "deploy of ${target:0:7} failed; rolled back to ${previous:0:7}"
  else
    log "deploy of ${target:0:7} failed, and so did putting ${previous:0:7} back"
  fi
  exit 1
}

deploy() {
  git checkout --quiet "$1" && "$INSTALL_TIMER" && "$COMPOSE" up -d --build && healthy
}

healthy() {
  if [ -n "${RELAY_HEALTH_CMD:-}" ]; then
    "$RELAY_HEALTH_CMD"
    return
  fi
  local domain
  domain="$(sed -n 's/^RELAY_DOMAIN=//p' "$STATE/.env")"
  curl -fsS --retry 20 --retry-delay 3 --retry-all-errors --max-time 10 -o /dev/null "https://$domain/healthz"
}

log() {
  echo "$(date -u +%FT%TZ) relay-deploy: $*"
}

main "$@"; exit
