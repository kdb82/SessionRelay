#!/usr/bin/env bash
# Deploy now, without waiting for the timer: sudo /opt/relay/app/deploy/update.sh [git-ref]
# With no argument it deploys the "deploy" branch, the newest commit whose tests passed.
exec "$(dirname "$0")/auto-update.sh" --force "$@"
