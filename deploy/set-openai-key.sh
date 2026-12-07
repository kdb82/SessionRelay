#!/usr/bin/env bash
# Run on the server: sudo /opt/relay/app/deploy/set-openai-key.sh
# Asks for the OpenAI key without showing it, saves it in the root-only /opt/relay/.env,
# and restarts the service. The key is never put on a command line or in shell history.
set -euo pipefail
ENV_FILE=/opt/relay/.env

[ "$(id -u)" -eq 0 ] || { echo "Run with sudo." >&2; exit 1; }
read -r -s -p "OpenAI API key (input is hidden): " key
echo
[ -n "$key" ] || { echo "No key entered; nothing changed." >&2; exit 1; }

umask 077
grep -v '^OPENAI_API_KEY=' "$ENV_FILE" > "$ENV_FILE.new"
printf 'OPENAI_API_KEY=%s\n' "$key" >> "$ENV_FILE.new"
mv "$ENV_FILE.new" "$ENV_FILE"
unset key

relay-compose up -d service
echo "Saved. The service has restarted with the new key."
