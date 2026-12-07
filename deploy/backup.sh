#!/usr/bin/env bash
# Nightly database backup, run by cron on the server (set up by deploy/bootstrap.sh).
# A dump is kept only if pg_dump succeeded and wrote something, and old dumps are removed
# only after a good new one exists, so a run of failures can never leave only empty files.
#
#   BACKUP_DIR   where dumps go (default /opt/relay/backups)
#   DUMP_CMD     the command that writes the dump to stdout (default: pg_dump in the db container)
#   KEEP_DAYS    how long dumps are kept (default 7)
set -euo pipefail

BACKUP_DIR="${BACKUP_DIR:-/opt/relay/backups}"
DUMP_CMD="${DUMP_CMD:-/usr/local/bin/relay-compose exec -T db pg_dump -U relay relay}"
KEEP_DAYS="${KEEP_DAYS:-7}"

mkdir -p "$BACKUP_DIR"
tmp="$(mktemp "$BACKUP_DIR/.dump-XXXXXX")"
trap 'rm -f "$tmp"' EXIT

if ! bash -o pipefail -c "$DUMP_CMD | gzip" > "$tmp"; then
  echo "relay-backup: the database dump failed; existing backups were left alone" >&2
  exit 1
fi
if [ "$(gzip -dc "$tmp" | head -c 1 | wc -c)" -eq 0 ]; then
  echo "relay-backup: the database dump was empty; existing backups were left alone" >&2
  exit 1
fi

mv "$tmp" "$BACKUP_DIR/relay-$(date +%F).sql.gz"
trap - EXIT
find "$BACKUP_DIR" -name 'relay-*.sql.gz' -mtime "+$KEEP_DAYS" -delete
