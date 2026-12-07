#!/usr/bin/env bash
# First-boot setup for the hosted service, run as root by the instance's launch script
# (deploy/lightsail.yaml). Safe to run again: it never overwrites an existing /opt/relay/.env.
#
#   RELAY_DOMAIN   the public host name (required)
set -euo pipefail

: "${RELAY_DOMAIN:?RELAY_DOMAIN is required}"
APP=/opt/relay/app
ENV_FILE=/opt/relay/.env

export DEBIAN_FRONTEND=noninteractive
# Other first-boot jobs can hold the package lock for a few minutes; wait for it.
apt-get -o DPkg::Lock::Timeout=600 update -y
apt-get -o DPkg::Lock::Timeout=600 install -y docker.io docker-compose-v2 git
systemctl enable --now docker

# 1 GB of memory is tight while the image builds; a swap file keeps the build from failing.
if [ ! -f /swapfile ]; then
  fallocate -l 1G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

# Secrets live in one root-only file outside the repository. The database password is made
# here; the OpenAI key is added later by a person with deploy/set-openai-key.sh.
if [ ! -f "$ENV_FILE" ]; then
  umask 077
  {
    echo "RELAY_DOMAIN=$RELAY_DOMAIN"
    echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)"
    echo "OPENAI_API_KEY="
  } > "$ENV_FILE"
fi
chmod 600 "$ENV_FILE"

# Short commands for whoever looks after the server.
cat > /usr/local/bin/relay-compose <<'WRAPPER'
#!/usr/bin/env bash
exec docker compose -f /opt/relay/app/deploy/docker-compose.prod.yml --env-file /opt/relay/.env "$@"
WRAPPER
cat > /usr/local/bin/relay-admin <<'WRAPPER'
#!/usr/bin/env bash
exec relay-compose exec -T service relay-admin "$@"
WRAPPER
chmod 755 /usr/local/bin/relay-compose /usr/local/bin/relay-admin

# A nightly database dump, kept for 7 days, alongside the instance's automatic snapshots.
mkdir -p /opt/relay/backups && chmod 700 /opt/relay/backups
cat > /etc/cron.d/relay-backup <<'CRON'
15 7 * * * root /opt/relay/app/deploy/backup.sh >> /var/log/relay-backup.log 2>&1
CRON

cd "$APP"
relay-compose up -d --build

# From here on the server keeps itself up to date: a timer deploys each commit that passes
# the tests on GitHub (deploy/auto-update.sh). Record what is running now so it starts from there.
git rev-parse HEAD > /opt/relay/deployed-commit
"$APP/deploy/install-timer.sh"
echo "Session Relay is starting at https://$RELAY_DOMAIN"
