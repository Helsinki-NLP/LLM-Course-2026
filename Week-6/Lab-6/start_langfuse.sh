#!/usr/bin/env bash
# Start the optional Langfuse stack with Docker Compose, or stop it.
# Usage, from this directory:
#   bash start_langfuse.sh
#   bash start_langfuse.sh stop
#
# The checkout lives outside this course repository, at $LANGFUSE_DIR
# (default: ~/langfuse). An existing checkout and its .env are left as they are.
set -euo pipefail

LANGFUSE_DIR="${LANGFUSE_DIR:-$HOME/langfuse}"
REPO_URL="https://github.com/langfuse/langfuse.git"
HEALTH_URL="http://localhost:3000/api/public/health"

need() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "$1 not found. Install it, then run this script again." >&2
    exit 1
  fi
}

compose() {
  docker compose --project-directory "$LANGFUSE_DIR" "$@"
}

write_env() {
  local env_file="$LANGFUSE_DIR/.env"
  if [[ -f "$env_file" ]]; then
    echo ".env exists, not overwriting ($env_file)"
    return
  fi
  local pg minio
  pg="$(openssl rand -hex 16)"
  minio="$(openssl rand -hex 16)"
  # Same secret pairs as the Langfuse Docker Compose guide. The three S3
  # keys must equal the MinIO root password. No spaces around "=".
  cat >"$env_file" <<ENV
DATABASE_URL=postgresql://postgres:${pg}@postgres:5432/postgres
POSTGRES_PASSWORD=${pg}
SALT=$(openssl rand -hex 16)
ENCRYPTION_KEY=$(openssl rand -hex 32)
NEXTAUTH_SECRET=$(openssl rand -hex 32)
CLICKHOUSE_PASSWORD=$(openssl rand -hex 16)
REDIS_AUTH=$(openssl rand -hex 16)
MINIO_ROOT_PASSWORD=${minio}
LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY=${minio}
LANGFUSE_S3_MEDIA_UPLOAD_SECRET_ACCESS_KEY=${minio}
LANGFUSE_S3_BATCH_EXPORT_SECRET_ACCESS_KEY=${minio}
ENV
  echo "Wrote secrets to $env_file"
}

print_keys() {
  cat <<'EOF'

Open http://localhost:3000. There is no default account.

Get the project API keys:

1. Click Sign up and create the first user.
2. Create an organization, then a project. Creating the project shows a
   public key (pk-lf-...) and a secret key (sk-lf-...). Copy both before
   you close the dialog. The secret is shown only once.
3. If that dialog is already closed, open the project and go to
   Project Settings → API Keys → Create new API keys.
   Name the key, keep Full access, and click Create API key.
   Copy the secret before you close the dialog. The list keeps the public
   key. It does not show the secret again. If you lose it, create a new key.

Put the keys in this lab's .env (Week-6/Lab-6/.env):

LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=http://localhost:3000

Stop the stack later with: bash start_langfuse.sh stop
That leaves the data in place.
EOF
}

cmd="${1:-start}"
case "$cmd" in
  start)
    need git
    need openssl
    need docker
    need curl
    if ! docker compose version >/dev/null 2>&1; then
      echo "docker compose is not available. Install Docker Desktop, then run this script again." >&2
      exit 1
    fi
    if [[ ! -f "$LANGFUSE_DIR/docker-compose.yml" ]]; then
      if [[ -e "$LANGFUSE_DIR" ]]; then
        echo "$LANGFUSE_DIR exists but has no docker-compose.yml." >&2
        echo "Move it aside, or set LANGFUSE_DIR to another path." >&2
        exit 1
      fi
      echo "Cloning Langfuse into $LANGFUSE_DIR"
      git clone --depth 1 "$REPO_URL" "$LANGFUSE_DIR"
    else
      echo "Using the existing checkout at $LANGFUSE_DIR"
    fi
    write_env
    echo "Starting Langfuse. The first start often takes two or three minutes."
    compose up -d
    ok=""
    for _ in $(seq 1 60); do
      if curl -sf "$HEALTH_URL"; then
        echo
        ok=1
        break
      fi
      sleep 5
    done
    if [[ -z "$ok" ]]; then
      echo "Not ready after 5 minutes. Check: docker compose --project-directory $LANGFUSE_DIR logs langfuse-web" >&2
      exit 1
    fi
    print_keys
    ;;
  stop)
    need docker
    if [[ ! -f "$LANGFUSE_DIR/docker-compose.yml" ]]; then
      echo "No Langfuse checkout at $LANGFUSE_DIR" >&2
      exit 1
    fi
    compose stop
    echo "Stopped. Data is still in the Docker volumes."
    ;;
  *)
    echo "Usage: bash start_langfuse.sh [start|stop]" >&2
    exit 1
    ;;
esac
