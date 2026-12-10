#!/usr/bin/env bash
# Start one detached Voyager run with the settings in .env (see docs/EXPERIMENTS.md).
#
# Refuses to start when the code has uncommitted changes (run_meta.jsonl must name
# the exact code), when runs/$RUN_NAME exists, or when the world $MC_LEVEL exists
# (every run starts in a fresh world from the same seed). The previous run's
# container is archived into its own run directory before it is replaced.
set -euo pipefail
cd "$(dirname "$0")/.."

set -a
# shellcheck disable=SC1091
. ./.env
set +a
: "${RUN_NAME:?set RUN_NAME in .env}" "${MC_LEVEL:?set MC_LEVEL in .env}"

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "Uncommitted changes: commit first so run_meta.jsonl names the exact code." >&2
  exit 1
fi
[ ! -e "runs/$RUN_NAME" ] || { echo "runs/$RUN_NAME already exists" >&2; exit 1; }
[ ! -e "data/minecraft/$MC_LEVEL" ] || { echo "world $MC_LEVEL already exists; pick a new MC_LEVEL" >&2; exit 1; }
VOYAGER_GIT_COMMIT="$(git rev-parse --short HEAD)"
export VOYAGER_GIT_COMMIT

# Archive the previous run's console and node logs next to its results.
if docker inspect voyager-run >/dev/null 2>&1; then
  if [ "$(docker inspect -f '{{.State.Running}}' voyager-run)" = true ]; then
    echo "voyager-run is still running" >&2
    exit 1
  fi
  prev=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' voyager-run \
    | sed -n 's#^VOYAGER_RUN_DIR=/app/runs/##p')
  if [ -n "$prev" ] && [ -d "runs/$prev" ]; then
    # runs/ is written by the container as root, so write through a container too
    image=$(docker inspect -f '{{.Config.Image}}' voyager-run)
    docker logs voyager-run 2>&1 | docker run --rm -i -v "$PWD/runs:/runs" -e P="$prev" \
      --entrypoint sh "$image" -c 'cat > "/runs/$P/console.log"'
    docker cp voyager-run:/app/logs - | docker run --rm -i -v "$PWD/runs:/runs" -e P="$prev" \
      --entrypoint sh "$image" -c 'tar -x -C "/runs/$P"'   # -> runs/$prev/logs
    echo "archived voyager-run logs to runs/$prev"
  fi
  docker rm voyager-run >/dev/null
fi

docker compose build -q voyager
docker compose up -d --wait minecraft ollama
docker compose exec -T minecraft sh -c 'grep -E "^(level-name|level-seed)=" /data/server.properties'
docker compose --profile tools run -d --name voyager-run voyager >/dev/null
echo "started $RUN_NAME at commit $VOYAGER_GIT_COMMIT"
