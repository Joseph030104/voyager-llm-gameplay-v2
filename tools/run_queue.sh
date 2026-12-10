#!/usr/bin/env bash
# Run several conditions one after another, each through tools/start_run.sh.
#
#   tools/run_queue.sh "RUN_NAME=m/a-seed1 MC_LEVEL=m-a-seed1 VOYAGER_LESSONS=1" "RUN_NAME=..." ...
#
# Each argument is a list of KEY=VALUE settings written into .env before that run;
# keys not listed keep their current .env value. Waits for each run to exit.
# Start it detached, e.g.  nohup tools/run_queue.sh ... > ~/voyager-queue.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."

for settings in "$@"; do
  for kv in $settings; do
    key=${kv%%=*}
    if grep -q "^$key=" .env; then
      sed -i "s#^$key=.*#$kv#" .env
    else
      echo "$kv" >> .env
    fi
  done
  echo "=== $(date '+%F %T') $settings"
  tools/start_run.sh
  echo "exit code: $(docker wait voyager-run) at $(date '+%F %T')"
done
echo "=== queue done $(date '+%F %T')"
