#!/usr/bin/env bash
# Run one Heretic worker per GPU on a shared study.
# Usage: [WORKER_OFFSET=n] ./run_parallel.sh CONFIG.toml GPU [GPU ...]
#   logs: logs/<config>-w<i>.log, PIDs appended to logs/<config>.pids; WORKER_OFFSET adds workers to a running study
set -euo pipefail
cd "$(dirname "$0")"
cfg=$1; shift; name=$(basename "$cfg" .toml); mkdir -p logs
i=${WORKER_OFFSET:-0}; (( i == 0 )) && : > "logs/$name.pids"
for gpu in "$@"; do
    CUDA_VISIBLE_DEVICES=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID HERETIC_WORKER=$i HERETIC_CONFIG_FILE="$cfg" TERM=dumb \
        setsid nohup .venv/bin/heretic > "logs/$name-w$i.log" 2>&1 < /dev/null &
    echo "$! gpu$gpu worker$i" >> "logs/$name.pids"
    i=$((i + 1))
    sleep 20   # stagger: the first worker creates the study; the rest join it
done
cat "logs/$name.pids"
