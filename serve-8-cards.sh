#!/usr/bin/env bash
# The whole machine: eight cards, two Chorus-64 servers of four cards each, one gateway on http://127.0.0.1:8000.
#
#   MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214 CACHE_DIR=/srv/cache/chorus ./serve-8-cards.sh
#
# For cards 0-3 on the first CPU (NUMA node 0) and 4-7 on the second (node 1). Check yours with: nvidia-smi topo -m
# Fill CACHE_DIR first with one start of serve.sh (GMU=0.92). Needs about 480 GB of free host memory.
# KV_RAM=64 in front keeps old conversations of both servers in host memory: about 610 GB in total.
# DRYRUN=1 in front prints the three commands and starts nothing.
set -euo pipefail
cd "$(dirname "$0")"
GATEWAY=(python3 gateway.py --backends 127.0.0.1:8001,127.0.0.1:8002 --port 8000)
NAME=chorus-a GPUS=0,1,2,3 NUMA=0 PORT=8001 ./serve.sh
NAME=chorus-b GPUS=4,5,6,7 NUMA=1 PORT=8002 ./serve.sh
if [ "${DRYRUN:-0}" = 1 ]; then echo "${GATEWAY[*]}"; exit 0; fi
for x in chorus-a:8001 chorus-b:8002; do
  until curl -sf -o /dev/null "http://127.0.0.1:${x#*:}/health"; do
    [ "$(docker inspect -f '{{.State.Running}}' "${x%:*}")" = true ] || { echo "${x%:*} stopped, see: docker logs ${x%:*}" >&2; exit 1; }
    sleep 5
  done
  echo "${x%:*} is ready"
done
exec "${GATEWAY[@]}"
