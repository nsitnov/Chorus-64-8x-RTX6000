#!/usr/bin/env bash
# The whole machine: eight cards, two Chorus-64 servers of four cards each, one gateway on http://127.0.0.1:8000.
#
#   MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214 CACHE_DIR=/srv/cache/chorus ./serve-8-cards.sh
#
# For cards 0-3 on the first CPU (NUMA node 0) and 4-7 on the second (node 1). Check yours with: nvidia-smi topo -m
# Fill CACHE_DIR first with one start of serve.sh (GMU=0.92). Needs about 480 GB of free host memory.
# KV_RAM=64 in front keeps old conversations of both servers in host memory: about 610 GB in total.
# DRYRUN=1 in front prints the three commands and starts nothing.
# WAIT_TIMEOUT_S=3600  seconds to wait for both servers to answer /health
set -euo pipefail
cd "$(dirname "$0")"
WAIT_TIMEOUT_S=${WAIT_TIMEOUT_S:-3600}
TIMEOUT_CMD=${TIMEOUT_CMD:-timeout}
[[ "$WAIT_TIMEOUT_S" =~ ^[1-9][0-9]{0,7}$ ]] || { echo "WAIT_TIMEOUT_S must be a positive integer (1..99999999)" >&2; exit 1; }
if [ "${DRYRUN:-0}" != 1 ]; then
  command -v "$TIMEOUT_CMD" >/dev/null 2>&1 || { echo "timeout command is required" >&2; exit 1; }
fi
GATEWAY=(python3 gateway.py --backends 127.0.0.1:8001,127.0.0.1:8002 --port 8000)
NAME=chorus-a GPUS=0,1,2,3 NUMA=0 PORT=8001 ./serve.sh
if ! NAME=chorus-b GPUS=4,5,6,7 NUMA=1 PORT=8002 ./serve.sh; then
  if [ "${DRYRUN:-0}" != 1 ]; then
    echo "chorus-b failed to start; removing chorus-a" >&2
    docker rm -f chorus-a >/dev/null 2>&1 || true
  fi
  exit 1
fi
if [ "${DRYRUN:-0}" = 1 ]; then echo "${GATEWAY[*]}"; exit 0; fi

deadline=$((SECONDS + WAIT_TIMEOUT_S))
for x in chorus-a:8001 chorus-b:8002; do
  name=${x%:*} port=${x#*:}
  while true; do
    rem=$((deadline - SECONDS))
    [ "$rem" -gt 0 ] || { echo "$name not ready after ${WAIT_TIMEOUT_S}s, see: docker logs $name" >&2; exit 1; }
    cap=$((rem < 5 ? rem : 5))
    ct=$((cap < 2 ? cap : 2))
    rc=0
    code=$(curl -sS --connect-timeout "$ct" --max-time "$cap" -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/health" 2>/dev/null) || rc=$?
    [ "$rc" -eq 0 ] && [ "$code" = 200 ] && [ "$SECONDS" -le "$deadline" ] && break
    rem=$((deadline - SECONDS))
    [ "$rem" -gt 0 ] || { echo "$name not ready after ${WAIT_TIMEOUT_S}s, see: docker logs $name" >&2; exit 1; }
    running=$("$TIMEOUT_CMD" -s KILL "$rem" docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null || true)
    [ "$SECONDS" -lt "$deadline" ] || { echo "$name not ready after ${WAIT_TIMEOUT_S}s, see: docker logs $name" >&2; exit 1; }
    [ "$running" = true ] || { echo "$name stopped, see: docker logs $name" >&2; exit 1; }
    rem=$((deadline - SECONDS))
    [ "$rem" -gt 0 ] || { echo "$name not ready after ${WAIT_TIMEOUT_S}s, see: docker logs $name" >&2; exit 1; }
    sleep $((rem < 5 ? rem : 5))
  done
  echo "$name is ready"
done
exec "${GATEWAY[@]}"
