#!/usr/bin/env bash
# A/B one vLLM configuration: bench/ab.sh <label> [VAR=value ...]
# Recreates the container, waits for /health, smoke gate, then decode (c=1,4) and prefill
# (same scripts as the SGLang lane, pointed at :8040) appended to results/ab.log.
set -uo pipefail
cd "$(dirname "$0")/.."
label=$1; shift
log=results/ab.log; B=$(cd "$(dirname "$0")" && pwd)
export M5_BASE=http://127.0.0.1:8040
env "$@" docker compose up -d --force-recreate vera >/dev/null 2>&1
ok=0
for i in $(seq 1 120); do
  sleep 10
  st=$(docker inspect -f '{{.State.Status}}' vera 2>/dev/null)
  [ "$st" != running ] && break
  curl -sf localhost:8040/health >/dev/null && { ok=1; break; }
done
{
  echo "=== $(date '+%F %T') $label :: $*"
  if [ $ok != 1 ]; then
    echo "FAILED to start ($st)"; docker logs vera 2>&1 | grep -E 'Error|error:|Traceback' | tail -5
    exit 1
  fi
  echo "startup $((i * 10))s; $(docker logs vera 2>&1 | grep -oE 'GPU KV cache size: [0-9,]+ tokens' | head -1)"
  smoke=$(python3 $B/smoke.py $M5_BASE/v1/chat/completions 2>&1)
  echo "$smoke" | grep -q "Q1 answer   : 80" && echo "$smoke" | grep -q "get_weather" && echo "smoke: PASS" || { echo "smoke: FAIL"; echo "$smoke" | head -5; }
  t0=$(date +%s); python3 $B/decode.py 1; t1=$(date +%s)
  echo "c=1 acceptance (per 10s log): $(docker logs --since $((t1 - t0))s vera 2>&1 | grep -oE 'Mean acceptance length: [0-9.]+' | awk '{print $4}' | tr '\n' ' ')"
  python3 $B/decode.py 4
  python3 $B/prefill.py
} 2>&1 | tee -a "$log"
