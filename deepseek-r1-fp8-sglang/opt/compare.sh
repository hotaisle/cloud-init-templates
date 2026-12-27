#!/bin/bash
# Serves deepseek-ai/DeepSeek-R1-0528 twice on this machine, with OPT=0 and then with OPT=1 (see the README), sends both the same load, and prints both
# results. Uses all 8 GPUs: the running sglang container is stopped first and started again at the end. PRICE_PER_HOUR: see the README.
set -euo pipefail
fail() {
  echo "ERROR: $1 No comparison." >&2
  exit 1
}
PRICE=${PRICE_PER_HOUR:-}
if [ -n "$PRICE" ] && ! awk -v p="$PRICE" 'BEGIN { exit !(p ~ /^[0-9]+([.][0-9]+)?$/ && p + 0 > 0) }'; then
  fail "PRICE_PER_HOUR must be a number above 0, not '$PRICE'."
fi
WAS=$(docker ps -q --filter name=^/sglang$)
OUT=$(mktemp -d)
RUN=
finish() {
  rm -rf "$OUT"
  if [ -n "$RUN" ]; then docker rm -f "$RUN" > /dev/null || true; fi
  if [ -n "$WAS" ]; then docker start "$WAS" > /dev/null; fi
}
trap finish EXIT
if [ -n "$WAS" ]; then docker stop "$WAS" > /dev/null; fi
for OPT in 0 1; do
  echo "OPT=$OPT: starting the server"
  RUN=$(OPT=$OPT FAST_MLA=0 /usr/local/sbin/hotaisle-deepseek --compare)
  until curl -sf http://127.0.0.1:8000/health > /dev/null; do
    if [ "$(docker inspect -f '{{.State.Running}}' "$RUN")" != "true" ]; then
      docker logs --tail 30 "$RUN" >&2 || true
      fail "The OPT=$OPT server stopped before it was ready."
    fi
    sleep 5
  done
  LOG=$(docker logs "$RUN" 2>&1 | grep hotaisle-opt: || true)
  if [ "$OPT" = "1" ] && [[ "$LOG" != *"hotaisle-opt: installed"* ]]; then
    echo "$LOG" >&2
    fail "The OPT=1 installation was not confirmed."
  fi
  echo "OPT=$OPT: sending the load"
  docker exec -w / "$RUN" python3 -m sglang.benchmark.server_traffic --backend sglang --host 127.0.0.1 --port 8000 \
    --dataset-name random-ids --tokenize-prompt --random-input-len 8192 --random-output-len 2048 --random-range-ratio 1 \
    --num-prompts 128 --max-concurrency 64 --warmup-requests 64 --flush-cache --seed 1 > "$OUT/$OPT" 2>&1 \
    || { tail -n 30 "$OUT/$OPT" >&2; fail "The OPT=$OPT load failed."; }
  grep -Eq "^Successful requests: +128 *$" "$OUT/$OPT" || { tail -n 30 "$OUT/$OPT" >&2; fail "Some OPT=$OPT requests failed."; }
  docker rm -f "$RUN" > /dev/null
  RUN=
done
for OPT in 0 1; do
  echo "OPT=$OPT"
  grep -E "^(Output token throughput|Mean TTFT|Median TTFT)" "$OUT/$OPT"
  if [ -n "$PRICE" ]; then
    awk -v p="$PRICE" '/^Output token throughput/ { printf "Cost per million output tokens:          %.2f\n", p / ($NF * 3600) * 1000000 }' "$OUT/$OPT"
  fi
done
