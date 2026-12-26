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
OUT=$(mktemp -d)
WAS=$(docker ps -q --filter name=^sglang$)
finish() {
  docker rm -f sglang-compare > /dev/null 2>&1 || true
  if [ -n "$WAS" ]; then docker start sglang > /dev/null; fi
}
trap finish EXIT
if [ -n "$WAS" ]; then docker stop sglang > /dev/null; fi
for OPT in 0 1; do
  docker rm -f sglang-compare > /dev/null 2>&1 || true
  PRE=""
  EXTRA=""
  if [ "$OPT" = "1" ]; then
    PRE="bash /opt/hotaisle-opt/install.sh &&"
    EXTRA="-v /opt/hotaisle-opt:/opt/hotaisle-opt:ro"
  fi
  echo "OPT=$OPT: starting the server"
  docker run -d \
    --name sglang-compare \
    --network=host \
    --group-add=video \
    --ipc=host \
    --cap-add=SYS_PTRACE \
    --security-opt seccomp=unconfined \
    --privileged \
    --device /dev/kfd \
    --device /dev/dri \
    -v /root/.cache/huggingface:/root/.cache/huggingface \
    -e SGLANG_USE_AITER=1 \
    -e SGLANG_AITER_MLA_PERSIST=1 \
    $EXTRA \
    --entrypoint bash \
    rocm/sgl-dev@sha256:cf9817246e7eef2aadd929c633d6efb9830a68d8d1893623ac0bc77bf1f45a8c \
    -c "$PRE exec python3 -m sglang.launch_server --model-path deepseek-ai/DeepSeek-R1-0528 --tp 8 --host 0.0.0.0 --port 8000 --mem-fraction-static 0.8 --disable-radix-cache --cuda-graph-max-bs-decode 128 --kv-cache-dtype fp8_e4m3 --attention-backend aiter --chunked-prefill-size 131072 --max-prefill-tokens 131072 --trust-remote-code" > /dev/null
  until curl -sf http://127.0.0.1:8000/health > /dev/null; do
    if [ "$(docker inspect -f '{{.State.Running}}' sglang-compare)" != "true" ]; then
      docker logs --tail 30 sglang-compare >&2 || true
      fail "The OPT=$OPT server stopped before it was ready."
    fi
    sleep 5
  done
  LOG=$(docker logs sglang-compare 2>&1 | grep hotaisle-opt: || true)
  if [ "$OPT" = "1" ] && [[ "$LOG" != *"hotaisle-opt: installed"* ]]; then
    echo "$LOG" >&2
    fail "The OPT=1 server runs the original image."
  fi
  echo "OPT=$OPT: sending the load"
  docker exec -w / sglang-compare python3 -m sglang.benchmark.server_traffic --backend sglang --host 127.0.0.1 --port 8000 \
    --dataset-name random-ids --tokenize-prompt --random-input-len 8192 --random-output-len 2048 --random-range-ratio 1 \
    --num-prompts 128 --max-concurrency 64 --warmup-requests 64 --flush-cache --seed 1 > "$OUT/$OPT" 2>&1 \
    || { tail -n 30 "$OUT/$OPT" >&2; fail "The OPT=$OPT load failed."; }
  grep -Eq "^Successful requests: +128 *$" "$OUT/$OPT" || { tail -n 30 "$OUT/$OPT" >&2; fail "Some OPT=$OPT requests failed."; }
done
for OPT in 0 1; do
  echo "OPT=$OPT"
  grep -E "^(Output token throughput|Mean TTFT|Median TTFT)" "$OUT/$OPT"
  if [ -n "$PRICE" ]; then
    awk -v p="$PRICE" '/^Output token throughput/ { printf "Cost per million output tokens:          %.2f\n", p / ($NF * 3600) * 1000000 }' "$OUT/$OPT"
  fi
done
