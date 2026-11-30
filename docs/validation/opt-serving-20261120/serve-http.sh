#!/usr/bin/env bash
# Start the verified recipe on server 3. Stop with Ctrl+C.
set -eu
cd "$(dirname "$0")"
exec taskset -c 85,86 nice -n 12 ./guest.sh env \
    HF_HUB_OFFLINE=1 HF_HUB_CACHE=/cache/hub FURIOSA_VISIBLE_CHIPS=2 \
    PYTHONPATH=/work/src PATH=/cache/http/vllm/bin:/usr/bin:/bin \
    FXBEX_NPU_LOCK=/root/.cache/fxbex/npu.lock \
    VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false \
    /cache/http/vllm/bin/python /work/examples/fury-opt-serving/serve_recipe.py \
    /work/examples/fury-opt-serving/qwen3-1.7b-opt.fxbx --port "${1:-8000}"
