#!/usr/bin/env bash
# Run beside the server-3 guest.sh and its examples directory.
set -eu
cd "$(dirname "$0")"
report=$(mktemp -d ./cli-sample.XXXXXX)
exec taskset -c 23,24 nice -n 10 ./guest.sh env \
    HF_HUB_OFFLINE=1 HF_HUB_CACHE=/cache/hub FURIOSA_VISIBLE_CHIPS=2 \
    PYTHONPATH=/work/src PATH=/cache/http/vllm/bin:/usr/bin:/bin \
    FXBEX_WORKER_PYTHON=/cache/http/vllm/bin/python \
    FXBEX_NPU_LOCK=/root/.cache/fxbex/npu.lock \
    VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false \
    /cache/http/vllm/bin/python -m fxbx run \
    /work/examples/fury-opt-serving/qwen3-1.7b-opt.fxbx --sample \
    --report-dir "/work/${report#./}"
