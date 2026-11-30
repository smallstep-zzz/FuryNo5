#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash serve_opt.sh [--check]    # optional: PORT=8000 PYTHON=python'
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    ''|--check) ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi

python_bin="${PYTHON:-python}"
port="${PORT:-8000}"
model='Qwen/Qwen3-1.7B'
revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'

"$python_bin" - "$port" <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

if not sys.argv[1].isascii() or not sys.argv[1].isdigit() or not 1 <= int(sys.argv[1]) <= 65535:
    raise SystemExit("PORT must be an integer from 1 to 65535")
for name, expected in (("furiosa-opt-vllm", "0.1.0"), ("vllm", "0.31.0+cpu")):
    try:
        actual = version(name)
    except PackageNotFoundError:
        raise SystemExit(f"{name} missing in {sys.executable}; see INSTALL.md") from None
    if actual != expected:
        raise SystemExit(f"This example expects {name} {expected}, found {actual}")
from vllm.platforms import current_platform
from furiosa_opt_vllm.platform import FuriosaPlatform

if not isinstance(current_platform, FuriosaPlatform):
    raise SystemExit(f"vLLM selected {type(current_platform).__name__}; check VLLM_TARGET_DEVICE and VLLM_PLUGINS")
print("FuriosaPlatform selected")
PY
if [[ "${1:-}" == "--check" ]]; then exit 0; fi

exec "$python_bin" -m vllm.entrypoints.cli.main serve "$model" \
    --revision "$revision" --tokenizer-revision "$revision" --host 127.0.0.1 --port "$port" \
    --shutdown-timeout 30 --default-chat-template-kwargs '{"enable_thinking":false}'
