"""Package a pinned model recipe without fetching weights or loading the SDK."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from opt_chat_adapter import read_config

DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def build_recipe(output, model=DEFAULT_MODEL, revision=DEFAULT_REVISION):
    from tplmachine.fxb_export.package import build

    manifest = {
        "model": {"name": model},
        "runtime": {"adapter": "opt_vllm_chat", "bundled_python": {
            "root": "python", "packages": ["fury_opt_chat"],
            "entrypoint": "fury_opt_chat.adapter:OptChatAdapter",
        }},
        "compatibility": {"hardware": "rngd", "packages": {
            "furiosa-opt-vllm": "0.1.0", "vllm": "0.31.0+cpu",
        }},
        "io_contract": {
            "schema_version": 1, "method": "chat", "inputs": {"messages": "text conversation"},
            "outputs": {"text": "greedy completion"},
            "example_input": {"messages": [{"role": "user", "content": "What is 2+2?"}]},
        },
    }
    docs = {
        "manifest.json": manifest,
        "runtime_config.json": {"model": model, "revision": revision},
        "execution_plan.json": {"format": "opt-vllm-chat-recipe-v1", "engine": "furiosa-opt-vllm"},
        "weights_index.json": {"weights": []},
        "memory_plan.json": {"kind": "engine-managed", "allocator": "furiosa-opt-vllm"},
    }
    with TemporaryDirectory(prefix="fury-opt-chat-") as tmp:
        root = Path(tmp)
        for name, value in docs.items():
            (root / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
        read_config(root)
        package = root / "python" / "fury_opt_chat"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        (package / "adapter.py").write_bytes(Path(__file__).with_name("opt_chat_adapter.py").read_bytes())
        return build(root, Path(output), standalone=False, source_url=model, source_revision=revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="40-character Hugging Face Git commit for the chosen model")
    args = parser.parse_args()
    if args.model != DEFAULT_MODEL and not args.revision:
        parser.error("--revision must be supplied for a different model")
    print(build_recipe(args.output, args.model, args.revision or DEFAULT_REVISION))
