"""Start the official concurrent vLLM server from a FuryNo5 Opt chat recipe."""
import argparse
import json
import shlex
import sys
from pathlib import Path

from fxbex.package import extract
from opt_chat_adapter import check_versions, read_config, require_rngd


def launch_args(package, port):
    if not 1 <= port <= 65535:
        raise ValueError("Invalid port")
    # Read declarative fields only. Embedded adapter Python is not imported here.
    with extract(package, max_total_size=1024 * 1024) as root:
        manifest = json.loads((root / "manifest.json").read_text())
        plan = json.loads((root / "execution_plan.json").read_text())
        if (manifest["runtime"]["adapter"] != "opt_vllm_chat" or
                plan != {"format": "opt-vllm-chat-recipe-v1", "engine": "furiosa-opt-vllm"}):
            raise ValueError("Expected a FuryNo5 Opt chat recipe")
        config = read_config(root)
        model, rev = config["model"], config["revision"]
        source = manifest.get("provenance", {})
        if (manifest["model"]["name"] != model or source.get("revision") != rev or
                source.get("source_url") != "https://huggingface.co/" + model):
            raise ValueError("Recipe disagrees with package model identity")
    return ["serve", model, "--revision", rev, "--tokenizer-revision", rev,
            "--host", "127.0.0.1", "--port", str(port),
            "--shutdown-timeout", "30", "--default-chat-template-kwargs", '{"enable_thinking":false}']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--print-command", action="store_true", help="verify recipe and print argv offline")
    args = parser.parse_args()
    command = launch_args(args.package, args.port)
    if args.print_command:
        print(shlex.join(["vllm", *command]))
        return
    check_versions()
    require_rngd(command[1])
    from fxbex.settings import npu_lock
    from vllm.entrypoints.cli.main import main as vllm_main

    with npu_lock():
        sys.argv = ["vllm", *command]
        vllm_main()


if __name__ == "__main__":
    main()
