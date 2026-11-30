"""Text-only vLLM chat adapter bundled inside an fxbX model recipe."""
import json
import re
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace


def read_config(root):
    config = json.loads((Path(root) / "runtime_config.json").read_text(encoding="utf-8"))
    if set(config) != {"model", "revision"}:
        raise ValueError("Expected a Hugging Face model and pinned revision")
    if not isinstance(config["model"], str) or not re.fullmatch(
        r"[\w-]+/[\w.-]+", config["model"], re.ASCII
    ) or config["model"].split("/")[1] in {".", ".."}:
        raise ValueError("Expected a Hugging Face repository ID such as Qwen/Qwen3-1.7B")
    if not isinstance(config["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", config["revision"]):
        raise ValueError("The checkpoint revision must be a full Git commit ID")
    return config


def check_versions():
    for name, expected in (("vllm", "0.31.0+cpu"), ("furiosa-opt-vllm", "0.1.0")):
        actual = version(name)
        if actual != expected:
            raise RuntimeError(f"This example expects {name} {expected}, found {actual}")


def require_rngd(model):
    if Path(model).exists():
        raise ValueError("A local path shadows the pinned Hugging Face ID; start from another directory")
    from vllm.platforms import current_platform
    from furiosa_opt_vllm.platform import FuriosaPlatform

    if not isinstance(current_platform, FuriosaPlatform):
        raise RuntimeError(f"Expected the RNGD platform, vLLM selected {type(current_platform).__name__}")


class OptChatAdapter:
    @staticmethod
    def preflight(root, *, weights_dir=None):
        if weights_dir is not None:
            raise ValueError("This recipe loads the pinned HF snapshot through vLLM; omit --weights-dir")
        read_config(root)
        check_versions()

    def __init__(self, root, report_dir, stack, *, weights_dir=None):
        config = read_config(root)
        require_rngd(config["model"])
        from vllm import LLM, SamplingParams

        self.sampling = SamplingParams
        self.engine = LLM(
            model=config["model"], revision=config["revision"],
            tokenizer_revision=config["revision"], trust_remote_code=False,
        )
        # fxbX releases this callback before its NPU lease. Pinned vLLM 0.31
        # exposes shutdown on the engine core client for both MP and in-process runs.
        stack.callback(self.engine.llm_engine.engine_core.shutdown, timeout=30)
        self.runtime = SimpleNamespace(capacity=self.engine.llm_engine.model_config.max_model_len)

    def chat(self, messages, max_new_tokens):
        if type(max_new_tokens) is not int or not 0 < max_new_tokens <= self.runtime.capacity:
            raise ValueError(f"max_new_tokens must be 1..{self.runtime.capacity}")
        if not isinstance(messages, list) or not messages or any(
            not isinstance(m, dict) or set(m) != {"role", "content"}
            or m["role"] not in ("system", "user", "assistant")
            or not isinstance(m["content"], str) for m in messages
        ):
            raise ValueError("Expected a conversation of text-only system, user or assistant messages")
        results = self.engine.chat(
            messages, sampling_params=self.sampling(temperature=0.0, max_tokens=max_new_tokens),
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        if len(results) != 1 or len(results[0].outputs) != 1 or not results[0].finished:
            raise RuntimeError("vLLM did not finish a single greedy completion")
        request = results[0]
        completion = request.outputs[0]
        return {
            "text": completion.text, "finish_reason": completion.finish_reason,
            "metrics": {"output_tokens": len(completion.token_ids),
                        "prompt_tokens": len(request.prompt_token_ids)},
        }
