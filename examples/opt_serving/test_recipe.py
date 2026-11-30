"""Offline integration tests: real FuryNo5 archive and fxbX Session, simulated vLLM."""
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from build_recipe import DEFAULT_MODEL, DEFAULT_REVISION, build_recipe


class RecipeTests(unittest.TestCase):
    def test_refuses_floating_revision(self):
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "full Git commit"):
            build_recipe(Path(tmp) / "model.fxbx", revision="main")

    def run_recipe(self, tmp, *, rngd):
        from fxbex.package import validate
        from fxbex.runtime import Session
        from fxbex.settings import npu_lock

        archive = build_recipe(Path(tmp) / "model.fxbx")
        manifest = validate(archive)
        self.assertEqual(manifest["provenance"]["revision"], DEFAULT_REVISION)
        self.assertFalse(manifest["standalone"])

        def versions(name):
            return {"vllm": "0.31.0+cpu", "furiosa-opt-vllm": "0.1.0"}.get(name, "unknown")

        class Platform:
            pass
        modules = {name: ModuleType(name) for name in (
            "vllm", "vllm.platforms", "furiosa_opt_vllm", "furiosa_opt_vllm.platform"
        )}
        modules["vllm.platforms"].current_platform = Platform() if rngd else object()
        modules["furiosa_opt_vllm.platform"].FuriosaPlatform = Platform
        modules["vllm"].LLM = llm = Mock()
        modules["vllm"].SamplingParams = lambda **kw: kw
        engine = llm.return_value
        engine.llm_engine.model_config.max_model_len = 128
        engine.chat.return_value = [SimpleNamespace(finished=True, prompt_token_ids=[1, 2], outputs=[
            SimpleNamespace(text="ok", token_ids=[3], finish_reason="length")
        ])]
        env = {"FXBEX_NPU_LOCK": str(Path(tmp) / "test.lock")}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, env), \
                patch("importlib.metadata.version", side_effect=versions), \
                patch("fxbex.runtime.installed_version", side_effect=versions), \
                patch("fxbex.execution.MemoryTelemetry"):
            session = Session(archive, report_dir=Path(tmp) / "run")
            if not rngd:
                with self.assertRaisesRegex(RuntimeError, "Expected the RNGD platform"):
                    with session:
                        self.fail("Wrong platform accepted")
                llm.assert_not_called()
            else:
                with session:
                    self.assertEqual(session.adapter.runtime.capacity, 128)
                    messages = [{"role": "user", "content": "Say ok"}]
                    result = session.chat(messages, 2)
                    self.assertEqual((result["text"], result["metrics"]["output_tokens"]), ("ok", 1))
                    engine.chat.assert_called_once_with(
                        messages, sampling_params={"temperature": 0.0, "max_tokens": 2},
                        chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
                    self.assertEqual(session.execution.last["npu_verdict"], "unknown")
                llm.assert_called_once_with(model=DEFAULT_MODEL, revision=DEFAULT_REVISION,
                                            tokenizer_revision=DEFAULT_REVISION, trust_remote_code=False)
                engine.llm_engine.engine_core.shutdown.assert_called_once_with(timeout=30)
            with npu_lock():
                pass

    def test_session_dispatch_and_cleanup(self):
        with TemporaryDirectory() as tmp:
            self.run_recipe(tmp, rngd=True)

    def test_cpu_platform_rejected_and_lease_released(self):
        with TemporaryDirectory() as tmp:
            self.run_recipe(tmp, rngd=False)


if __name__ == "__main__":
    unittest.main()
