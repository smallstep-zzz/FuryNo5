import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from build_recipe import DEFAULT_MODEL, DEFAULT_REVISION, build_recipe
from serve_recipe import launch_args


class LauncherTest(unittest.TestCase):
    def test_use_only_pinned_declarations(self):
        with TemporaryDirectory() as tmp:
            path = build_recipe(Path(tmp) / "example.fxbx")
            with patch("opt_chat_adapter.OptChatAdapter.__init__", side_effect=AssertionError):
                self.assertEqual(launch_args(path, 8080),
                                 ["serve", DEFAULT_MODEL, "--revision", DEFAULT_REVISION,
                                  "--tokenizer-revision", DEFAULT_REVISION, "--host", "127.0.0.1",
                                  "--port", "8080", "--shutdown-timeout", "30", "--default-chat-template-kwargs",
                                  '{"enable_thinking":false}'])
            with self.assertRaises(ValueError):
                launch_args(path, 0)
