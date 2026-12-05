"""The fresh-reload replay check fails fast on a request key that only matched in memory."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tplmachine import coarse_build


class Stats(SimpleNamespace):
    pass


def fakes(hits=1, compile_calls=0, error=None):
    @contextmanager
    def replay(path, guard_native=True):
        if error:
            raise error
        yield Stats(replay_hits=hits, compile_calls=compile_calls)
    torch = SimpleNamespace(export=SimpleNamespace(load=lambda path: 'reloaded'))
    sdk = SimpleNamespace(CompileModule=SimpleNamespace(from_exported=lambda graph, compiler_config=None: graph))
    return torch, sdk, replay


class FreshReload(unittest.TestCase):
    def run_check(self, **kwargs):
        torch, sdk, replay = fakes(**kwargs)
        with patch.object(coarse_build, 'refresh_prepared_metadata') as refresh:
            result = coarse_build.verify_fresh_reload(Path('u'), [], None, sdk, torch, replay)
        refresh.assert_called_once()
        return result

    def test_one_hit_without_compiling_passes(self):
        self.assertEqual(self.run_check().replay_hits, 1)

    def test_missing_runnable_is_reported_as_a_replay_difference(self):
        with self.assertRaisesRegex(ValueError, 'differs from the captured request.*No recorded runnable'):
            self.run_check(error=RuntimeError('No recorded runnable for request abc'))

    def test_zero_hits_or_any_compile_call_fails(self):
        for kwargs in (dict(hits=0), dict(compile_calls=1)):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, 'exactly one hit'):
                self.run_check(**kwargs)


if __name__ == '__main__':
    unittest.main()
