"""Failure labels are pointers from retained logs, never proof of the offending operation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tplmachine.compile_failure import UNCLASSIFIED, classify, excerpt
from tplmachine.coarse_adaptive import run_adaptive

PANIC = "UnsupportedOpError: failed to compile\nFailed to deserialize cached output: InvalidTagEncoding(2)"
EXPLOSION = "compile error: memory explosion ([267, 216, 219], [120, 78, 267] -> [216, 219, 120, 78])"
AXIS = "assertion: self.write.input().shape tags differ from output.shape tags"
GUARD = "Compilation failed: compile memory budget exceeded (cgroup 2 >= 1 bytes)"


class Classify(unittest.TestCase):
    def test_each_known_failure_gets_its_label(self):
        for text, label in ((PANIC, 'cache_panic'), (EXPLOSION, 'memory_explosion'),
                            (AXIS, 'axis_order'), (GUARD, 'memory_guard')):
            with self.subTest(label=label):
                self.assertEqual(classify(text)[0], label)

    def test_cache_panic_wins_over_the_wrapping_unsupported_op(self):
        self.assertEqual(classify(PANIC), ['cache_panic', 'unsupported_op'])

    def test_unknown_text_is_not_guessed(self):
        self.assertEqual(classify('something else failed'), [UNCLASSIFIED])
        self.assertEqual(excerpt('something else failed', UNCLASSIFIED), '')

    def test_excerpt_is_the_matching_line_only(self):
        self.assertEqual(excerpt('noise\n' + EXPLOSION + '\nmore', 'memory_explosion'), EXPLOSION)


class AdaptiveRecordsFailure(unittest.TestCase):
    def test_attempt_and_result_carry_the_failure_class(self):
        nodes = [dict(name=f'n{i}', modules=['', 'net', f'net.b{i // 2}']) for i in range(4)]
        names = [n['name'] for n in nodes]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); capture = root/'capture'; capture.mkdir()
            (capture/'stage.pt2').write_bytes(b'graph')
            (capture/'contract.json').write_text(json.dumps({'stage.pt2_sha256': hashlib.sha256(b'graph').hexdigest()}))

            def explode(argv, log=None, **kwargs):
                out = Path(argv[argv.index('--output')+1]); out.mkdir()
                log.write(EXPLOSION.encode())
                (out/'result.json').write_text(json.dumps({'status': 'compile:unit0_failed', 'error_type': 'UnsupportedOpError'}))
                (out/'stage.partial.json').write_text(json.dumps({'source_regions': {'unit0': names}}))
                return 1
            self.assertEqual(run_adaptive(capture, root/'out', ['builder'], nodes=nodes, runner=explode, split_budget=0), 1)
            result = json.loads((root/'out/result.json').read_text())
            self.assertEqual(result['failure_counts'], {'memory_explosion': 1})
            self.assertEqual(result['last_failure']['failure_class'], 'memory_explosion')
            self.assertEqual(result['last_failure']['error_excerpt'], EXPLOSION)
            history = json.loads((root/'out/history.json').read_text())
            self.assertEqual(history['attempts'][0]['failure_class'], 'memory_explosion')


class CaptureFailure(unittest.TestCase):
    def test_capture_error_is_recorded_before_it_propagates(self):
        from unittest.mock import patch
        from tplmachine.coarse_export import build_whole
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/'out'
            with patch('tplmachine.coarse_export.capture_stage', side_effect=RuntimeError('mat1 and mat2 must have the same dtype')):
                with self.assertRaises(RuntimeError):
                    build_whole(None, {}, out, bf16_parameter_casts=False)
            record = json.loads((out/'capture_failure.json').read_text())
            self.assertEqual(record['status'], 'capture_failed')
            self.assertIn('same dtype', record['error'])


class PerJobCache(unittest.TestCase):
    def test_build_whole_hands_the_worker_a_cache_inside_the_job_output(self):
        from unittest.mock import patch
        from tplmachine.coarse_export import build_whole
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/'out'
            with patch('tplmachine.coarse_export.capture_stage'), \
                    patch('tplmachine.coarse_adaptive.run_adaptive', return_value=0) as run:
                build_whole(None, {}, out, bf16_parameter_casts=False, memory_limit=1)
            command = run.call_args.args[2]
            self.assertEqual(command[command.index('--compile-cache')+1], str(out/'.compile_cache'))


if __name__ == '__main__':
    unittest.main()
