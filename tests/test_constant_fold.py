"""Weight-only constant folding before coarse capture, and the process-tree compile guard."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(os.environ.get('FURY_TEST_TORCH') == '1', 'explicit Torch oracle opt-in')
class ConstantFold(unittest.TestCase):
    def model(self):
        import torch
        import torch.nn.functional as F

        class Model(torch.nn.Module):
            """Position math as SAM/CLIP encoders write it: resized per call, indexed by arange."""

            def __init__(self):
                super().__init__()
                torch.manual_seed(0)
                self.pos = torch.nn.Parameter(torch.randn(1, 3, 4, 4))
                self.rel = torch.nn.Parameter(torch.randn(7, 3))
                self.linear = torch.nn.Linear(3, 3)

            def forward(self, x):
                pos = F.interpolate(self.pos.float(), size=(8, 8), mode='bicubic', antialias=True,
                                    align_corners=False).permute(0, 2, 3, 1)
                coords = torch.arange(8)[:, None] - torch.arange(8)[None, :] + 7
                table = F.interpolate(self.rel.reshape(1, 7, 3).permute(0, 2, 1), size=15,
                                      mode='linear').reshape(3, 15).permute(1, 0)[coords.long()]
                y = self.linear(x + pos)
                return y + torch.einsum('bhwc,hkc->bhwk', y, table)[..., :3]
        return Model()

    def test_folded_program_is_bitwise_equal_and_drops_rejected_ops(self):
        import torch
        from tplmachine.constant_fold import fold_weight_constants
        model = self.model().eval().requires_grad_(False)
        x = torch.randn(1, 8, 8, 3)
        exported = torch.export.export(model, (x,), strict=False)
        program, report = fold_weight_constants(exported, (x,))
        ops = {str(n.target) for n in program.graph.nodes if n.op == 'call_function'}
        self.assertFalse(any('upsample' in op or 'arange' in op or 'index.Tensor' in op for op in ops), ops)
        self.assertEqual(len(report['folded']), 2)
        for value in (x, torch.randn(1, 8, 8, 3)):
            torch.testing.assert_close(program.module()(value), model(value), atol=0, rtol=0)
        # a weight read through layout ops only stays a parameter for the weight rules
        self.assertIn('linear.weight', dict(program.named_parameters()))
        self.assertNotIn('pos', dict(program.named_parameters()))

    def test_large_folds_stay_in_the_graph(self):
        import torch
        from tplmachine.constant_fold import fold_weight_constants
        model = self.model().eval().requires_grad_(False)
        x = torch.randn(1, 8, 8, 3)
        program, report = fold_weight_constants(torch.export.export(model, (x,), strict=False), (x,), max_bytes=16)
        self.assertEqual(report['folded'], [])
        self.assertEqual(len(report['kept_large']), 2)

    def test_capture_freezes_parameters_and_records_folds(self):
        import json
        import torch
        from tplmachine.coarse_build import capture_data
        from tplmachine.coarse_export import capture_stage
        model = self.model()  # requires_grad left on, as a loaded model has it
        cases = {'a': (torch.randn(1, 8, 8, 3),), 'b': (torch.randn(1, 8, 8, 3),)}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'captured'
            capture_stage(model, cases, root, fold_constants=True)
            contract, inputs, outputs = capture_data(root, torch)
            self.assertEqual(len(json.loads((root/'contract.json').read_text())['folded_constants']['folded']), 2)
            module = torch.export.load(root/'stage.pt2').module()
            for case in contract['cases']:
                torch.testing.assert_close(module(*inputs[case]), outputs[case][0], atol=0, rtol=0)
            self.assertFalse(any(p.requires_grad for p in module.parameters()))


@unittest.skipUnless(sys.platform.startswith('linux'), 'reads /proc')
class ProcessTreeGuard(unittest.TestCase):
    def test_child_in_its_own_session_counts_and_is_stopped(self):
        from tplmachine.compile_job import MEMORY_EXCEEDED, run_compiler
        # the child moves to a new session, as furiosa-tcc does, then holds ~200 MB
        child = ('import os,time; os.setsid(); b=bytearray(200*1024*1024); '
                 'b[::4096]=b"x"*len(b[::4096]); time.sleep(30)')
        parent = f'import subprocess,sys; subprocess.run([sys.executable,"-c",{child!r}])'
        with tempfile.TemporaryDirectory() as temp:
            with (Path(temp)/'log').open('wb') as log:
                code = run_compiler([sys.executable, '-c', parent], log=log, env=dict(os.environ), timeout=60,
                                    memory_limit=0, split_seconds=0, tree_memory_limit=100 * 1024**2)
            self.assertEqual(code, 1)
            self.assertIn(MEMORY_EXCEEDED, (Path(temp)/'log').read_text())
        leftover = subprocess.run(['pgrep', '-f', 'bytearray\\(200\\*1024'], capture_output=True, text=True).stdout
        self.assertEqual(leftover.strip(), '')

    def test_negative_limit_is_refused(self):
        from tplmachine.compile_job import run_compiler
        with self.assertRaises(ValueError):
            run_compiler(['true'], log=None, env={}, timeout=1, tree_memory_limit=-1)


if __name__ == '__main__':
    unittest.main()
