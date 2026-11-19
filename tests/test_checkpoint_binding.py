import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from tplmachine.checkpoint_binding import bind_original_checkpoint


def spec(name, value):
    return {'kind': 'parameter', 'target': name, 'shape': list(value.shape),
            'stride': list(value.stride()), 'dtype': str(value.dtype)}


class CheckpointBinding(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(); self.root = Path(self.dir.name)
        q, k = torch.randn(4, 4), torch.randn(4, 4)
        save_file({'enc.attention.query.weight': q, 'enc.attention.key.weight': k, 'head.bias': torch.zeros(4)},
                  str(self.root / 'model.safetensors'))
        # The module renamed the keys, wrapped the model and runs in BF16.
        self.values = {'net.enc.q_proj.weight': q.bfloat16(), 'net.enc.k_proj.weight': k.bfloat16(),
                       'net.head.bias': torch.zeros(4, dtype=torch.bfloat16)}
        self.checkpoint = {'repo': 'org/model', 'revision': 'a' * 40, 'root': self.root, 'files': ['model.safetensors']}

    def tearDown(self):
        self.dir.cleanup()

    def plan(self):
        return {'source_metadata': {'architecture': 'Wrap'},
                'tensors': {f'p{i}': spec(n, v) for i, (n, v) in enumerate(self.values.items())}}

    def test_targets_bind_to_equal_original_tensors_and_record_the_cast(self):
        plan, extra = bind_original_checkpoint(self.plan(), self.values, self.checkpoint)
        self.assertEqual(extra, {})
        self.assertEqual([s['target'] for s in plan['tensors'].values()],
                         ['enc.attention.query.weight', 'enc.attention.key.weight', 'head.bias'])
        self.assertTrue(all(s['checkpoint_dtype'] == 'float32' for s in plan['tensors'].values()))
        meta = plan['source_metadata']['checkpoint']
        self.assertEqual((meta['repo'], meta['revision'], list(meta['files'])), ('org/model', 'a' * 40, ['model.safetensors']))
        self.assertEqual(len(meta['files']['model.safetensors']), 64)

    def test_split_weights_bind_to_row_blocks_and_derived_buffers_ship_in_the_package(self):
        from safetensors.torch import load
        qkv = torch.randn(12, 4)
        save_file({'attn.in_proj_weight': qkv}, str(self.root / 'model.safetensors'))
        self.values = {'net.attn.q.weight': qkv[:4].bfloat16(), 'net.attn.v.weight': qkv[8:].bfloat16(),
                       'net.rotary.inv_freq': torch.arange(4, dtype=torch.float32)}
        plan = self.plan()
        plan['tensors']['p2']['kind'] = 'buffer'
        plan, extra = bind_original_checkpoint(plan, self.values, self.checkpoint)
        q, v, freq = plan['tensors'].values()
        self.assertEqual((q['target'], q['checkpoint_key'], q['checkpoint_slice']),
                         ('attn.in_proj_weight[0:4]', 'attn.in_proj_weight', [0, 4]))
        self.assertEqual((v['target'], v['checkpoint_slice'], v['checkpoint_dtype']), ('attn.in_proj_weight[8:12]', [8, 12], 'float32'))
        self.assertEqual((freq['target'], freq.get('package_tensor')), ('net.rotary.inv_freq', True))
        member = plan['source_metadata']['checkpoint']['package_tensors']
        self.assertEqual(member['targets'], ['net.rotary.inv_freq'])
        self.assertTrue(torch.equal(load(extra[member['member']])['net.rotary.inv_freq'], torch.arange(4.)))

    def test_transformed_weights_are_reported_not_guessed(self):
        self.values['net.enc.q_proj.weight'] = self.values['net.enc.q_proj.weight'].t().contiguous()
        with self.assertRaisesRegex(ValueError, 'no equal tensor'):
            bind_original_checkpoint(self.plan(), self.values, self.checkpoint)


if __name__ == '__main__':
    unittest.main()


class ExactScalarDivision(unittest.TestCase):
    def test_power_of_two_division_becomes_the_same_multiplication(self):
        from tplmachine.exact_scalar_division import lower_exact_scalar_division

        class M(torch.nn.Module):
            def forward(self, x):
                return (x / 1.0 + x / 4 + x / 3,)
        x = torch.randn(4, 8, dtype=torch.bfloat16)
        ep = torch.export.export(M(), (x,)).run_decompositions({})
        changed = lower_exact_scalar_division(ep)
        self.assertEqual(sorted(c['divisor'] for c in changed), [1.0, 4])
        ep.graph_module.recompile()
        self.assertTrue(torch.equal(ep.module()(x)[0], M()(x)[0]))
