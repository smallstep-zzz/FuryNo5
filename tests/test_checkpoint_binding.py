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
    def test_listed_derived_parameters_ship_in_the_package_and_are_recorded(self):
        w = torch.randn(4, 4)
        save_file({'up.weight': w}, str(self.root / 'model.safetensors'))
        self.values = {'net.up_w': w.t().contiguous().bfloat16()}
        with self.assertRaises(ValueError):
            bind_original_checkpoint(self.plan(), self.values, self.checkpoint)
        plan, extra = bind_original_checkpoint(self.plan(), self.values, self.checkpoint, derived_parameters={'net.up_w'})
        self.assertTrue(plan['tensors']['p0']['package_tensor'])
        record = plan['source_metadata']['checkpoint']['package_tensors']
        self.assertEqual((record['targets'], record['derived_parameters']), (['net.up_w'], ['net.up_w']))

    def test_a_single_pytorch_checkpoint_binds_like_safetensors(self):
        q, k = torch.randn(4, 4), torch.randn(4, 4)
        torch.save({'enc.attention.query.weight': q, 'enc.attention.key.weight': k, 'head.bias': torch.zeros(4)},
                   self.root / 'model.ckpt')
        self.values = {'net.enc.q_proj.weight': q.bfloat16(), 'net.enc.k_proj.weight': k.bfloat16(),
                       'net.head.bias': torch.zeros(4, dtype=torch.bfloat16)}
        self.checkpoint['files'] = ['model.ckpt']
        plan, extra = bind_original_checkpoint(self.plan(), self.values, self.checkpoint)
        self.assertEqual(extra, {})
        self.assertEqual([s['target'] for s in plan['tensors'].values()],
                         ['enc.attention.query.weight', 'enc.attention.key.weight', 'head.bias'])
        self.assertTrue(all(s['checkpoint_dtype'] == 'float32' for s in plan['tensors'].values()))
        self.assertEqual(list(plan['source_metadata']['checkpoint']['files']), ['model.ckpt'])

    def test_a_pytorch_checkpoint_may_nest_its_state_dict_but_must_hold_only_tensors(self):
        from tplmachine.checkpoint_binding import torch_state_dict
        torch.save({'state_dict': {'w': torch.ones(2)}, 'epoch': 3}, self.root / 'nested.pt')
        self.assertEqual(list(torch_state_dict(self.root / 'nested.pt')), ['w'])
        torch.save({'w': torch.ones(2), 'step': 3}, self.root / 'mixed.pt')
        with self.assertRaises(ValueError):
            torch_state_dict(self.root / 'mixed.pt')

    def test_a_pytorch_checkpoint_must_be_a_single_file(self):
        torch.save({'head.bias': torch.zeros(4)}, self.root / 'model.ckpt')
        self.checkpoint['files'] = ['model.ckpt', 'model.safetensors']
        with self.assertRaises(ValueError):
            bind_original_checkpoint(self.plan(), self.values, self.checkpoint)

if __name__ == '__main__':
    unittest.main()


class ExactScalarDivision(unittest.TestCase):
    def test_direct_output_keeps_its_export_signature(self):
        from tplmachine.edf_export import bind_exported
        from tplmachine.exact_scalar_division import lower_exact_scalar_division

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.div.Scalar(x, -4)

        inputs = (torch.arange(8, dtype=torch.float32),)
        ep = torch.export.export(Model(), inputs, strict=False)
        name = ep.graph_signature.output_specs[0].arg.name
        self.assertEqual(len(lower_exact_scalar_division(ep)), 1)
        self.assertEqual(bind_exported(ep, inputs).contract['outputs'][0]['name'], name)
        torch.testing.assert_close(ep.module()(*inputs), Model()(*inputs), atol=0, rtol=0)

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
