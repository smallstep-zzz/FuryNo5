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
        plan = bind_original_checkpoint(self.plan(), self.values, self.checkpoint)
        self.assertEqual([s['target'] for s in plan['tensors'].values()],
                         ['enc.attention.query.weight', 'enc.attention.key.weight', 'head.bias'])
        self.assertTrue(all(s['checkpoint_dtype'] == 'float32' for s in plan['tensors'].values()))
        meta = plan['source_metadata']['checkpoint']
        self.assertEqual((meta['repo'], meta['revision'], list(meta['files'])), ('org/model', 'a' * 40, ['model.safetensors']))
        self.assertEqual(len(meta['files']['model.safetensors']), 64)

    def test_transformed_weights_are_reported_not_guessed(self):
        self.values['net.enc.q_proj.weight'] = self.values['net.enc.q_proj.weight'].t().contiguous()
        with self.assertRaisesRegex(ValueError, 'no equal tensor'):
            bind_original_checkpoint(self.plan(), self.values, self.checkpoint)


if __name__ == '__main__':
    unittest.main()
