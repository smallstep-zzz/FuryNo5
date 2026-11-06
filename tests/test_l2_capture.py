import unittest
import torch
from torch import nn
from tplmachine.research.l2_capture import module_fixture


class Gated(nn.Module):
    def __init__(self, activation=None, bias=False, residual=False):
        super().__init__()
        self.gate_proj = nn.Linear(4, 8, bias=bias)
        self.up_proj = nn.Linear(4, 8, bias=False)
        self.down_proj = nn.Linear(8, 4, bias=False)
        self.act_fn = activation if activation is not None else nn.SiLU()
        self.residual = residual

    def forward(self, x):
        y = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return y + x if self.residual else y


class ConvWrapper(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(4, 6, 3, padding=1, **kwargs)
        self.bn = nn.BatchNorm2d(6)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class L2CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(91)

    def capture(self, module, x):
        saved = {k: v.clone() for k, v in module.state_dict().items()}
        original = x.clone()
        output = module(x)
        result = module_fixture(module, (x,), output)
        torch.testing.assert_close(x, original, atol=0, rtol=0)
        for name, value in module.state_dict().items():
            torch.testing.assert_close(value, saved[name], atol=0, rtol=0)
        return result, output

    def test_gated_fp32_bf16_rank2_rank3(self):
        for dtype in (torch.float32, torch.bfloat16):
            for shape in ((3, 4), (2, 3, 4)):
                module = Gated().eval().to(dtype)
                x = torch.randn(shape, dtype=dtype)
                result, output = self.capture(module, x)
                self.assertIsNotNone(result)
                family, attrs, values, reference = result
                self.assertEqual(family, 'gated_mlp')
                self.assertEqual(attrs['rows'], x.numel() // 4)
                self.assertIs(values[1], module.gate_proj.weight)
                self.assertEqual(reference.shape, (x.numel() // 4, 4))
                torch.testing.assert_close(reference, output.reshape(-1, 4), atol=0, rtol=0)

    def test_conv_wrapper_and_sequential(self):
        for dtype in (torch.float32, torch.bfloat16):
            for module in (ConvWrapper(), nn.Sequential(nn.Conv2d(4, 6, 3, padding=1, bias=False), nn.BatchNorm2d(6), nn.ReLU())):
                module.eval().to(dtype)
                x = torch.randn(2, 4, 5, 7, dtype=dtype)
                result, output = self.capture(module, x)
                self.assertIsNotNone(result)
                family, attrs, values, reference = result
                self.assertEqual(family, 'conv_bn_relu')
                self.assertIs(values[0], x)
                self.assertIs(reference, output)
                self.assertEqual(attrs['out_channels'], 6)

    def test_gated_rejects_changed_semantics(self):
        x = torch.randn(3, 4)
        modules = [Gated(bias=True), Gated(nn.GELU()), Gated(residual=True)]
        extra = Gated()
        extra.norm = nn.Identity()
        modules.append(extra)
        for module in modules:
            with self.subTest(module=module):
                self.assertIsNone(module_fixture(module, (x,), module(x)))
        module = Gated()
        self.assertIsNone(module_fixture(module, (x,), module(x) + 1))
        self.assertIsNone(module_fixture(module, (x,), (module(x),)))

    def test_conv_rejects_training_and_geometry(self):
        x = torch.randn(2, 4, 5, 7)
        for module in (ConvWrapper(), ConvWrapper(groups=2).eval(), ConvWrapper(dilation=2).eval()):
            with self.subTest(module=module):
                self.assertIsNone(module_fixture(module, (x,), module(x)))
        module = ConvWrapper().eval()
        self.assertIsNone(module_fixture(module, (x,), module(x) + x[:, :1]))

class ReservoirIntegrationTests(unittest.TestCase):
    def test_real_forward_selected_whole_layers_keep_independent_references(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from tplmachine.research.model_rotation import extract
        from tplmachine.research.fixtures import load_fixture
        from tplmachine.io import read_json
        class Config:
            vocab_size=16
            def to_dict(self):return {'vocab_size':16}
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__();self.config=Config();self.embedding=nn.Embedding(16,4);self.mlp=Gated()
            def forward(self,input_ids,attention_mask):return self.mlp(self.embedding(input_ids))
        item={'repo':'test/whole-gated','loader':'text','split':'train','structure':'encoder','revision':'fixed','license':'mit','fixture_limit':24}
        with tempfile.TemporaryDirectory() as d,patch('tplmachine.research.model_rotation.load_model',return_value=Tiny()),patch('importlib.metadata.version',return_value='test'):
            out=extract(item,d,Path(d)/'cache');rows=[r for r in read_json(out/'fixtures.json') if r['contract']['family']=='gated_mlp']
            self.assertTrue(rows)
            self.assertEqual(read_json(out/'extraction.json')['failures'],0)
            for row in rows:
                self.assertFalse(row['contract']['precision']['allow_reduced_precision'])
                self.assertEqual(set(load_fixture(row['fixture'])['extras']),{'g','u','p','y'})
