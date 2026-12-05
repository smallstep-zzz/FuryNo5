"""Deserialized view metadata must retain the compiled replay contract."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

_path = Path(__file__).parent/'hardware/build_coarse_bundle.py'
_spec = importlib.util.spec_from_file_location('coarse_bundle_metadata_helpers',_path)
_helper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helper)


class CoarseBundleReuseTests(unittest.TestCase):
    def test_partial_bundle_requires_unchanged_source_policy_and_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root/'runnable'
            payload.write_bytes(b'recorded request')
            manifest = dict(schema='coarse-stage-bundle.v1', source_contract={'sha256':'frozen'},
                            sdk={'version':'tested'}, compiler_policy={'cpu_fallback':False},
                            files={'runnable':_helper.digest(payload)})
            (root/'stage.partial.json').write_text(json.dumps(manifest))
            path, loaded = _helper.load_reusable_bundle(root,manifest)
            self.assertEqual(path.name,'stage.partial.json')
            self.assertEqual(loaded,manifest)
            for field in ('source_contract','sdk','compiler_policy'):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError,'source, SDK or compiler policy'):
                    _helper.load_reusable_bundle(root,{**manifest,field:{'changed':True}})
            payload.write_bytes(b'changed request')
            with self.assertRaisesRegex(ValueError,'payload changed'):
                _helper.load_reusable_bundle(root,manifest)


@unittest.skipUnless(os.environ.get('FURY_TEST_TORCH') == '1', 'explicit Torch oracle opt-in')
class CoarseBundleMetadataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        import torch
        torch.set_num_threads(2)

    def export_reload(self,model,x):
        exported = torch.export.export(model.eval(),(x,),strict=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.pt2'
            torch.export.save(exported,path)
            loaded = torch.export.load(path)
        return exported,loaded

    def test_slice_offsets_are_recomputed_from_graph_without_changing_outputs(self):
        class Slice(torch.nn.Module):
            def forward(self,x):
                return x[:,2:4,:]*2

        x = torch.arange(32,dtype=torch.float32).reshape(1,4,8)
        original,loaded = self.export_reload(Slice(),x)
        expected = {n.name:_helper.tensor_spec(n.meta['val']) for n in original.graph.nodes
                    if isinstance(n.meta.get('val'),torch.Tensor)}
        result = _helper.refresh_prepared_metadata(loaded,[_helper.tensor_spec(x)])
        actual = {n.name:_helper.tensor_spec(n.meta['val']) for n in loaded.graph.nodes
                  if isinstance(n.meta.get('val'),torch.Tensor)}
        self.assertEqual(actual,expected)
        self.assertFalse(result['real_tensor_execution'])
        self.assertFalse(result['replay_key_relaxation'])
        torch.testing.assert_close(loaded.module()(x),original.module()(x),atol=0,rtol=0)

    def test_saved_input_stride_mismatch_rejects_and_rolls_back(self):
        class Add(torch.nn.Module):
            def forward(self,x):
                return x+1

        x = torch.zeros(2,4)
        _,loaded = self.export_reload(Add(),x)
        values = {n.name:id(n.meta.get('val')) for n in loaded.graph.nodes}
        wrong = _helper.tensor_spec(x)
        wrong['stride'] = [5,1]
        with self.assertRaisesRegex(ValueError,'saved input ABI'):
            _helper.refresh_prepared_metadata(loaded,[wrong])
        self.assertEqual(values,{n.name:id(n.meta.get('val')) for n in loaded.graph.nodes})

    def test_nonoffset_output_metadata_drift_is_rejected(self):
        class Transpose(torch.nn.Module):
            def forward(self,x):
                return x.transpose(1,2)

        x = torch.zeros(1,4,8)
        _,loaded = self.export_reload(Transpose(),x)
        node = next(n for n in loaded.graph.nodes if n.op == 'call_function')
        value = node.meta['val']
        self.assertFalse(value.is_contiguous())
        with value.fake_mode:
            node.meta['val'] = value.contiguous()
        changed = node.meta['val']
        old_fallback = value.fake_mode.allow_fallback_kernels
        with self.assertRaisesRegex(ValueError,'non-offset tensor ABI'):
            _helper.refresh_prepared_metadata(loaded,[_helper.tensor_spec(x)])
        self.assertIs(node.meta['val'],changed)
        self.assertEqual(value.fake_mode.allow_fallback_kernels,old_fallback)


    def test_size_one_axis_stride_difference_keeps_recorded_abi(self):
        import torch

        class Expand(torch.nn.Module):
            def forward(self,x):
                return x.expand(1,4,8)

        x = torch.zeros(1,4,8)
        _,loaded = self.export_reload(Expand(),x)
        node = next(n for n in loaded.graph.nodes if n.op == 'call_function')
        recorded = node.meta['val']
        with recorded.fake_mode:
            node.meta['val'] = torch.empty_strided(recorded.shape,(999,*recorded.stride()[1:]),dtype=recorded.dtype)
        before = tuple(node.meta['val'].stride())
        _helper.refresh_prepared_metadata(loaded,[_helper.tensor_spec(x)])
        self.assertEqual(tuple(node.meta['val'].stride()),before)


if __name__ == '__main__':
    unittest.main()
