from pathlib import Path
import tempfile
import unittest

import torch

from tplmachine.execution_plan import export_model


class OutputBoundaries(unittest.TestCase):
    def setUp(self):
        from fxbx import ExecutionFXB
        if not getattr(ExecutionFXB,'supports_output_boundaries',False):
            self.skipTest('Requires the v4 fxbX consumer')

    def test_metadata_only_replay_preserves_cpu_aliases_and_zero_extent(self):
        from fxbx import GraphFXB
        from fxbex.native_fxb import validate_native

        class Model(torch.nn.Module):
            def forward(self, value):
                return (value, value[:,1::2], value[:1].expand(3,-1), value.diagonal(),
                        value.repeat(0,1), torch.ops.aten.sym_is_contiguous.default(value))

        value=torch.randn(4,6)
        with tempfile.TemporaryDirectory() as path:
            output=Path(path)/'views.fxbx'
            receipt=export_model(Model(),(value,),output,region_fusion='off')
            self.assertEqual(receipt['execution_steps'],0)
            self.assertEqual(validate_native(output)['gates']['official_show'],'not_applicable')
            with GraphFXB(output) as session:
                x=value+7
                actual=session.predict((x,))
            expected=Model()(x)
            for result, reference in zip(actual[:-1],expected[:-1]):
                torch.testing.assert_close(result,reference,rtol=0,atol=0)
                self.assertEqual(result.stride(),reference.stride())
                self.assertEqual(result.storage_offset(),reference.storage_offset())
            for result in actual[:4]:
                self.assertIs(result.untyped_storage(),x.untyped_storage())
            self.assertIs(actual[-1],True)

    def test_scalar_is_read_from_each_request(self):
        from fxbx import GraphFXB

        class Model(torch.nn.Module):
            def forward(self, value):
                return torch.ops.aten._local_scalar_dense.default(value)

        with tempfile.TemporaryDirectory() as path:
            output=Path(path)/'scalar.fxbx'
            export_model(Model(),(torch.tensor(42),),output,region_fusion='off')
            with GraphFXB(output) as session:
                self.assertEqual(session.predict((torch.tensor(-7),)),(-7,))
                self.assertEqual(session.predict((torch.tensor(2**45),)),(2**45,))
