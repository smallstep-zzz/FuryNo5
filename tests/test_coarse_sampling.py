import unittest
import torch
try:
    import furiosa.torch
except ImportError:
    furiosa = None
from tplmachine.coarse_sampling import lower_coarse_spatial_sampling
from tplmachine.public_decompositions import inference_decompositions


@unittest.skipIf(furiosa is None, 'installed SDK needed for TclModule metadata')
class CoarseSamplingTests(unittest.TestCase):
    def test_strided_grid_operand_is_explicitly_packed(self):
        class Model(torch.nn.Module):
            def forward(self,x,g):
                return torch.nn.functional.grid_sample(x.transpose(2,3),g,align_corners=False).sigmoid()
        args=(torch.randn(1,2,4,5),torch.zeros(1,3,2,2))
        ep=torch.export.export(Model(),args,strict=False).run_decompositions(inference_decompositions())
        result,changes=lower_coarse_spatial_sampling(ep,args,inference_decompositions())
        self.assertEqual(len(changes),1)
        self.assertEqual(changes[0]['explicit_packing'],[True,False])
        self.assertTrue(any(str(n.target)=='furiosa.dfg.default' for n in result.graph.nodes))
        output=next(n for n in result.graph.nodes if n.op=='output').args[0][0].meta['val']
        self.assertEqual(tuple(output.shape),(1,2,3,2))
        self.assertEqual(output.dtype,torch.float32)

    def test_resize_stays_on_its_existing_route(self):
        class Model(torch.nn.Module):
            def forward(self,x):return torch.nn.functional.interpolate(x,size=(8,10),mode='nearest')
        args=(torch.randn(1,2,4,5),)
        ep=torch.export.export(Model(),args,strict=False).run_decompositions(inference_decompositions())
        result,changes=lower_coarse_spatial_sampling(ep,args,inference_decompositions())
        self.assertIs(result,ep);self.assertEqual(changes,[])
