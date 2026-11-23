"""Small CPU semantic regressions; separate from NPU acceptance."""
import unittest
try:
    import torch
except ImportError:torch=None


@unittest.skipIf(torch is None,'optional Torch')
class CompositeNormalizationTests(unittest.TestCase):
    def test_rms_keeps_affine_before_bf16_rounding(self):
        from tplmachine.composite_normalization import normalize_composite_inference
        class M(torch.nn.Module):
            def forward(self,x,w):return torch.nn.functional.rms_norm(x,tuple(x.shape[-1:]),w,1e-5)
        for dt in (torch.float32,torch.bfloat16):
            for size in (8,128,1024):
                torch.manual_seed(size);x=torch.randn(2,size,dtype=dt);w=torch.randn(size,dtype=dt)
                ep=torch.export.export(M(),(x,w),strict=False)
                fixed=normalize_composite_inference(ep)
                self.assertFalse(any(n.target==torch.ops.aten.rms_norm.default for n in fixed.graph.nodes))
                torch.testing.assert_close(fixed.module()(x,w),M()(x,w),rtol=0,atol=0)

    def test_meshgrid_ij_xy_remain_value_and_stride_equivalent(self):
        from tplmachine.composite_normalization import normalize_composite_inference
        for indexing in ('ij','xy'):
            class M(torch.nn.Module):
                def forward(self,x,y):return torch.meshgrid(x,y,indexing=indexing)
            args=(torch.arange(3),torch.arange(5))
            ep=normalize_composite_inference(torch.export.export(M(),args,strict=False))
            for a,b in zip(ep.module()(*args),M()(*args)):
                torch.testing.assert_close(a,b,rtol=0,atol=0);self.assertEqual(a.stride(),b.stride())

    def test_checked_metadata_guard_with_missing_reverse_edge(self):
        from tplmachine.export import normalize_metadata_assertions
        class M(torch.nn.Module):
            def forward(self,x):return x+1
        x=torch.ones(2,4);ep=torch.export.export(M(),(x,),strict=False)
        graph=ep.graph;source=next(n for n in graph.nodes if n.op=='placeholder')
        with graph.inserting_before(next(n for n in graph.nodes if n.op=='output')):
            guard=graph.call_function(torch.ops.aten._assert_tensor_metadata.default,(source,),{'dtype':torch.float32})
        source.users.pop(guard)
        self.assertEqual(len(normalize_metadata_assertions(ep)),1)
        torch.testing.assert_close(ep.module()(x),x+1,rtol=0,atol=0)
