"""Empty input removal preserves concat's separate output and layout."""
import unittest

try:
    import torch
except ImportError:
    torch = None

from tplmachine.graph_capture import elide_empty_concat_inputs


@unittest.skipIf(torch is None, 'optional PyTorch')
class EmptyConcat(unittest.TestCase):
    def test_proven_empty_slice_is_removed_without_aliasing_the_live_input(self):
        class Model(torch.nn.Module):
            def forward(self, boxes):
                return torch.cat((boxes, boxes[:, :0]), dim=1)

        boxes = torch.randn(1, 8, 4)
        args = (boxes,)
        ep = torch.export.export(Model(), args, strict=False)
        elide_empty_concat_inputs(ep)
        cat, = [node for node in ep.graph.nodes if node.target == torch.ops.aten.cat.default]
        self.assertEqual(len(cat.args[0]), 1)
        actual = ep.module()(*args)
        torch.testing.assert_close(actual, boxes, rtol=0, atol=0)
        self.assertEqual(actual.stride(), boxes.stride())
        self.assertNotEqual(actual.data_ptr(), boxes.data_ptr())
