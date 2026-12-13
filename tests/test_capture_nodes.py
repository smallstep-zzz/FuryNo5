import json
import tempfile
import unittest
from pathlib import Path

import torch


class CaptureNodesTests(unittest.TestCase):
    def test_capture_writes_node_list_matching_the_exported_graph(self):
        from furyno5.coarse_export import capture_stage
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
        x = torch.randn(1, 4)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'captured'
            capture_stage(model, {'a': (x,), 'b': (torch.randn(1, 4),)}, out)
            nodes = json.loads((out / 'nodes.json').read_text())
            exported = torch.export.load(out / 'stage.pt2')
            expected = [n.name for n in exported.module().graph.nodes if n.op in ('call_function', 'call_method')]
            self.assertEqual([n['name'] for n in nodes], expected)
            self.assertTrue(all('modules' in n for n in nodes))


if __name__ == '__main__':
    unittest.main()
