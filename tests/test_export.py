from types import SimpleNamespace
import unittest
from tplmachine.export import normalize_metadata_assertions
from tplmachine.io import InputError

class ExportTests(unittest.TestCase):
 def test_only_statically_true_metadata_assertions_are_removed(self):
  value=SimpleNamespace(shape=(2,8),stride=lambda:(8,1),dtype='bf16',device='cpu',layout='strided')
  source=SimpleNamespace(meta={'val':value})
  node=SimpleNamespace(target='aten._assert_tensor_metadata.default',name='check',args=(source,None,None,'bf16'),kwargs={'device':'cpu','layout':'strided'},users={})
  nodes=[node]
  graph=SimpleNamespace(nodes=nodes,erase_node=lambda n:nodes.remove(n),lint=lambda:None)
  module=SimpleNamespace(graph=graph,graph_module=SimpleNamespace(recompile=lambda:None))
  self.assertEqual(len(normalize_metadata_assertions(module)),1);self.assertFalse(nodes)
  nodes.append(node);node.kwargs={'dtype':'fp32'}
  with self.assertRaises(InputError):normalize_metadata_assertions(module)
  self.assertEqual(len(nodes),1)
