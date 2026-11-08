import unittest
try:
 import torch
except ImportError:torch=None
from tplmachine.public_decompositions import embedding_as_index_select
@unittest.skipIf(torch is None,'PyTorch optional')
class EmbeddingTests(unittest.TestCase):
 def test_forward_values_shapes_dtypes_and_padding(self):
  weight=torch.arange(40,dtype=torch.float32).reshape(10,4)
  for dtype in (torch.int32,torch.int64):
   for ids in (torch.tensor(2,dtype=dtype),torch.tensor([0,2,2],dtype=dtype),torch.tensor([[0,2],[7,1]],dtype=dtype)):
    actual=embedding_as_index_select(weight,ids,padding_idx=0)
    self.assertTrue(torch.equal(actual,torch.nn.functional.embedding(ids,weight,padding_idx=0)))
 def test_autograd_is_rejected(self):
  with self.assertRaises(ValueError):embedding_as_index_select(torch.ones(10,4,requires_grad=True),torch.tensor([1]))
if __name__=='__main__':unittest.main()
