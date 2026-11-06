import json
from pathlib import Path
import tempfile
import unittest
from tplmachine.contracts import Registry,resolve_or_request,GAP_FIELDS
from tplmachine.io import InputError

class Contracts(unittest.TestCase):
 def test_gap_registration_and_resume_without_model_name_keys(self):
  with tempfile.TemporaryDirectory() as d:
   registry=Registry(Path(d)/'registry.json');contract={'operator':'sum','shape':[2,8],'dtype':'bfloat16','state':'stateless','stride':[8,1]}
   model={'nodes':[{'id':'layer.sum','contract':contract}]}
   def gap(node):
    r={k:{} for k in GAP_FIELDS};r.update(kind='registry_entry_missing',model='small-supported-model',revision='source-hash',location={'module':'layer','node':node['id'],'line':1},operator='aten.sum.dim_IntList',inputs=[contract],outputs=[{'shape':[2]}],reproducer='torch.sum(x,dim=-1)',fixture={'seed':42},oracle={'atol':.02,'rtol':.02},test_command=['python','-m','unittest','tests.test_contract_delivery'],resume_id='build-1',allowed_changes=['registry'],success={'numerical':True,'npu_trace':True});return r
   first=resolve_or_request(model,registry,'sdk2026.4',gap)
   self.assertEqual(first['status'],'needs_implementation')
   registry.register({'id':'sum-v1','contract':contract,'source_hash':'a'*64,'dependencies':[],
                      'compiler':'sdk2026.4','tests':['correctness-fixture'], 'evidence':{'numerical_passed':True},'unsupported':['mutation']})
   second=resolve_or_request(model,registry,'sdk2026.4',gap)
   self.assertEqual(second['status'],'ready');self.assertEqual(first['resume_id'],second['resume_id'])
   model['nodes'][0]['contract']=dict(contract,stride=[0,1]);self.assertEqual(resolve_or_request(model,registry,'sdk2026.4',gap)['status'],'needs_implementation')

class ModelIdentity(unittest.TestCase):
 def test_registry_state_does_not_change_model_resume_identity(self):
  from tplmachine.contracts import ModelSpec
  node={'id':'op','contract':{'kind':'sum'},'registered_implementations':[]}
  model=ModelSpec([node],source='generated',revision='same-source')
  before=model.identity;node['registered_implementations']=['sum-v1']
  self.assertEqual(before,model.identity)
