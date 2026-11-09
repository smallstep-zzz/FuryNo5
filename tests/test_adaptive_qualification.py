import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from tplmachine.io import write_json
from tplmachine.research.adaptive_sdk import qualified

class Qualification(unittest.TestCase):
 def test_shape_environment_source_and_actual_adoption_are_required(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'policy.json';case={'status':'adopt','family':'attention_qkv','shape':[1,16,64],'source':'v1','environment':'env1'}
   with patch('tplmachine.research.adaptive_sdk.source_identity',return_value='v1'),patch('tplmachine.research.portfolio_binding.observed_environment',return_value='env1'):
    write_json(p,{'cases':[case]});self.assertTrue(qualified(p,'attention_qkv',[1,16,64]));self.assertFalse(qualified(p,'attention_qkv',[1,64,64]))
    for change in ({'status':'hold'},{'source':'v2'},{'environment':'env2'}):
     write_json(p,{'cases':[dict(case,**change)]});self.assertFalse(qualified(p,'attention_qkv',[1,16,64]))
    p.unlink();self.assertFalse(qualified(p,'attention_qkv',[1,16,64]))

class ModelCases(unittest.TestCase):
 def test_hf_configs_produce_bounded_diverse_cases_without_weights(self):
  from tplmachine.research.adaptive_validation import candidates
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);wave=root/'waves/1';probe=wave/'models/id/cpu';probe.mkdir(parents=True)
   config=root/'config.json';write_json(config,{'hidden_size':16,'intermediate_size':32,'num_attention_heads':2,'hidden_act':'silu','layer_norm_eps':1e-5})
   write_json(probe/'prepared_probe.json',{'model':'fixture/model','source_config':{'path':str(config)}})
   rows=candidates(wave,3)
   self.assertEqual({r['family'] for r in rows},{'attention_qkv','residual_gated_mlp','residual_layer_norm'})
   self.assertTrue(all(r['model']=='fixture/model' for r in rows))

class Goals(unittest.TestCase):
 def test_stability_can_qualify_with_small_cost_but_not_accuracy_loss(self):
  from tplmachine.research.optimization_goals import decide
  r={'fresh_gates':True,'selection_quality':True,'worst_selected_ratio':1.01,'steps':{'fixed':{'returncode':0,'wall_s':10},'cached':{'returncode':0,'wall_s':10.5}}}
  self.assertTrue(decide(r,True)['eligible']);self.assertFalse(decide(r,False)['eligible'])
  self.assertFalse(decide(dict(r,fresh_gates=False),True)['eligible'])
  self.assertFalse(decide(dict(r,worst_selected_ratio=1.2),True)['eligible'])
