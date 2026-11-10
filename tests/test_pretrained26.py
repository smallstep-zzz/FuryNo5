import tempfile
import unittest
import threading
import time
from pathlib import Path
from unittest.mock import patch
from tplmachine.research.pretrained26 import MODELS, STAGES, bind_host_controls, weight_selection
from tplmachine.io import InputError


class FixedModelTests(unittest.TestCase):
    def test_optional_library_absence_is_recorded_without_blocking_other_models(self):
        from importlib.metadata import PackageNotFoundError
        from tplmachine.research.model_rotation import _library_versions
        def version(name):
            if name=='diffusers':raise PackageNotFoundError(name)
            return 'recorded-version'
        with patch('importlib.metadata.version',side_effect=version):
            versions=_library_versions()
        self.assertIsNone(versions['diffusers'])
        self.assertEqual(versions['torch'],'recorded-version')

    def test_exact_count_order_and_priorities(self):
        self.assertEqual(len(MODELS),26)
        self.assertEqual(len({v[2] for v in MODELS}),26)
        self.assertEqual([sum(v[0]==p for v in MODELS) for p in ('P1','P2','P3')],[13,9,4])
        self.assertEqual(MODELS[0][2],'HuggingFaceTB/SmolLM2-360M-Instruct')
        self.assertEqual(MODELS[-1][2],'stabilityai/TripoSR')
        self.assertIn('NPU_WHOLE_MODEL_VALIDATED',STAGES)

    def test_weight_format_and_all_shards(self):
        self.assertEqual(weight_selection(['model.safetensors','pytorch_model.bin'],''),['model.safetensors'])
        self.assertEqual(weight_selection(['transformer/a.safetensors','transformer/b.safetensors'],
            'transformer/',{'weight_map':{'x':'a.safetensors','y':'b.safetensors'}}),
            ['transformer/a.safetensors','transformer/b.safetensors'])
        with self.assertRaises(InputError):
            weight_selection(['a.safetensors'],'',{'weight_map':{'x':'missing.safetensors'}})

    def test_export_preserves_host_controls_without_fake_tensor_inputs(self):
        try:
            import torch
            from transformers import PretrainedConfig
        except ImportError:
            self.skipTest('optional torch/transformers unavailable')
        from tplmachine.research.fullmodel import export_model
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.weight=torch.nn.Parameter(torch.tensor([2.]))
                self.config=PretrainedConfig()
            def forward(self,x,use_cache=True):
                return x*self.weight+(1 if use_cache else 0)
        model=Tiny().eval();inputs={'x':torch.tensor([3.]),'use_cache':False}
        bound=bind_host_controls(model,inputs)
        self.assertTrue(torch.equal(bound(x=inputs['x']),model(**inputs)))
        with tempfile.TemporaryDirectory() as temp, patch('tplmachine.research.storage.admit'):
            root=export_model(bound,{'x':inputs['x']},Path(temp)/'full',{'weights_origin':'test_only_initialized'})
            data=torch.load(root/'fixture.pt',weights_only=True)
            ep=torch.export.load(root/'model.pt2')
            got=ep.module()(*data['args'])
            self.assertTrue(torch.equal(got[0],data['reference'][0]))

    def test_injected_pretrained_input_path_keeps_requested_lengths(self):
        try:
            import torch
            from transformers import PretrainedConfig
        except ImportError:
            self.skipTest('optional torch/transformers unavailable')
        from tplmachine.research.model_rotation import extract
        from tplmachine.io import read_json
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.embedding=torch.nn.Embedding(8,4);self.linear=torch.nn.Linear(4,4)
                self.config=PretrainedConfig(vocab_size=8)
            def forward(self,input_ids,attention_mask=None):return self.linear(self.embedding(input_ids))
        calls=[]
        def builder(dtype,size,batch):
            calls.append(size)
            return {'input_ids':torch.zeros(batch,size,dtype=torch.int64)}
        item={'repo':'unit/initialized-test-only','loader':'text','structure':'encoder','split':'train',
              'input_lengths':[16,64,128],'cpu_threads':1,'weights_origin':'initialized_unit_test'}
        with tempfile.TemporaryDirectory() as temp, \
             patch('tplmachine.research.model_rotation.admit'), \
             patch.dict('os.environ',{'TPL_BULK_DATA_ROOT':str(Path(temp)/'bulk')}):
            out=extract(item,temp,temp,model_override=Tiny(),input_builder=builder)
            self.assertEqual(set(calls),{16,64,128})
            self.assertTrue(read_json(out/'fixtures.json'))

    def test_two_cpu_models_finish_before_any_npu_measurement(self):
        from tplmachine.research.pretrained26 import run
        from tplmachine.research.collection_cache import ModelCache
        from tplmachine.io import read_json,write_json,file_digest
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'next';root.mkdir()
            items=[{'repo':'unit/model'+str(i),'revision':'test','admission':'allowed',
                    'split':'train','priority':'P1','previously_seen':False,
                    'structure':'cnn','expected_download_bytes':10} for i in range(2)]
            state={'active':0,'peak':0,'finished':0,'npu_calls':0};lock=threading.Lock()
            class Queue:
                def __init__(self,*args,**kwargs):pass
                def __enter__(self):return self
                def __exit__(self,*args):pass
                def activate(self,item):return {'returncode':0}
                def cache_for(self,item):return ModelCache(root/'test_slots'/item['repo'].replace('/','--'))
                def wait_for_downloads(self):pass
                def consumed(self,item):pass
            def prepare(command,log,**kwargs):
                with lock:
                    state['active']+=1;state['peak']=max(state['peak'],state['active'])
                out=Path(log).parent;item=read_json(out/'request.json')
                fixture=out/'fixture.pt';fixture.write_bytes(b'unit-test-only')
                write_json(out/'fixtures.json',[{'query_id':item['repo'],'model':item['repo'],'split':'train',
                    'fixture':str(fixture),'fixture_sha256':file_digest(fixture)}])
                write_json(out/'support_gaps.json',[])
                write_json(out/'cpu_validation.json',{'model':item['repo'],'stages':dict.fromkeys(STAGES,'not_attempted')})
                time.sleep(.03)
                with lock:state['active']-=1;state['finished']+=1
                return {'returncode':0,'status':'test_only'}
            def measure(fixtures,destination,config,**kwargs):
                self.assertEqual(state['active'],0)
                self.assertEqual(state['finished'],2)
                self.assertEqual(config['device_batch_jobs'],1)
                state['npu_calls']+=1
                write_json(destination/'pretrained26-result.json',{'remaining':0})
                for target in config['model_roots'].values():write_json(Path(target)/'pretrained26-result.json',{'remaining':0})
                return [],[]  # no fabricated NPU success or training labels
            with patch.dict('os.environ',{'TPL_BULK_DATA_ROOT':str(root/'bulk')}), \
                 patch('tplmachine.research.pretrained26.plan',return_value={'models':items}), \
                 patch('tplmachine.research.pretrained26.assets'), \
                 patch('tplmachine.research.pretrained26.memory_budget',return_value={'available_bytes':2**40,'reserve_bytes':0}), \
                 patch('tplmachine.research.pretrained26.observe',side_effect=prepare), \
                 patch('tplmachine.research.prefetch.DownloadQueue',Queue), \
                 patch('tplmachine.research.backend.scope',return_value={}), \
                 patch('tplmachine.research.pipeline.candidate_jobs',side_effect=lambda w,*args:[{'candidate_id':w['query_id'],'plan':{}}]), \
                 patch('tplmachine.research.pipeline.run_queries',side_effect=measure):
                self.assertEqual(run(root,Path(temp)/'prior'),0)
            self.assertEqual(state['peak'],2)
            self.assertEqual(state['npu_calls'],1)
