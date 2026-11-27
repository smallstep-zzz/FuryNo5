from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import sys

from tplmachine.inspector.catalog import Catalog,context_text
from tplmachine.inspector.context import compact
from tplmachine.inspector.worker import trace_summary, predict_trace_plan, check_runtime_requirements
from tplmachine.inspector.server import worker_runtime


def fixture(path,mutate=None,source_text=None):
    records=[dict(key=name,path='edfs/'+name+'.runnable',sha256=letter*64,args={'nodes':[]})
             for name,letter in (('k0','a'),('k1','b'))]
    dispatch={'schema':'coarse-dispatch.v1','input_count':1,'instructions':[
        dict(name='x',op='placeholder',index=0),
        dict(name='a',op='call_module',target='u0',args={'tuple':[{'ref':'x'}]}),
        dict(name='g0',op='getitem',container={'ref':'a'},index=0),
        dict(name='b',op='call_module',target='u1',args={'tuple':[{'ref':'g0'}]}),
        dict(name='output',op='output',value={'ref':'b'})]}
    regions={'schema':'furyno5.macro-regions.v1','source_export_sha256':'e'*64,
             'operation_ids':['first','second'],'profile_prefix':'npu_graph::fixture::coarse::',
             'units':{name:{'scope':scope,'nodes':[{'name':op,'target':'aten.relu.default','op':'call_function','inputs':[]}]}
                      for name,scope,op in (('u0','complete first branch','first'),('u1','complete second branch','second'))}}
    data={'coarse/dispatch.json':dispatch,'coarse/regions.json':regions,
          **{'coarse/units/'+str(i)+'/execution_plan.json':{'steps':[record]} for i,record in enumerate(records)},
          'execution_plan.json':{'format':'sdk-runnable','steps':deepcopy(records)}}
    if source_text:
        source_sha=sha256(source_text.encode()).hexdigest()
        regions['units']['u0']['tcl_member']='public-tcl/u0.json'
        data['coarse/public-tcl/u0.json']={'schema':'furyno5.public-tcl-inputs.v1',
            'runnable_sha256':'a'*64,'prepared_sha256':'1'*64,
            'source_scope':'public helper definitions; native graph operations are separate',
            'sources':[{'sha256':source_sha,'source':source_text}]}
    if mutate:mutate(data)
    encoded={name:json.dumps(value).encode() for name,value in data.items()}
    units={name:{'prepared':f'units/{i}/prepared.pt2','capture':f'units/{i}'} for i,name in enumerate(('u0','u1'))}
    if source_text:units['u0']['rewrites']={'convolutions':[],'pools':[{'tcl_sha256':source_sha}],'scalars':[]}
    files={name.removeprefix('coarse/'):sha256(value).hexdigest() for name,value in encoded.items() if name.startswith('coarse/')}
    files.update({f'units/{i}/prepared.pt2':str(i+1)*64 for i in range(2)})
    stage={'schema':'coarse-stage-bundle.v1','dispatch':'dispatch.json','units':units,'files':files,
           'source_contract':{'stage.pt2_sha256':'e'*64}}
    encoded['coarse/stage.json']=json.dumps(stage).encode()
    outer={'files':{name:{'sha256':sha256(value).hexdigest()} for name,value in encoded.items()}}
    outer['files'].update({'coarse/'+name:{'sha256':checksum} for name,checksum in files.items() if name.endswith('.pt2')})
    with zipfile.ZipFile(path,'w') as archive:
        for name,value in encoded.items():archive.writestr(name,value)
        archive.writestr('manifest.json',json.dumps(outer))


class MacroTests(unittest.TestCase):
    def test_adapter_versions_are_checked_before_sdk_and_model_load(self):
        with self.assertRaisesRegex(ValueError,'transformers requires 5.20.2, installed 4.40.2'):
            check_runtime_requirements({'packages':{'transformers':'5.20.2'}},lambda name:'4.40.2')
        self.assertEqual(check_runtime_requirements({'packages':{'transformers':'5.20.2'}},lambda name:'5.20.2')['status'],'matched')
        self.assertEqual(check_runtime_requirements(None)['status'],'not_declared')

    def test_native_predict_plan_attributes_embedded_logical_steps(self):
        component={'kind':'execution-plan','entries':{'forward':{'steps':[{'kernel':'a'},{'kernel':'b'}]}},
                   'kernels':{'a':{},'b':{'execution_kind':'static_prepare'}}}
        plan=predict_trace_plan(component,'forward')
        self.assertEqual(len(plan['steps']),2)
        events=[dict(name='npu0::Task::execution_plan::forward::0::a',ph='X',ts=0,dur=10)]
        self.assertEqual(trace_summary(events,plan['steps'])['steps'][0]['npu_task_events'],1)
        self.assertEqual(plan['kernels']['b']['execution_kind'],'static_prepare')

    def test_only_host_profiles_pin_a_valid_existing_sdk_runtime(self):
        self.assertEqual(worker_runtime(sys.executable,None),(sys.executable,None))
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(worker_runtime('default',{'runtime':{'python':sys.executable,'pythonpath':[directory]}}),
                             (sys.executable,directory))
            for runtime in ({'python':'relative-python'},{'python':directory},
                            {'python':sys.executable,'pythonpath':'/untrusted/string'},
                            {'python':sys.executable,'pythonpath':['relative']}):
                with self.subTest(runtime=runtime),self.assertRaises(ValueError):
                    worker_runtime('default',{'runtime':runtime})

    def inspect(self,mutate=None,source_text=None):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.fxbx';fixture(path,mutate,source_text)
            catalog=Catalog([path]);return catalog.inspect(next(iter(catalog.paths)))

    def test_live_values_define_order_edges_and_compact_context(self):
        model=self.inspect();component=model['components'][0];entry=component['entries']['forward']
        self.assertEqual(entry['edges'],[{'source':'0','target':'1','tensor':'g0'}])
        self.assertEqual([s['scope'] for s in entry['steps']],['complete first branch','complete second branch'])
        context=compact(context_text(model,'model','forward','1'),model)
        self.assertEqual(context['graph']['count_scope'],'recorded_macro_dispatch')
        self.assertLessEqual(len(json.dumps(context,separators=(',',':')).encode()),1400)

    def test_stale_kernel_or_invented_order_falls_back_to_templates(self):
        def wrong_key(data):data['coarse/units/0/execution_plan.json']['steps'][0]['sha256']='f'*64
        def wrong_order(data):data['coarse/dispatch.json']['instructions'][1]['args']={'tuple':[{'ref':'b'}]}
        def overlap(data):data['coarse/regions.json']['units']['u1']['nodes'][0]['name']='first'
        def tensor_math(data):data['coarse/dispatch.json']['instructions'][2]['op']='call_function'
        for mutate in (wrong_key,wrong_order,overlap,tensor_math):
            with self.subTest(mutate=mutate.__name__):
                component=self.inspect(mutate)['components'][0]
                self.assertNotIn('forward',component['entries'])
                self.assertIn('rejected',component['entries']['compile requests']['note'])

    def test_unique_recorded_markers_attribute_only_their_own_tasks(self):
        component=self.inspect()['components'][0];steps=component['entries']['forward']['steps']
        plan=predict_trace_plan(component,'forward')
        self.assertEqual(len(plan['steps']),2)
        self.assertEqual(predict_trace_plan(component,'compile requests')['steps'],[])
        marker=steps[0]['trace_marker']+'123::execution-4'
        events=[dict(name='npu0::Task::'+marker,ph='X',ts=0,dur=10),
                dict(name='npu0::Task::'+marker,ph='X',ts=2,dur=9),
                dict(name=marker,ph='X',ts=0,dur=1),
                dict(name='npu0::Task::unrelated',ph='X',ts=0,dur=50)]
        result=trace_summary(events,plan['steps'])
        self.assertEqual(result['steps'][0]['device_union_us'],11)
        self.assertEqual(result['steps'][0]['npu_task_events'],2)
        self.assertIsNone(result['steps'][1]['device_union_us'])

    def test_public_helper_sources_need_matching_runnable_and_rewrite_hashes(self):
        source='def helper(p: [N]/f32) -> [N]/f32:\n    return p\n'
        component=self.inspect(source_text=source)['components'][0]
        tcl=component['kernels']['k0']['tcl']
        self.assertIn(source,tcl['text']);self.assertIn('native graph',tcl['source_scope'])
        def wrong_source(data):data['coarse/public-tcl/u0.json']['sources'][0]['source']='changed source'
        def wrong_runnable(data):data['coarse/public-tcl/u0.json']['runnable_sha256']='f'*64
        for mutate in (wrong_source,wrong_runnable):
            with self.subTest(mutate=mutate.__name__):
                component=self.inspect(mutate,source_text=source)['components'][0]
                self.assertNotIn('forward',component['entries'])
