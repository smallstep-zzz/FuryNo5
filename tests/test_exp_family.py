import math
import unittest
from tplmachine.exp_family import RESEARCH_ONLY, TOLERANCES, attributes, public_probe_sources, cpu_exp_candidate


class ExpFamilyAttributes(unittest.TestCase):
    def test_research_status_and_prior_strict_tolerances_do_not_relax(self):
        self.assertTrue(RESEARCH_ONLY)
        self.assertEqual(TOLERANCES['float32'], {'atol': 0., 'rtol': 3e-5})
        self.assertEqual(TOLERANCES['bfloat16'], {'atol': 0., 'rtol': .01})

    def test_softplus_beta_threshold_are_explicit_and_never_ignored(self):
        self.assertEqual(attributes('exp'), {})
        self.assertEqual(attributes('softplus'), {'beta': 1., 'threshold': 20.})
        self.assertEqual(attributes('softplus', {'beta': .5, 'threshold': 10}), {'beta': .5, 'threshold': 10.})
        self.assertEqual(attributes('softplus', {'beta': 2., 'threshold': -1}), {'beta': 2., 'threshold': -1.})
        for operation, attrs in (('exp', {'dtype': 'float32'}), ('log1p', {}),
                ('softplus', {'beta': 0}), ('softplus', {'beta': True}),
                ('softplus', {'beta': float('inf')}), ('softplus', {'threshold': float('nan')}),
                ('softplus', {'threshold': None}), ('softplus', {'unknown': 1})):
            with self.assertRaises(ValueError):attributes(operation, attrs)

    def test_probe_resource_guard_fails_before_optional_sdk_import(self):
        for size in (True, 0, 15, 65537, 16.):
            with self.assertRaises(ValueError):public_probe_sources(size)



class ExpBitsCPUResearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:import torch
        except ImportError:raise unittest.SkipTest('optional CPU PyTorch')
        cls.torch=torch

    def test_single_mantissa_research_keeps_nonzero_tail_but_is_not_qualified(self):
        torch=self.torch
        q=torch.arange(4097,dtype=torch.float64)
        center=((q+.5).log()-149*math.log(2.)).float()
        values=torch.stack((torch.nextafter(center,torch.full_like(center,-math.inf)),center,
                            torch.nextafter(center,torch.full_like(center,math.inf))),1).flatten()
        actual=cpu_exp_candidate(values);expected=torch.exp(values)
        self.assertEqual(actual.dtype,torch.float32)
        self.assertEqual(actual.shape,values.shape)
        self.assertFalse(bool(((expected>0)&(actual==0)).any()))
        # Its half-boundary rounding is profile dependent and has failed the
        # device gate. The production metadata API must continue rejecting it.
        from tplmachine.exp_family import validate_exp_family
        with self.assertRaises(ValueError):validate_exp_family([{'shape':[len(values)],'stride':[1],'dtype':'float32'}],{'operation':'exp','strategy':'ve'})

    def test_all_bf16_patterns_keep_subnormal_nonzeros_and_special_classes(self):
        torch=self.torch
        values=torch.arange(-32768,32768,dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        expected=torch.exp(values);actual=cpu_exp_candidate(values)
        torch.testing.assert_close(actual,expected,equal_nan=True,**TOLERANCES['bfloat16'])
        self.assertEqual(int(((expected>0)&(actual==0)).sum()),0)
        self.assertFalse(bool(torch.signbit(actual[expected==0]).any()))


    def test_double_float_research_rounds_subnormal_only_once(self):
        from tplmachine.exp_family import cpu_exp_double_candidate
        torch=self.torch
        q=torch.arange(33335,dtype=torch.float64)
        c=((q+.5).log()-149*math.log(2.)).float()
        x=torch.stack((torch.nextafter(c,torch.full_like(c,-math.inf)),c,
                       torch.nextafter(c,torch.full_like(c,math.inf))),1).flatten()
        # Different host Torch exp vector profiles need not share small-tail
        # rounding. The independent double oracle establishes this CPU recipe.
        expected=torch.exp(x.double()).float()
        self.assertTrue(bool((cpu_exp_double_candidate(x).view(torch.int32)==expected.view(torch.int32)).all()))


    def test_softplus_user_tolerance_is_explicit_and_does_not_authorize_ftz(self):
        from tplmachine.exp_family import softplus_gate
        torch=self.torch
        unit=2**-149
        reference=torch.tensor([0.,0.])
        math=torch.tensor([unit,unit])
        actual=torch.tensor([unit,4*unit])
        gate=softplus_gate(actual,reference,math)
        self.assertFalse(gate['original_strict_passed'])
        self.assertTrue(gate['user_tolerance_passed'])
        self.assertEqual(gate['max_tiny_absolute_minimum_f32_units'],4)
        self.assertEqual(gate['mathematical_nonzero_flushed'],0)
        self.assertFalse(softplus_gate(torch.tensor([unit]),reference[:1],torch.zeros(1))['user_tolerance_passed'])
        self.assertTrue(softplus_gate(torch.zeros(1),reference[:1],torch.zeros(1))['user_tolerance_passed'])
        for value in (0.,5*unit,-unit,-0.,float('inf'),float('nan')):
            gate=softplus_gate(torch.tensor([value]),reference[:1],math[:1])
            self.assertFalse(gate['user_tolerance_passed'])
            import json
            json.dumps(gate,allow_nan=False)


class ExpQualifiedMetadata(unittest.TestCase):
    def test_bf16_admission_is_pure_and_dense_rank_bounded(self):
        from tplmachine.exp_family import validate_exp_family
        for shape in ([16], [1,16,64], [1,1,2,2,4]):
            stride=[math.prod(shape[i+1:]) for i in range(len(shape))]
            self.assertEqual(validate_exp_family([{'shape':shape,'stride':stride,'dtype':'bfloat16'}],{'operation':'exp'})['shape'],tuple(shape))
        self.assertEqual(validate_exp_family([{'shape':[1,16,64],'stride':[1024,64,1],'dtype':'float32'}],{'operation':'exp'})['dtype'],'float32')
        invalid=[{'shape':[16],'stride':[1],'dtype':'float32'},
                 {'shape':[1024],'stride':[1],'dtype':'float64'},
                 {'shape':[16],'stride':[2],'dtype':'bfloat16'},
                 {'shape':[15],'stride':[1],'dtype':'bfloat16'},
                 {'shape':[65537],'stride':[1],'dtype':'bfloat16'},
                 {'shape':[16],'stride':[True],'dtype':'bfloat16'},
                 {'shape':[16],'stride':[1],'dtype':'bfloat16','requires_grad':True},
                 {'shape':[True,16],'stride':[16,1],'dtype':'bfloat16'}]
        for spec in invalid:
            with self.assertRaises(ValueError):validate_exp_family([spec],{'operation':'exp'})
        for attrs in ({'operation':'softplus'},{'operation':'exp','beta':1},{}):
            with self.assertRaises(ValueError):validate_exp_family([{'shape':[16],'stride':[1],'dtype':'bfloat16'}],attrs)

    def test_request_rejects_out_unknown_and_duplicate_arguments(self):
        from types import SimpleNamespace
        from tplmachine.exp_family import exp_family_request
        source=object()
        self.assertEqual(exp_family_request(SimpleNamespace(target='aten.exp.default',args=(source,),kwargs={})),([source],{'operation':'exp'}))
        for target,args,kwargs in [('aten.exp.out',(source,),{}),('aten.exp.default',(source,source),{}),('aten.exp.default',(source,),{'out':source})]:
            with self.assertRaises(ValueError):exp_family_request(SimpleNamespace(target=target,args=args,kwargs=kwargs))


    def test_compile_contract_preserves_strict_qualified_domain(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from tplmachine.exp_family import compile_exp_family, ExpFamilyProgram
        spec={'shape':[1,16,64],'stride':[1024,64,1],'dtype':'bfloat16'}
        with patch('tplmachine.exp_family.build_exp_family',return_value=ExpFamilyProgram('official DSL',(1,16,64),'bfloat16')), patch('tplmachine.tcl_compiler.compile_source',return_value=SimpleNamespace(contract={'accepted':True})) as compile:
            self.assertEqual(compile_exp_family([spec],{'operation':'exp'},artifact_root='cache'),{'accepted':True})
        source,base=compile.call_args.args
        self.assertEqual(source,'official DSL')
        self.assertEqual(base['numerical_contract'],{'atol':0.,'rtol':.01,'inference_only':True,'subnormal_nonzeros_required':True})
        self.assertEqual(base['outputs'][0]['stride'],[1024,64,1])
        self.assertEqual(base['inputs'][0]['user_index'],0)
        self.assertEqual(compile.call_args.kwargs,{'artifact_root':'cache'})


    def test_fp32_build_selects_compensated_recipe_and_contract(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from tplmachine.exp_family import build_exp_family,compile_exp_family
        spec={'shape':[1,16,64],'stride':[1024,64,1],'dtype':'float32'}
        with patch('tplmachine.exp_family._ranked_float32_source',return_value='compensated DSL') as f32, patch('tplmachine.exp_family._ranked_bf16_source') as bf16:
            program=build_exp_family([spec],{'operation':'exp'})
            self.assertEqual(program.dtype,'float32');self.assertEqual(program.dsl,'compensated DSL')
            f32.assert_called_once_with((1,16,64));bf16.assert_not_called()
            with patch('tplmachine.tcl_compiler.compile_source',return_value=SimpleNamespace(contract={})) as compile:
                compile_exp_family([spec],{'operation':'exp'})
        base=compile.call_args.args[1]
        self.assertEqual(base['numerical_contract']['atol'],0)
        self.assertEqual(base['numerical_contract']['rtol'],3e-5)
        self.assertEqual(base['source_identity']['strategy'],'double-float-range-reduction-horner-rne-v1')


class PreparedProbeEvidence(unittest.TestCase):
    def test_persisted_metadata_derives_local_edf_path_and_checks_source_abi_hash(self):
        import importlib.util,json,hashlib,tempfile
        from pathlib import Path
        path=Path(__file__).parent/'hardware/probe_exp_family.py'
        spec=importlib.util.spec_from_file_location('exp_probe_evidence',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);edf=root/'model.edf';edf.write_bytes(b'evidence-test-only')
            metadata={'graph_metadata':'source','inputs':[{'shape':[16]}],'outputs':[{'shape':[16]}],
                      'edf_bytes':edf.stat().st_size,'edf_sha256':hashlib.sha256(edf.read_bytes()).hexdigest()}
            path=root/'contract.json';path.write_text(json.dumps(metadata))
            restored=module.load_prepared_contract(path,'source',metadata['inputs'],metadata['outputs'])
            self.assertEqual(restored['edf_path'],str(edf.resolve()))
            with self.assertRaises(ValueError):module.load_prepared_contract(path,'changed',metadata['inputs'],metadata['outputs'])
            with self.assertRaises(ValueError):module.load_prepared_contract(path,'source',[],metadata['outputs'])
            edf.write_bytes(b'changed')
            with self.assertRaises(ValueError):module.load_prepared_contract(path,'source',metadata['inputs'],metadata['outputs'])


if __name__ == '__main__':unittest.main()
