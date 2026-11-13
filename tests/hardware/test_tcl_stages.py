"""Source-only partition proofs: no Torch, SDK, compiler or NPU imports."""
import copy
import sys
from pathlib import Path
import tempfile
import unittest

from tcl_stages import parse_generated_tcl,partition_tcl,validate_partition,write_stages


def fixture():
    return '''def fixture<R=16>(
    x: [R]/f32,
    y: [R]/f32
) -> [R]/f32, [R]/i32:
    assert R == 16
    a: [R]/f32 = tk.Elementwise(
        %0 = read(x)
        %1 = read(y)
        %2 = ve.exec(%0 * %1)
        write.to([R]/f32)
    )
    b: [R]/f32 = tk.Elementwise(
        %0 = read(a)
        %1 = read(x)
        %2 = ve.exec(%0 + %1)
        write.to([R]/f32)
    )
    c: [R]/i32 = transmute(a)
    d: [R]/f32 = tk.Elementwise(
        %0 = read(b)
        %1 = read(a)
        %2 = ve.exec(%0 - %1)
        write.to([R]/f32)
    )
    return d, c
'''


class TclStages(unittest.TestCase):
    def test_fanout_types_math_and_tactic_budget_include_boundary_copies(self):
        source=fixture();partition=partition_tcl(source,max_tactics=4)
        proof=validate_partition(source,partition)
        self.assertGreater(proof['stages'],1)
        self.assertEqual(proof['original_tactics'],3)
        self.assertLessEqual(proof['max_tactics'],4)
        self.assertTrue(any('a' in stage['inputs'] for stage in partition['stages'][1:]))
        self.assertEqual(partition['tensors']['c']['dtype'],'int32')

    def test_layer_norm_and_prefix_generated_sources_keep_every_statement(self):
        from tplmachine.accurate_layer_norm import build_accurate_layer_norm
        from tplmachine.fp64_scan_integer import build_integer_prefix_chunk,build_integer_prefix_scan
        sources=[build_accurate_layer_norm((1,16,384)).dsl]
        spec={'shape':[16,4],'stride':[4,1],'dtype':'float32'}
        sources += [factory(spec,{'dim':1}).dsl for factory in (build_integer_prefix_scan,build_integer_prefix_chunk)]
        for source in sources:
            for bound in (32,64):
                with self.subTest(source=source[:45],bound=bound):
                    partition=partition_tcl(source,max_tactics=bound)
                    proof=validate_partition(source,partition)
                    self.assertLessEqual(proof['max_tactics'],bound)
                    self.assertLessEqual(proof['max_inputs'],64)
                    self.assertLessEqual(proof['max_outputs'],32)
                    self.assertEqual(proof['original_tactics'],source.count('= tk.'))
                    self.assertEqual(sum(stage['stop']-stage['start'] for stage in partition['stages']),partition['original_statements'])
        self.assertNotIn('torch',sys.modules)
        self.assertNotIn('furiosa.tcl',sys.modules)

    def test_canonical_stage_sources_ignore_tensor_and_function_names(self):
        original=partition_tcl(fixture(),max_tactics=4)
        renamed=fixture().replace('fixture<','other<').replace('read(x)','read(unrelated)').replace('    x:','    unrelated:')
        alternate=partition_tcl(renamed,max_tactics=4)
        self.assertEqual([stage['source_sha256'] for stage in original['stages']],
                         [stage['source_sha256'] for stage in alternate['stages']])

    def test_refine_one_cut_without_changing_adjacent_stage_sources(self):
        source=fixture()
        before=partition_tcl(source,max_tactics=8,required_cuts=(1,3))
        after=partition_tcl(source,max_tactics=8,required_cuts=(1,2,3))
        self.assertEqual(validate_partition(source,after)['stages'],4)
        self.assertEqual(before['stages'][0]['source'],after['stages'][0]['source'])
        self.assertEqual(before['stages'][-1]['source'],after['stages'][-1]['source'])
        self.assertEqual(after['stages'][1]['outputs'],['b'])
        self.assertIn('a',after['stages'][2]['inputs'])
        for cut in (False,0,4,1.5):
            with self.subTest(cut=cut),self.assertRaisesRegex(ValueError,'required cuts'):
                partition_tcl(source,required_cuts=(cut,))

    def test_changed_math_or_boundary_dtype_is_rejected_by_validation(self):
        source=fixture();partition=partition_tcl(source,max_tactics=4)
        altered=copy.deepcopy(partition)
        altered['stages'][0]['source']=altered['stages'][0]['source'].replace('%0 * %1','%0 + %1')
        with self.assertRaisesRegex(ValueError,'math/order'):validate_partition(source,altered)
        altered=copy.deepcopy(partition)
        altered['stages'][0]['source']=altered['stages'][0]['source'].replace('o0: [R]/f32','o0: [R]/bf16')
        with self.assertRaises(ValueError):validate_partition(source,altered)

    def test_rejects_unknown_forward_mutating_or_dynamic_source(self):
        for source in (fixture().replace('read(x)','read(future)'),fixture().replace('    b:','    a:'),
                       fixture().replace('R=16','R=True'),fixture().replace('assert R == 16','assert R == 15'),
                       fixture().replace('    c: [R]/i32 = transmute(a)','    c: [R]/i32 = unknown(a)'),
                       fixture().replace('    return d, c','    return d, x'),
                       fixture().replace('    c: [R]/i32 = transmute(a)','    for i in range(R):')):
            with self.subTest(source=source[:30]),self.assertRaises(ValueError):parse_generated_tcl(source)

    def test_typed_frontier_and_byte_bounds_are_enforced(self):
        for kwargs in ({'max_tactics':True},{'max_tactics':129},{'max_tactics':1},
                       {'max_inputs':1},{'max_bytes':16}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):partition_tcl(fixture(),**kwargs)

    def test_source_only_write_preserves_manifest_hashes(self):
        source=fixture();partition=partition_tcl(source,max_tactics=4)
        with tempfile.TemporaryDirectory() as root:
            manifest=write_stages(partition,Path(root)/'stages')
            self.assertEqual(manifest['status'],'source_only_not_compiled')
            for expected,stage in zip(partition['stages'],manifest['stages']):
                self.assertEqual((Path(root)/'stages'/stage['source_path']).read_text(),expected['source'])


if __name__=='__main__':unittest.main()
