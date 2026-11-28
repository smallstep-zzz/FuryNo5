import json
from pathlib import Path
import tempfile
import unittest

from tplmachine.io import InputError
from tplmachine.visa_v2 import (
    Gemm, SCHEMA, compare_measured, emit, extend_input_dma, extend_output_dma, from_export, generate, static_schedule,
)


SPEC = dict(schema=SCHEMA, operation='gemm', m=512, n=512, k=64, dtype='bf16', rhs_layout='nk')


class VisaV2Tests(unittest.TestCase):
    def test_reference_and_alternate_mappings_preserve_one_abi(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, report = generate(SPEC, Path(tmp)/'build', optimize=True)
            self.assertEqual([row['tile'] for row in report['candidates']], [[32, 32], [16, 64], [64, 16]])
            self.assertIsNone(report['selection'])
            self.assertEqual(json.loads((root/'abi.json').read_text()), Gemm.parse(SPEC).abi())
            for row in report['candidates']:
                source = (root/row['id']/'src/lib.rs').read_text()
                i, j = row['tile']
                self.assertIn(f'type Slice = m![I / {i}, J / {j}]', source)
                self.assertIn(f'J / 8 % {j//8}', source)
                self.assertNotIn('@', source)
                self.assertEqual(row['npu_execution'], 'not_run')
            with self.assertRaises(FileExistsError):
                generate(SPEC, root, optimize=False)

    def test_unqualified_layout_dtype_or_mapping_is_rejected_before_generation(self):
        for changes in (dict(k=48), dict(k=True), dict(m=513), dict(rhs_layout='kn'),
                        dict(dtype='float32'), dict(user_rust='fn main(){}')):
            with self.subTest(changes=changes), self.assertRaises(InputError):
                Gemm.parse(dict(SPEC, **changes))

    def test_gemm_filters_over_capacity_tiles_in_all_candidate_paths(self):
        spec = dict(SPEC, k=1024)
        gemm = Gemm.parse(spec)
        self.assertEqual(gemm.rhs_trf_bytes((32, 32)), 65_536)
        self.assertEqual(gemm.mappings(output_dma=True, input_dma=True), ((32, 32), (64, 16)))
        with self.assertRaisesRegex(InputError, '64 KiB RHS TRF'):
            emit(gemm, (32, 128))
        with tempfile.TemporaryDirectory() as tmp:
            _, report = generate(spec, Path(tmp)/'build', optimize=True, output_dma=True, input_dma=True)
        self.assertEqual([row['id'] for row in report['candidates']], ['m32-n32', 'm64-n16'])

    def test_static_schedule_scope_is_not_runtime_evidence(self):
        timeline = dict(version=2, kind='ResourceLir', operators={'@1': [
            dict(lifetime=dict(begin=3, end=8), resources=['DMA']),
            dict(lifetime=dict(begin=4, end=9), resources=['DMA'])]})
        profile = static_schedule({'timeline': timeline})
        self.assertEqual(profile['scheduled_cycles'], 6)
        self.assertEqual(profile['resource_busy_cycles'], {'DMA': 6})
        self.assertIsNone(static_schedule({'timeline': dict(timeline, version=3)}))

    def test_selection_requires_matched_warm_and_tail_gain(self):
        source = '1'*64
        build = {'schema': 'furyno5.visa-build.v1',
                 'candidates': [dict(id='test', status='compiled_not_executed', source_sha256=source)],
                 'linked_runner': dict(candidate='test', status='linked_not_executed',
                                       device_source_sha256=source, runner_sha256='3'*64, image_sha256='4'*64,
                                       abi_sha256='5'*64, workload_sha256='2'*64)}
        evidence = dict(schema='furyno5.visa-abba.v1', candidate='test', source_sha256=source,
                        runner_sha256='3'*64, image_sha256='4'*64, abi_sha256='5'*64,
                        environment=dict(server='9', device='0', firmware='approved', workload_sha256='2'*64,
                                         completion_boundary='resident completed', exclusive_npu=True,
                                         baseline_runtime='sdk-tcc', candidate_runtime='opt-runtime'))
        runs = [dict(route=route, first_excluded=True, numerical_pass=True, npu_execution_proven=True,
                     cpu_fallback_count=0, workload_sha256='2'*64, warm_us=[time]*20)
                for route, time in zip('ABBA', [100, 90, 92, 100])]
        evidence['runs'] = runs
        self.assertEqual(compare_measured(build, evidence, minimum_gain=3)['selection'], 'test')
        with self.assertRaisesRegex(InputError, 'fingerprints'):
            compare_measured(build, dict(evidence, image_sha256='5'*64), minimum_gain=3)
        with self.assertRaisesRegex(InputError, 'linked ABI'):
            compare_measured(build, {**evidence,
                'environment': dict(evidence['environment'], workload_sha256='6'*64),
                'runs': [dict(run, workload_sha256='6'*64) for run in runs]}, minimum_gain=3)
        runs[2]['warm_us'] = [92]*18+[130]*2
        self.assertEqual(compare_measured(build, evidence, minimum_gain=3)['decision'], 'keep_tcl')
        runs[1]['warm_us'] = [90]*18+[130]*2
        runs[3]['warm_us'] = [100]*18+[160]*2
        self.assertEqual(compare_measured(build, evidence, minimum_gain=3)['decision'], 'keep_tcl')
        runs[1]['first_excluded'] = False
        with self.assertRaises(InputError):
            compare_measured(build, evidence, minimum_gain=3)

    def test_expand_only_when_output_store_dominates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, report = generate(SPEC, Path(tmp)/'build', optimize=True)
            gemm = Gemm.parse(SPEC)
            report['static_shortlist'] = ['m16-n64']
            row = report['candidates'][1]
            row['static_schedule'] = dict(scheduled_cycles=100, longest_by_resource={
                'DmaEngine': dict(kind='dma.dto_s', cycles=80, operator='@1')})
            self.assertFalse(extend_output_dma(root, report, gemm))
            row['static_schedule']['longest_by_resource']['DmaEngine']['kind'] = 'dma.sto_d'
            self.assertTrue(extend_output_dma(root, report, gemm))
            self.assertEqual([r['id'] for r in report['candidates'][3:]], ['m8-n128', 'm4-n256', 'm2-n512'])
            self.assertFalse(extend_output_dma(root, report, gemm))

    def test_expand_only_when_rhs_transfer_dominates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, report = generate(SPEC, Path(tmp)/'build', optimize=True, output_dma=True)
            gemm = Gemm.parse(SPEC)
            report['static_shortlist'] = ['m8-n128']
            row = report['candidates'][3]
            transfer = dict(kind='dma.dto_s', cycles=71, operator='@1')
            row['static_schedule'] = dict(scheduled_cycles=100, longest_by_resource={'DmaEngine': transfer})
            self.assertFalse(extend_input_dma(root, report, gemm))
            transfer['operand'] = 'rhs'
            self.assertTrue(extend_input_dma(root, report, gemm))
            candidate = report['candidates'][-1]
            self.assertEqual(candidate['id'], 'm16-n128')
            self.assertEqual((candidate['slice_count'], candidate['active_slice_count']), (256, 128))
            source = (root/candidate['id']/'src/lib.rs').read_text()
            self.assertIn('type Slice = m![I / 16, J / 128, 1 # 2]', source)
            self.assertFalse(extend_input_dma(root, report, gemm))
            report['static_shortlist'].insert(0, 'm16-n128')
            candidate['static_schedule'] = dict(scheduled_cycles=12433, longest_by_resource={
                'DmaEngine': dict(transfer, cycles=6678)})
            self.assertTrue(extend_input_dma(root, report, gemm))
            report['static_shortlist'].insert(0, 'm32-n128')
            candidate = report['candidates'][-1]
            self.assertEqual((candidate['id'], candidate['active_slice_count']), ('m32-n128', 64))
            self.assertIn('I / 32, J / 128, 1 # 4', (root/candidate['id']/'src/lib.rs').read_text())
            candidate['static_schedule'] = dict(scheduled_cycles=10381, longest_by_resource={
                'DmaEngine': dict(transfer, cycles=3602)})
            self.assertFalse(extend_input_dma(root, report, gemm))

    def test_admit_only_dense_bias_free_linear_capture(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch is optional for JSON input')

        class Linear(torch.nn.Module):
            def forward(self, x, weight):
                return torch.nn.functional.linear(x, weight)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'linear.pt2'
            inputs = tuple(torch.empty(512, 64, dtype=torch.bfloat16) for _ in range(2))
            torch.export.save(torch.export.export(Linear(), inputs), path)
            self.assertEqual(from_export(path), SPEC)
            bad = (inputs[0], torch.empty(64, 512, dtype=torch.bfloat16).T)
            torch.export.save(torch.export.export(Linear(), bad), path)
            with self.assertRaisesRegex(InputError, 'dense'):
                from_export(path)
