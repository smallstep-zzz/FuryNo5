import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from furyno5.coarse_adaptive import COMPILE_MODES, partition_nodes, predict_partition, semantic_bisection, run_adaptive

GIB = 2**30


def blocks(count):
    return [dict(name=f'n{b}_{i}', op='linear', modules=[f'm{b}', f'm{b}.{i}'], out_bytes=8, inputs=[])
            for b in range(count) for i in range(2)]


class CompileModesTest(unittest.TestCase):
    def test_modes_are_edf_limits_and_whole_plans_nothing(self):
        nodes = [dict(n, weight_bytes=GIB) for n in blocks(60)]
        counts = [len(predict_partition(nodes, 0, 40*GIB, m)[0]) for m in ('split_lossless', 'split_saving')]
        self.assertEqual(counts, [15, 20])   # saving may use 25; 60 equal blocks balance best in 20 or more
        self.assertEqual(list(COMPILE_MODES.values()), [None, 15, 25])

    def test_each_layer_carries_its_weight_bytes_once(self):
        import torch
        model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.GELU(), torch.nn.Linear(16, 16)).eval().requires_grad_(False)
        nodes, total = partition_nodes(torch.export.export(model, (torch.randn(1, 16),)))
        self.assertEqual(total, 2 * (16*16 + 16) * 4)
        self.assertEqual([n['weight_bytes'] for n in nodes if n['op'] == 'linear'], [total//2] * 2)

    def test_a_split_mode_goes_on_past_its_edf_limit_when_a_unit_does_not_fit(self):
        nodes = [dict(name=f'b{b}_{i}', op='linear', inputs=[], out_bytes=8, weight_bytes=GIB,
                      modules=[f'm{b}', f'm{b}.{i//2}']) for b in range(15) for i in range(4)]
        names = [n['name'] for n in nodes]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); capture = root/'capture'; capture.mkdir(); (capture/'stage.pt2').write_bytes(b'graph')
            (capture/'contract.json').write_text(json.dumps({'stage.pt2_sha256': hashlib.sha256(b'graph').hexdigest()}))

            def too_big_over_two(argv, **kwargs):
                out = Path(argv[argv.index('--output')+1]); out.mkdir()
                regions = json.loads(Path(argv[argv.index('--regions')+1]).read_text())
                mapping = {f'u{i}': r for i, r in enumerate(regions)}
                bad = next((k for k, r in mapping.items() if len(r) > 2), None)
                units = {k: {'status': 'compiler_rejected' if k == bad else 'compiled_not_executed'} for k in mapping}
                (out/'result.json').write_text(json.dumps(dict(status='partial_compilation_failed' if bad else 'compiled_not_executed', units=units)))
                (out/('stage.partial.json' if bad else 'stage.json')).write_text(json.dumps({'source_regions': mapping}))
                return int(bad is not None)

            self.assertEqual(run_adaptive(capture, root/'out', ['builder'], nodes=nodes, runner=too_big_over_two,
                                          compile_mode='split_lossless', process_memory_limit=40*GIB), 0)
            result = json.loads((root/'out'/'result.json').read_text())
            self.assertEqual((result['region_count'], result['edf_limit'], result['over_edf_limit']), (30, 15, True))
            tree = json.loads((root/'out'/'history.json').read_text())['tree']
            self.assertEqual(tree['children'][0]['children'][0]['node_ids'], names[:2])   # cut between sub-modules

    def test_a_layer_parts_only_as_the_last_resort_and_after_asking(self):
        def node(name, op, module, *inputs):
            return dict(name=name, op=op, inputs=list(inputs), modules=['b', module], out_bytes=8)

        nodes = [node('q', 'linear', 'q'), node('k', 'linear', 'k'), node('v', 'linear', 'v'),
                 node('s', 'scaled_dot_product_attention', 's', 'q', 'k', 'v'), node('o', 'linear', 'o', 's')]
        names = [n['name'] for n in nodes]
        with self.assertRaises(ValueError):
            semantic_bisection(nodes, names)   # the attention and its projections are one unit
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); capture = root/'capture'; capture.mkdir(); (capture/'stage.pt2').write_bytes(b'graph')
            (capture/'contract.json').write_text(json.dumps({'stage.pt2_sha256': hashlib.sha256(b'graph').hexdigest()}))

            def whole_is_too_big(argv, **kwargs):
                out = Path(argv[argv.index('--output')+1]); out.mkdir()
                count = int(argv[argv.index('--parts')+1])
                regions = [names] if count == 1 else json.loads(Path(argv[argv.index('--regions')+1]).read_text())
                mapping = {f'u{i}': r for i, r in enumerate(regions)}
                bad = 'u0' if count == 1 else None
                units = {k: {'status': 'compiler_rejected' if k == bad else 'compiled_not_executed'} for k in mapping}
                report = dict(status='partial_compilation_failed' if bad else 'compiled_not_executed', units=units,
                              error='memory explosion' if bad else '')
                (out/'result.json').write_text(json.dumps(report))
                (out/('stage.partial.json' if bad else 'stage.json')).write_text(json.dumps({'source_regions': mapping}))
                return int(bad is not None)

            self.assertEqual(run_adaptive(capture, root/'ask', ['builder'], nodes=nodes, runner=whole_is_too_big), 1)
            asked = json.loads((root/'ask'/'result.json').read_text())
            self.assertEqual((asked['status'], asked['failed_nodes']), ('user_choice_required', names))
            self.assertIn('메모리 한도를 올려', asked['question'])
            self.assertEqual(run_adaptive(capture, root/'go', ['builder'], nodes=nodes, runner=whole_is_too_big,
                                          part_layers=True), 0)
            tree = json.loads((root/'go'/'history.json').read_text())['tree']
            self.assertEqual(tree['split_reason']['parted'], 'attention')

    def test_keep_going_splits_the_other_regions_before_asking_to_part_a_layer(self):
        def node(name, op, module, *inputs):
            return dict(name=name, op=op, inputs=list(inputs), modules=['b', module], out_bytes=8)

        layer = [node('q', 'linear', 'q'), node('k', 'linear', 'k'), node('v', 'linear', 'v'),
                 node('s', 'scaled_dot_product_attention', 's', 'q', 'k', 'v'), node('o', 'linear', 'o', 's')]
        rest = [node(n, 'linear', n) for n in ('a', 'c', 'd', 'e')]
        initial = [[n['name'] for n in layer], [n['name'] for n in rest]]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); capture = root/'capture'; capture.mkdir(); (capture/'stage.pt2').write_bytes(b'graph')
            (capture/'contract.json').write_text(json.dumps({'stage.pt2_sha256': hashlib.sha256(b'graph').hexdigest()}))

            def compiler(argv, **kwargs):
                out = Path(argv[argv.index('--output')+1]); out.mkdir()
                regions = json.loads(Path(argv[argv.index('--regions')+1]).read_text())
                mapping = {f'u{i}': r for i, r in enumerate(regions)}
                units = {k: {'status': 'compiler_rejected', 'error': 'memory explosion'} if r in initial
                         else {'status': 'compiled_not_executed'} for k, r in mapping.items()}
                (out/'result.json').write_text(json.dumps(dict(status='partial_compilation_failed', units=units)))
                (out/'stage.partial.json').write_text(json.dumps({'source_regions': mapping}))
                return 1

            self.assertEqual(run_adaptive(capture, root/'out', ['builder'], nodes=layer+rest, runner=compiler,
                                          initial_regions=initial), 1)
            asked = json.loads((root/'out'/'result.json').read_text())
            self.assertEqual((asked['status'], asked['failed_nodes'], asked['region_count']),
                             ('user_choice_required', initial[0], 3))

    def test_layers_are_split_before_the_build_gives_up_on_one_edf(self):
        import torch
        import torch.nn.functional as F
        from furyno5.coarse_adaptive import layer_column_rules
        from furyno5.split_plan import applied_split_plan

        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q, self.o = torch.nn.Linear(12, 12), torch.nn.Linear(12, 12)

            def forward(self, x):
                q = self.q(x)
                return self.o(F.scaled_dot_product_attention(q, q, q))

        model, args = Attention().eval().requires_grad_(False), (torch.randn(1, 4, 12),)
        with tempfile.TemporaryDirectory() as temp:
            exported = torch.export.export(model, args, strict=False)
            torch.export.save(exported, Path(temp)/'stage.pt2')
            names = [n.name for n in exported.module().graph.nodes if n.op == 'call_function']
            rules = layer_column_rules(temp, names)
        self.assertEqual([(r['split'], r['w_shape']) for r in rules], [(dict(axis='columns', chunks=3), [12, 12])])
        with applied_split_plan(dict(schema='furyfast.split-plan.v1', budget_bytes=1, rules=rules), {}):
            again = torch.export.export(model, args, strict=False)
        self.assertEqual(sum('linear' in str(n.target) for n in again.graph.nodes), 6)

    def test_build_splits_layers_first_and_parts_them_only_when_allowed(self):
        from unittest.mock import patch
        import torch
        from furyno5 import coarse_export
        rule = dict(op='linear', x_shape=[1, 4, 12], w_shape=[12, 12], split=dict(axis='columns', chunks=3), why={})
        for allow, code, tries in ((False, 1, [False, False]), (True, 0, [False, True])):
            with tempfile.TemporaryDirectory() as temp:
                plans, tried, out = [], [], Path(temp)/'out'

                def capture(model, cases, folder, split_plan=None, **kwargs):
                    Path(folder).mkdir()
                    (Path(folder)/'nodes.json').write_text('[]')
                    plans.append(split_plan)

                def adaptive(captured, build, command, part_layers=False, **kwargs):
                    Path(build).mkdir()
                    tried.append(part_layers)
                    status = 'compiled_not_executed' if part_layers else 'user_choice_required'
                    (Path(build)/'result.json').write_text(json.dumps(dict(status=status, question='?', failed_nodes=['q'])))
                    return 0 if part_layers else 1

                with patch.object(coarse_export, 'capture_stage', capture), \
                        patch.object(coarse_export, 'write_porting_settings', lambda *a, **k: None), \
                        patch.object(coarse_export, 'restore_weights', lambda *a: None), \
                        patch('furyno5.coarse_adaptive.run_adaptive', adaptive), \
                        patch('furyno5.coarse_adaptive.layer_column_rules', lambda *a: [rule]):
                    model = torch.nn.Linear(2, 2)
                    got = coarse_export.build_whole(model, {}, out, bf16_parameter_casts=False, memory_limit=GIB, part_layers=allow)
                self.assertEqual((got, tried), (code, tries))
                self.assertTrue(model.weight.is_meta)   # the parent does not keep the weights while compiling
                self.assertEqual((plans[0], plans[1]['rules']), (None, [rule]))
                self.assertTrue((out/'build-before-layer-split').is_dir() and (out/'captured-before-layer-split').is_dir())

    def test_a_released_model_gets_its_weights_back_from_the_capture(self):
        import torch
        from furyno5.coarse_export import restore_weights

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
                self.register_buffer('kept', torch.arange(4.))
                self.register_buffer('scratch', torch.ones(4), persistent=False)

            def forward(self, x):
                return self.linear(x) * self.scratch + self.kept

        model, x = Model().eval().requires_grad_(False), torch.randn(1, 4)
        want = model(x)
        with tempfile.TemporaryDirectory() as temp:
            torch.export.save(torch.export.export(model, (x,)), Path(temp)/'stage.pt2')
            model.to('meta')
            restore_weights(model, temp)
        self.assertTrue(torch.equal(model(x), want))
        self.assertFalse(model.linear.weight.requires_grad)

    def test_split_mode_needs_a_memory_limit_and_a_known_name(self):
        for mode, limit in (('fast', GIB), ('split_saving', 0)):
            with self.assertRaises(ValueError):
                run_adaptive('unused', 'unused', [], compile_mode=mode, process_memory_limit=limit)


if __name__ == '__main__':
    unittest.main()
