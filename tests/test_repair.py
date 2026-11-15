import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tplmachine.repair import DECLARATIONS, PHASES, assess, route, validate_plan
from tplmachine.compiler_registry import SEMANTIC_COMPILERS, compiler_sources


def plan(phase='cache'):
    return {'schema': 'furyno5.repair-plan.v1', 'case_id': 'case', 'phase': phase,
            'kind': 'pointwise', 'base_commit': 'original', 'contract': 'FP32 [8], dense; frozen oracle',
            'hypothesis': 'wrong cache admission', 'action': 'repair common helper',
            'declarations': dict.fromkeys(DECLARATIONS, True),
            'checks': [{'gate': gate, 'argv': ['python', gate]} for gate in route(phase)['required_checks']]}


class RepairTests(unittest.TestCase):
    def test_cards_are_sdk_free_and_owners_exist(self):
        root = Path(__file__).resolve().parents[1]
        for phase in PHASES:
            self.assertTrue((root / route(phase)['owner']).is_file())
        code = ('import sys; from tplmachine.repair import route; '
                'print(route("compile", "pointwise")["family"]); '
                'assert "torch" not in sys.modules; assert "furiosa" not in sys.modules')
        result = subprocess.run([sys.executable, '-c', code], cwd=root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('pointwise_rules.py:compile_pointwise', result.stdout)

    def test_registry_entrypoints_exist_without_importing_sdk(self):
        import ast
        root = Path(__file__).resolve().parents[1] / 'tplmachine'
        for kind, (module, function) in SEMANTIC_COMPILERS.items():
            definitions = {node.name for node in ast.parse((root/(module+'.py')).read_text()).body
                           if isinstance(node, ast.FunctionDef)}
            self.assertIn(function, definitions, kind)
            self.assertTrue(all((root/p).is_file() for p in compiler_sources(kind)))

    def test_unknown_kind_does_not_invent_implementation(self):
        card = route('rule', 'unknown')
        self.assertIsNone(card['family'])
        self.assertNotIn('compiler_sources', card)

    def test_unknown_or_missing_checks_never_pass(self):
        item = plan('rule')
        self.assertEqual(assess(item)['status'], 'needs_validation')
        item['declarations']['cause_understood'] = None
        self.assertIn('cause_understood', assess(item)['unconfirmed_declarations'])
        item['checks'].pop()
        with self.assertRaisesRegex(ValueError, 'Required checks'): validate_plan(item)

    def test_explicit_inability_escalates_immediately(self):
        item = plan()
        item['declarations']['cause_understood'] = False
        review = assess(item)
        self.assertEqual(review['status'], 'escalate')
        self.assertIn('cause_understood', review['escalation_reasons'])

    def test_observed_receipts_are_only_ready_for_review(self):
        item = plan()
        with tempfile.TemporaryDirectory() as d:
            log = Path(d)/'check.log'; log.write_text('real test output')
            evidence = {'checks': [{'argv': c['argv'], 'returncode': 0, 'log': str(log)} for c in item['checks']]}
            review = assess(item, evidence)
            self.assertEqual(review['status'], 'ready_for_review')
            self.assertFalse(review['production_approved'])
            evidence['checks'][0]['returncode'] = 1
            self.assertEqual(assess(item, evidence)['status'], 'repair_failed')
            self.assertEqual(assess(item, evidence, attempt=3)['status'], 'escalate')
            evidence['checks'][0]['returncode'] = True
            self.assertIn('regression', assess(item, evidence)['pending_checks'])
            evidence['checks'][0]['returncode'] = 0
            evidence['checks'][0]['timed_out'] = True
            self.assertEqual(assess(item, evidence)['status'], 'repair_failed')
            evidence['checks'][0].pop('timed_out')
            evidence['checks'][0]['argv'] = ['true']
            self.assertIn('regression', assess(item, evidence)['pending_checks'])
            evidence['checks'][0]['argv'] = item['checks'][0]['argv']
            log.unlink()
            self.assertEqual(assess(item, evidence)['status'], 'needs_validation')

    def test_no_truthy_strings_shell_payload_or_duplicate_gates(self):
        item = plan(); item['declarations']['acceptance_unchanged'] = 'true'
        with self.assertRaises(ValueError): validate_plan(item)
        item = plan(); item['checks'][0]['argv'] = 'echo pass'
        with self.assertRaises(ValueError): validate_plan(item)
        item = plan(); item['checks'][1]['gate'] = item['checks'][0]['gate']
        with self.assertRaises(ValueError): validate_plan(item)
        item = plan(); item['contract'] = 'x'*17000
        with self.assertRaisesRegex(ValueError, '16 KiB'): validate_plan(item)

    def test_cli_nonzero_for_incomplete_review(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'plan.json'; path.write_text(json.dumps(plan()))
            result = subprocess.run([sys.executable, '-m', 'tplmachine.repair', 'assess', str(path)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(json.loads(result.stdout)['status'], 'needs_validation')


if __name__ == '__main__': unittest.main()
