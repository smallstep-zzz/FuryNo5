import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

from tplmachine.io import digest, canonical, write_json, InputError
from tplmachine.research.rules import SchedulePlan
from optimization_playground.data import features, load, complete_groups
from optimization_playground.experiment import split, train, compare, evaluate
from optimization_playground.methods.egraph import propose
from optimization_playground.tests.test_egraph import contract


def fixture():
    rows=[]
    for i in range(8):
        c=copy.deepcopy(contract());k=16*(i+1);n=2*k
        c['attributes'].update(hidden=k,intermediate=n)
        shapes=[[1,k],[n,k],[n,k],[k,n]]
        c['inputs']=[{'shape':s,'stride':[s[1],1],'dtype':'bfloat16'} for s in shapes]
        c['outputs']=[{'shape':[1,k],'dtype':'bfloat16'}]
        for p in propose(c)[0]:
            plan=asdict(p)
            rows.append({'schema':'optimization-playground.observation.v1','group':digest(c),'environment':'unit-fixture',
                'candidate':digest(plan),'contract':c,'plan':plan,'features':features(c,plan),
                'target':100+k+10*p.split+100*p.partitioned-5*p.pack_gate,
                'target_unit':'ns','target_kind':'hardware_completed_resident_mean',
                'numeric_passed':True,'npu_trace_passed':True})
    return rows


class Experiments(unittest.TestCase):
    def test_group_split_no_candidate_leakage(self):
        rows=fixture();parts=split(rows)
        self.assertEqual([len(parts[k]) for k in ('train','validation','test')],[4,2,2])
        self.assertFalse(set(parts['train'])&set(parts['test']))
        self.assertEqual(parts,split(list(reversed(rows))))
        with self.assertRaises(InputError):split(rows[:8])

    def test_small_train_then_heldout_replay_and_hash_guard(self):
        rows=fixture()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'dataset.jsonl'
            path.write_text(''.join(canonical(r)+'\n' for r in rows))
            write_json(path.with_suffix('.metadata.json'),{'dataset_sha256':digest(rows)})
            fit=train(path,root/'models')
            model=json.loads((root/'models/learned.json').read_text())
            self.assertEqual(model['train_groups'],sorted(fit['partitions']['train']))
            self.assertFalse(fit['test_used_for_training'])
            result=compare(path,root/'models',root/'result.json')
            self.assertEqual(result['status'],'passed')
            self.assertEqual(set(result['scores']),{'legacy','egraph','learned','nearest','rbf','hybrid','extraction'})
            self.assertFalse(result['runtime_promotion'])
            self.assertLessEqual(result['adaptive_candidate_budget'],3)
            self.assertEqual(result['validation_selected_method'],fit['validation_selected_method'])
            rows[0]['target']+=1
            path.write_text(''.join(canonical(r)+'\n' for r in rows))
            with self.assertRaises(InputError):load(path)

    def test_core_packages_have_no_playground_dependency(self):
        for folder in ('tplmachine','tclmachine'):
            for path in Path(folder).rglob('*.py'):
                if path.name.startswith('._'): continue  # macOS archive metadata, not Python source
                self.assertNotIn('optimization_playground',path.read_text(),str(path))

    def test_ranker_cannot_see_heldout_targets(self):
        class Check:
            @staticmethod
            def rank(rows, model, budget):
                assert all('target' not in r and 'source' not in r for r in rows)
                return [r['candidate'] for r in rows[:budget]]
        result=evaluate(fixture()[:8],Check,{},3)
        self.assertEqual(result['groups'],1)

    def test_feature_adapter_rejects_precision_mixing(self):
        c=contract();c['inputs'][0]['dtype']='float32'
        with self.assertRaises(InputError):features(c,asdict(SchedulePlan()))

    def test_failed_candidate_groups_are_not_silently_used_for_training(self):
        rows=fixture();accepted,excluded=complete_groups(rows[1:])
        self.assertEqual(excluded,1)
        self.assertEqual(len(accepted),56)

    def test_failure_signatures_do_not_relabel_as_cpu_fallback(self):
        from optimization_playground.diagnose import signature
        self.assertEqual(signature('Failed to deserialize cached output'),'compiler_cache_serialization')
        self.assertEqual(signature('no populated tactics'),'compiler_no_tactic')

    def test_unstable_measurements_are_local_failures_but_hash_errors_halt(self):
        from optimization_playground.collect import retained_action
        row={'status':'unstable'}; check={'accepted':False,'reasons':['non_training_measurement_status']}
        self.assertEqual(retained_action(row,check,True),'remeasure')
        self.assertEqual(retained_action(row,check,True,True),'skip')
        with self.assertRaises(InputError):retained_action(row,{'accepted':False,'reasons':['proof_hash']},True)

    def test_idle_background_is_a_valid_event_handoff(self):
        from optimization_playground.runtime import ready
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);write_json(root/'state.json',{})
            write_json(root/'activity.json',{'phase':'waiting_for_new_catalog_or_rules'})
            self.assertEqual(ready(root/'state.json'),(None,True))

    def test_preconverted_extraction_matches_egraph_without_regeneration(self):
        from optimization_playground.methods import egraph,extraction
        rows=fixture()
        for group in {r['group'] for r in rows}:
            subset=[r for r in rows if r['group']==group]
            self.assertEqual(egraph.rank(subset,{},8),extraction.rank(subset,{},8))
            self.assertEqual(egraph.rank(subset,{},2),extraction.rank(list(reversed(subset)),{},2))

    def test_hybrid_does_not_compute_an_unused_secondary_strategy(self):
        from optimization_playground.methods import hybrid
        from unittest.mock import patch
        with patch('optimization_playground.methods.learned.rank',return_value=['base','pack','split']), \
             patch('optimization_playground.methods.egraph.rank',side_effect=AssertionError('unnecessary expansion')):
            self.assertEqual(hybrid.rank([{}, {}, {}],{'learned':{},'mode':'egraph'},2),['base','pack'])

    def test_pilot_refuses_to_overwrite_existing_report(self):
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);report=root/'report';report.mkdir()
            marker=report/'collection.json';marker.write_text('keep')
            result=subprocess.run(['bash',str(Path(__file__).resolve().parents[1]/'run_pilot.sh'),str(report),str(root/'data'),str(root/'models')],capture_output=True)
            self.assertEqual(result.returncode,2)
            self.assertEqual(marker.read_text(),'keep')

    def test_removed_core_search_flag_does_not_silently_run_legacy(self):
        from tplmachine.research.pipeline import run_queries
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'unused'
            with self.assertRaises(InputError):run_queries([],root,{'candidate_search':'external'})
            self.assertFalse(root.exists())
