"""Existing seeded finite-rule selection, with no training."""
from dataclasses import asdict
from tplmachine.io import digest
from tplmachine.research.rules import propose
from tplmachine.research.collection_policy import select_plans


def fit(rows, **kwargs): return {'trained': False}


def rank(rows, model, budget):
    plans = propose(rows[0]['contract'])
    indices, _ = select_plans(plans, budget, rows[0]['group'])
    lookup = {r['candidate']:r['candidate'] for r in rows}
    return [lookup[digest(asdict(plans[i]))] for i in indices if digest(asdict(plans[i])) in lookup]
