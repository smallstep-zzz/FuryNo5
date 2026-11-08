"""Replay adapter for the opening-league proposal's MLP tactic competition.

Scope: finite admitted MLP candidates only. This is not validation of the full
multi-region graph planner, live racing, counterfactual credit or SDK adapter.
"""
from . import learned, nearest, extraction


def fit(rows, **kwargs):
    return {'trained':False,'scope':'mlp_opening_portfolio_replay'}


def rank(rows, model, budget):
    # A single opening here. Structural, transfer and learned experts alternate
    # nominations; duplicates never spend an additional candidate trial.
    structural=extraction.rank(rows,{},len(rows))
    if not model.get('learned'):
        return structural[:budget]
    branches=[structural,learned.rank(rows,model['learned'],len(rows)),
              nearest.rank(rows,model['nearest'],len(rows))]
    result=[]
    for index in range(len(rows)):
        for branch in branches:
            candidate=branch[index]
            if candidate not in result:result.append(candidate)
            if len(result)==min(budget,len(rows)):return result
    return result
