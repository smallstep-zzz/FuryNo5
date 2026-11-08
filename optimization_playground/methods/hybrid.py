"""Budgeted portfolio: learned exploitation + structural/transfer diversity."""
from . import learned, nearest, egraph, extraction


def fit(rows, *, learned_model, nearest_model, mode='egraph'):
    return {'trained':True,'kind':'budgeted_portfolio','mode':mode,
            'learned':learned_model,'nearest':nearest_model}


def rank(rows, model, budget):
    ranked=learned.rank(rows,model['learned'],len(rows))
    result=ranked[:min(2,budget)]
    if len(result)>=min(budget,len(rows)):return result
    secondary={'egraph':egraph,'nearest':nearest,'extraction':extraction}[model['mode']]
    other=secondary.rank(rows,model['nearest'] if model['mode']=='nearest' else {},len(rows))
    for candidate in other+ranked:
        if len(result)>=min(budget,len(rows)):break
        if candidate not in result:result.append(candidate)
    return result
