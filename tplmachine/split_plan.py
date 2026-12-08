"""Apply a FuryFast split plan (``furyfast.split-plan.v1``) while a model is captured.

FuryFast decides which large layers to compute in pieces and how many; FuryNo5 only follows the
plan. A rule names an attention call by its query and key shapes; during ``torch.export`` every
``scaled_dot_product_attention`` call with those shapes is replaced by query chunks: each chunk
attends to all keys and values with its own rows of the mask, and the chunk outputs are concatenated
in order. Softmax runs per query row, so this is the same computation; the compiler just schedules
``chunks`` small score tensors instead of one heads x queries x keys tensor.
"""
import json
from contextlib import contextmanager
from pathlib import Path

SCHEMA = 'furyfast.split-plan.v1'


def load_split_plan(plan):
    """A plan dict or path -> {(q_shape, k_shape): chunks}; rules without a split are kept whole."""
    data = json.loads(Path(plan).read_text()) if isinstance(plan, (str, Path)) else plan
    if not isinstance(data, dict) or data.get('schema') != SCHEMA:
        raise ValueError(f'split plan must have schema {SCHEMA}')
    rules = {}
    for rule in data.get('rules', []):
        if rule.get('op') != 'scaled_dot_product_attention' or rule.get('split') is None:
            continue
        split = rule['split']
        chunks = split.get('chunks')
        if split.get('axis') != 'query' or type(chunks) is not int or chunks < 1:
            raise ValueError(f'unsupported split {split}')
        q, k = tuple(rule['q_shape']), tuple(rule['k_shape'])
        if not all(type(n) is int and n > 0 for n in q + k) or len(q) < 2 or q[-2] % chunks:
            raise ValueError(f'query count of {list(q)} does not divide into {chunks} chunks')
        rules[(q, k)] = chunks
    return rules


@contextmanager
def applied_split_plan(plan, hits):
    """Inside the block, matching attention calls run in query chunks; ``hits`` counts them per rule."""
    import torch
    import torch.nn.functional as F
    rules = load_split_plan(plan)
    original = F.scaled_dot_product_attention

    def chunked(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
        chunks = rules.get((tuple(query.shape), tuple(key.shape)))
        if chunks is None or chunks == 1 or is_causal or dropout_p:
            return original(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)
        rows = query.shape[-2] // chunks
        per_row = attn_mask is not None and attn_mask.dim() >= 2 and attn_mask.shape[-2] == query.shape[-2]
        parts = []
        for i in range(chunks):
            mask = attn_mask[..., i*rows:(i+1)*rows, :] if per_row else attn_mask
            parts.append(original(query[..., i*rows:(i+1)*rows, :], key, value, attn_mask=mask, **kw))
        rule = f'{list(query.shape)}x{list(key.shape)}'
        hits[rule] = hits.get(rule, 0) + 1
        return torch.cat(parts, dim=-2)

    F.scaled_dot_product_attention = chunked
    try:
        yield rules
    finally:
        F.scaled_dot_product_attention = original
