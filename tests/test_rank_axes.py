import pytest
import torch

from tplmachine.extrema_reduction import normalize_rank_axes

aten = torch.ops.aten


class Rank(torch.nn.Module):
    def __init__(self, op, tail):
        super().__init__()
        self.op, self.tail = op, tail

    def forward(self, x):
        return self.op(x, *self.tail)


@pytest.mark.parametrize('op,tail,moved', [
    (aten.sort.default, (0, False), True),
    (aten.sort.default, (1, True), True),
    (aten.topk.default, (3, 0, False, True), True),
    (aten.sort.default, (-1, False), False),
])
def test_rank_axis_moves_last_and_matches_eager(op, tail, moved):
    x = torch.randn(5, 4, 6)
    exported = torch.export.export(Rank(op, tail).eval(), (x,), strict=False)
    changes = normalize_rank_axes(exported)
    assert bool(changes) == moved
    for node in exported.graph.nodes:
        if moved and node.target is op:
            assert node.args[2 if op is aten.topk.default else 1] in (-1, 2)
    got, want = exported.module()(x), op(x, *tail)
    for g, w in zip(got, want):
        assert g.shape == w.shape and torch.equal(g, w)


class Values(torch.nn.Module):
    def forward(self, x):
        return torch.sort(x, 0).values * 2


def test_unused_projection_gets_no_inverse_permute():
    x = torch.randn(5, 4, 6)
    exported = torch.export.export(Values().eval(), (x,), strict=False)
    assert normalize_rank_axes(exported)
    permutes = [n for n in exported.graph.nodes if n.target is aten.permute.default]
    assert len(permutes) == 2  # forward move plus one inverse for the used values
    assert torch.equal(exported.module()(x), Values()(x))
