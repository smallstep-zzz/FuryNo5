"""Decompositions of aten ops the SDK global compiler does not lower, written with ops it does."""
import torch
aten = torch.ops.aten


def floor(x):
    t = x.to(torch.int32).to(x.dtype)  # truncates toward zero
    return t - (t > x).to(x.dtype)


TABLE = {aten.floor.default: floor}
