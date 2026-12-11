"""Static-shape image patches using public PyTorch indexing operators.

This is a compiler candidate, not an assertion of RNGD operator acceptance.
Index buffers depend only on shape; all image conversion/padding/indexing remains
inside forward and must be compiled with CPU fallback disabled.
"""
import torch
from torch import nn
import torch.nn.functional as F


class FP32Patch(nn.Module):
    """One grouped Conv2d kernel plane as contiguous [N*OH*OW, C/groups].

    Square kernel, scalar zero padding and scalar stride match the L2 contract.
    ``flat`` avoids sliced/permuted views; ``spatial`` uses smaller index buffers.
    Input shape and dtype are compile-time contracts, as with the L2 programs.
    """

    def __init__(self, shape, kernel, padding=0, stride=1, groups=1,
                 group=0, offset=(0, 0), route="flat"):
        super().__init__()
        n, channels, height, width = shape
        if (min(shape) < 1 or kernel < 1 or stride < 1 or padding < 0
                or groups < 1 or channels % groups or not 0 <= group < groups
                or len(offset) != 2 or any(v < 0 or v >= kernel for v in offset)):
            raise ValueError("invalid Conv2d patch geometry")
        if route not in ("flat", "spatial"):
            raise ValueError("route must be flat or spatial")
        oh = (height + 2 * padding - kernel) // stride + 1
        ow = (width + 2 * padding - kernel) // stride + 1
        if min(oh, ow) < 1:
            raise ValueError("kernel does not fit padded input")
        self.padding, self.route = padding, route
        self.n, self.channels = n, channels
        self.cin, self.rows = channels // groups, n * oh * ow
        ph, pw = height + 2 * padding, width + 2 * padding
        spatial = ((torch.arange(oh)[:, None] * stride + offset[0]) * pw
                   + torch.arange(ow)[None, :] * stride + offset[1]).flatten()
        channel = torch.arange(group * self.cin, (group + 1) * self.cin)
        if route == "flat":
            indices = (torch.arange(n)[:, None, None] * channels * ph * pw
                       + channel[None, None, :] * ph * pw
                       + spatial[None, :, None]).flatten()
            self.register_buffer("indices", indices)
        else:
            self.register_buffer("spatial", spatial)
            self.register_buffer("channel", channel)

    def forward(self, x):
        padded = F.pad(x.float(), (self.padding,) * 4)
        if self.route == "flat":
            return torch.index_select(padded.reshape(-1), 0, self.indices).reshape(self.rows, self.cin)
        image = padded.reshape(self.n, self.channels, -1)
        patch = torch.index_select(torch.index_select(image, 1, self.channel), 2, self.spatial)
        return patch.permute(0, 2, 1).reshape(self.rows, self.cin).contiguous()
