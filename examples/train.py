# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""Quantization-aware training with BSMF4 weights and MF16-A activations.

The float master weights are the parameters. Each step encodes them as BSMF4,
runs the product in MF and updates the masters with the gradient of a
straight-through estimator: the backward pass treats the encoders as the
identity and multiplies by the quantized operands. The trained masters are then
encoded once and served by `mf.torch.Linear`.

The gradient of the library is the float-input one of `mf.torch.Linear` (dX
only, fixed weights); the weight gradient below is this script's own, and the
native MF operations have no gradients yet (TODO).

Usage (after `pip install "multifloat[torch]"`):

    python3 examples/train.py [--device cpu|cuda:0] [--steps 100]
"""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

import mf
import mf.torch as mft

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cuda" if mf.has_cuda() else "cpu")
parser.add_argument("--steps", type=int, default=100)
args = parser.parse_args()
device = args.device

WIDTH, BLOCK = 4, 16  # BSMF4, blocks of 16


class MFLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, master):
        w = mft.Weights.from_float(master, WIDTH, BLOCK, device=x.device)
        a = mft.Acts.from_float(x, width=16)
        y = F.linear(a, w)
        ctx.save_for_backward(a.float(), w.float())
        return y.float()

    @staticmethod
    def backward(ctx, grad):
        a, w = ctx.saved_tensors
        return grad @ w, grad.T @ a


class MFLinear(nn.Module):
    """y = x W^T with W kept in float and multiplied in BSMF4."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.master = nn.Parameter(torch.empty(outputs, inputs))
        nn.init.kaiming_uniform_(self.master, a=5**0.5)

    def forward(self, x):
        return MFLinearFn.apply(x, self.master)


# A toy task: 10 overlapping Gaussian clusters in 64 dimensions.
FEATURES, CLASSES, HIDDEN = 64, 10, 128
torch.manual_seed(0)
centers = torch.randn(CLASSES, FEATURES) * 0.35
labels = torch.randint(0, CLASSES, (2048,))
data = (centers[labels] + torch.randn(2048, FEATURES)).to(device)
labels = labels.to(device)

model = nn.Sequential(
    MFLinear(FEATURES, HIDDEN),
    nn.ReLU(),
    MFLinear(HIDDEN, HIDDEN),
    nn.ReLU(),
    nn.Linear(HIDDEN, CLASSES),  # the head stays in float
).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

for step in range(1, args.steps + 1):
    index = torch.randint(0, len(data), (256,), device=device)
    loss = F.cross_entropy(model(data[index]), labels[index])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step == 1 or step % 20 == 0:
        print(f"step {step:3d}  loss {loss.item():.4f}")

# Deployment: encode the trained masters once; the product is the same.
served = nn.Sequential(
    mft.Linear(mft.Weights.from_float(model[0].master, WIDTH, BLOCK)),
    nn.ReLU(),
    mft.Linear(mft.Weights.from_float(model[2].master, WIDTH, BLOCK)),
    nn.ReLU(),
    model[4],
).to(device)
with torch.no_grad():
    accuracy = (served(data).argmax(-1) == labels).float().mean().item()
print(f"device {device}: accuracy {accuracy:.3f} with BSMF{WIDTH} weights")
