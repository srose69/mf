# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""Native operations on MF-A tensors (mf.torch.Acts): the arithmetic of a layer
outside the product, with no trip through float. An operation is exact on the
integers of the elements and rounds once into MF16-A, the same bits on every
device.

    import mf.ops
    z = mf.ops.add(x, y)          # also x + y
    z = mf.ops.mul(x, y)          # also x * y

The operations are native on the CPU and on CUDA devices. The norm, the
activation functions and the softmax follow (the exact sums of squares and the
deterministic exponential are the next operations of this module)."""
from .torch import add, mul

__all__ = ["add", "mul"]
