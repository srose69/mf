# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""Smoke an installed restricted wheel, without source-tree library fallback."""
import sys

import numpy as np
import torch
import torch.nn.functional as F

import mf
import mf.torch as mft


def main(weights, act_width):
    def product(width, block, act):
        w = mf.Weights.encode(np.ones((1, 32), dtype=np.float32), width, block)
        x = mf.Acts.encode(np.ones((1, 32), dtype=np.float32), act)
        return mf.gemm(w, x, ko=0).values

    def torch_product(width, block, act):
        w = mft.Weights.from_float(torch.ones(1, 32), width, block)
        x = mft.Acts.from_float(torch.ones(1, 32), act)
        return F.linear(x, w).float()

    for call in (product, torch_product):
        for width, block, act in ((4, 16, act_width), (6, 32, act_width),
                                  (4, 16, 24 - act_width)):
            allowed = weights == f"bsmf{width}_b{block}" and act == act_width
            try:
                y = call(width, block, act)
            except mf.MFError as error:
                if allowed or error.status != 3:
                    raise
            else:
                if not allowed or tuple(y.shape) != (1, 1) or float(y[0, 0]) <= 0:
                    raise AssertionError((weights, width, block, act, y))
    print(f"restricted wheel: {weights}, MF{act_width}-A, NumPy and PyTorch passed")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))