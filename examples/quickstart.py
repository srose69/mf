# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""Quick start: encodes a weight matrix as BSMF4, the activations as MF16-A,
runs the exact product and compares its output with the float product.

Weights     BSMF4 with blocks of 8: 4.5 bits per weight.
Inputs      MF16-A: MF16 codes with a scale byte per block of 32 values.
Product     exact integer accumulation, one rounding to MF16-A.

Usage (after `pip install multifloat`):

    python3 examples/quickstart.py

or from the repository root, after `cmake --preset release` and a build:

    PYTHONPATH=python python3 examples/quickstart.py
"""
import numpy as np

import mf

M, N, K = 256, 8, 1024  # output features, tokens, input features
rng = np.random.default_rng(0)
W = rng.laplace(size=(M, K)) * 0.02  # a weight matrix
X = rng.standard_normal((N, K))  # N activation vectors
Y = X @ W.T  # the float product

w = mf.Weights.encode(W, width=4, block=8)
x = mf.Acts.encode(X, width=16)
y = mf.gemm(w, x)  # y.values: N x M float32, the MF16-A output

sqnr = 10 * np.log10((Y**2).sum() / ((Y - y.values) ** 2).sum())
bits_per_weight = len(w.to_bytes()) * 8 / (M * K)
bits_per_value = len(x.to_bytes()) * 8 / (N * K)
print(
    f"weights {bits_per_weight:.3f} bits per weight, "
    f"activations {bits_per_value:.3f} bits per value"
)
print(f"SQNR of Y = X W^T: {sqnr:.1f} dB")
