# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ivan K. (Simple Rose)
"""Quick start: quantize a weight matrix to BSMF4, activations to MF8-A, run the exact kernel, decode the MF16-A output.

Weights   BSMF4, blocks of 8: 4.5 bits per weight (encoder: paper/scripts/bsmf_bytes.py)
Inputs    MF8-A: MF8-U codes with one scale byte per block of 32 values (encoder: C++, called through the C API)
Kernel    bsmf_gemm_a: exact integer accumulation, one rounding to MF16-A (a scale byte per block of 32 outputs)

Usage (repository root):  python3 examples/quickstart.py     (compiles tests/bsmf_capi.cpp with $CXX, default g++, into a temporary directory; needs OpenMP; BSMF_CXXFLAGS adds compiler flags)"""
import ctypes, os, subprocess, sys, tempfile
import numpy as np
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(root, "paper", "scripts"))
from bsmf_bytes import encode

tmp = tempfile.TemporaryDirectory(); so = os.path.join(tmp.name, "libbsmf.so")
subprocess.check_call([os.environ.get("CXX", "g++"), "-O3", "-std=c++17", "-march=native", "-fopenmp", "-shared", "-fPIC", *os.environ.get("BSMF_CXXFLAGS", "").split(), os.path.join(root, "tests", "bsmf_capi.cpp"), "-o", so])
lib = ctypes.CDLL(so)
lib.mfa_encode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]; lib.mfa_encode.restype = ctypes.c_int
lib.bsmf_gemm_a.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int] + [ctypes.c_void_p] * 4

M, N, K = 256, 8, 1024                        # M output features, N tokens, K input features (M and K must be multiples of 32: blocks of 32 outputs, blocks of 32 inputs)
rng = np.random.default_rng(0)
W = rng.laplace(size=(M, K)) * 0.02            # a weight matrix
X = rng.standard_normal((N, K))                # N activation vectors
Y = X @ W.T                                    # float reference

w_bytes = encode(W, 8, 4)                      # BSMF4, blocks of 8
x_buf = ctypes.create_string_buffer(16 + N * (K + 16) + N * (K // 32 + 16))
x_len = lib.mfa_encode(X.ctypes.data, N, K, ctypes.addressof(x_buf), ctypes.sizeof(x_buf))
if x_len < 0: raise RuntimeError("mfa_encode failed")
x_bytes = x_buf.raw[:x_len]

# output scale 2^ko: the smallest block maximum sits near the top of the grid of the smallest scale byte (mu = 8, xi = 0), larger blocks use larger scale bytes.
# That top is K16max * mu * 2^xi * 2^(ko - 16) with K16max = 48126, the lattice integer of the top node of MF16-U: 48126 * 8 / 2^16 = 5.875 2^ko, taken as 5.87 2^ko
ys = ((2 * M + 15) // 16) * 8; ss = (((M + 31) // 32 + 15) // 16) * 16        # row strides of the codes (elements) and of the scale bytes
bm = np.abs(Y).reshape(N, M // 32, 32).max(axis=2); ko = int(np.ceil(np.log2(bm.min() / 5.87)))
hi = np.zeros(M * N, np.int64); lo = np.zeros(M * N, np.uint64); codes = np.zeros(N * ys, np.uint16); scales = np.zeros(N * ss, np.uint8)
rc = lib.bsmf_gemm_a(w_bytes, len(w_bytes), x_bytes, len(x_bytes), ko, hi.ctypes.data, lo.ctypes.data, codes.ctypes.data, scales.ctypes.data)
if rc != 0: raise RuntimeError(f"bsmf_gemm_a failed with code {rc}")

c = codes.reshape(N, ys)[:, :M].astype(np.int64); sc = scales.reshape(N, ss)[:, :(M + 31) // 32]
m = c & 0x7FFF; k16 = np.where(m <= 17408, m, 2 * m - 17408) * np.where(c & 0x8000, -1.0, 1.0)      # lattice integer of MF16-U, with sign
mu, xi = 8 + (sc & 7).astype(np.int64), (sc >> 3).astype(np.int64)
Yq = k16 * np.repeat(mu * 2.0 ** xi, 32, axis=1) * 2.0 ** (ko - 16)                                  # value = K16 * mu * 2^xi * 2^(ko - 16)

sqnr = 10 * np.log10((Y ** 2).sum() / ((Y - Yq) ** 2).sum())
print(f"weights {len(w_bytes) * 8 / (M * K):.3f} bits/weight, activations {len(x_bytes) * 8 / (N * K):.3f} bits/value, output scale bytes {np.unique(sc).size} distinct")
print(f"SQNR of the output Y = X W^T: {sqnr:.1f} dB")
