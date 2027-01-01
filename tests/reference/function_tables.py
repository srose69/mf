#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""The tables of the reference functions (kernels/reference/functions.hpp).

  function_tables.py            prints the header kernels/reference/
                                function_tables.hpp
  function_tables.py --check F  exits with 1 unless the file F is that header
  function_tables.py --device   prints the tables of the device chains
                                (kernels/cuda/math/function_tables.cuh): the
                                same words, those the chains of the device read
  function_tables.py --device --check F

Every constant is a 32-bit word computed with mpmath at 300 bits."""
import re
import sys

from mpmath import cos, mp, mpf, log, nint, pi, sqrt, taylor

mp.prec = 300
INTERVALS = 192
RECIPROCAL_INTERVALS = 512


def log1p_slope(u):
    """Returns log2(1 + u) / u."""
    return log(1 + u) / (u * log(2))


def fixed(value, bits):
    """Returns `value` times 2^bits rounded to an integer."""
    return int(nint(value * mpf(2) ** bits))


def unsigned_words(values, per_line=4):
    return "\n".join(
        "    " + " ".join("0x%08Xu," % v for v in values[s : s + per_line])
        for s in range(0, len(values), per_line)
    )


def signed_words(values, per_line=4):
    return "\n".join(
        "    " + " ".join("%d," % v for v in values[s : s + per_line])
        for s in range(0, len(values), per_line)
    )


# The tables that the chains of the device read (kernels/cuda/math).
DEVICE_TABLES = (
    "kLn2",
    "kLog2e",
    "kLog2Mu",
    "kExp2Coarse",
    "kExp2Fine",
    "kLog2Scale1",
    "kLog2Residual1",
    "kLog2Table1",
    "kLog2Table2",
    "kLog2Table3",
    "kLog1pA0",
    "kLog1pCoefficients",
    "kReciprocalPolynomial",
    "kRsqrtStage1",
    "kSqrtStage2",
    "kSqrtStage3",
    "kGeluCubic",
    "kGeluScale",
    "kTanhSeries",
)


def device_header(pieces):
    """Returns the device header: the pieces of `header` that hold a table of
    DEVICE_TABLES, the arrays in device memory."""
    out = [
        """// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The tables of the chains on the device (kernels/cuda/math): the output of
// tests/reference/function_tables.py --device, the words of
// kernels/reference/function_tables.hpp, which the test
// python_function_tables_cuda compares with this file.
#ifndef MF_KERNELS_CUDA_MATH_FUNCTION_TABLES_CUH_
#define MF_KERNELS_CUDA_MATH_FUNCTION_TABLES_CUH_

#include <cstdint>

// clang-format off
namespace mf::cuda::kernels::tables {
"""
    ]
    for piece in pieces[1:-1]:
        if any(name in piece for name in DEVICE_TABLES):
            out.append(
                re.sub(
                    r"inline constexpr (u?int32_t) (\w+)\[",
                    r"static __device__ const \1 \2[",
                    piece,
                )
            )
    out.append(
        "}  // namespace mf::cuda::kernels::tables\n"
        "// clang-format on\n\n"
        "#endif  // MF_KERNELS_CUDA_MATH_FUNCTION_TABLES_CUH_\n"
    )
    return "\n".join(out)


def header(device=False):
    ln2 = log(2)
    # 2^(j / 256) - 1 and 2^(j / 65536) - 1, 32 fractional bits.
    coarse = [fixed(mpf(2) ** (mpf(j) / 256) - 1, 32) for j in range(256)]
    fine = [fixed(mpf(2) ** (mpf(j) / 65536) - 1, 32) for j in range(256)]
    # The first stage of log2: c1 ~ 1 / (1 + a) for the top six bits j of the
    # fraction, a = j / 64, as an integer of 10 bits.
    recip1 = [
        int(nint(mpf(1024) / (1 + (mpf(j) + mpf(1) / 2) / 64)))
        for j in range(64)
    ]
    scale1 = [r << 22 for r in recip1]
    residual1 = [
        fixed((1 + mpf(j) / 64) * recip1[j] / 1024 - 1, 32) for j in range(64)
    ]
    logs1 = [fixed(log(mpf(1024) / recip1[j], 2), 31) for j in range(64)]
    # The second and third stages: 1 + d with d = (64 - j) / 2^12 and
    # (64 - j) / 2^18, and -log2(1 + d).
    logs2 = [fixed(log(mpf(2) ** 12 / (4160 - j), 2), 31) for j in range(128)]
    logs3 = [fixed(log(mpf(2) ** 18 / (262208 - j), 2), 31) for j in range(128)]
    mu_logs = [fixed(log(mpf(8 + i) / 8, 2), 31) for i in range(8)]
    # log2(1 + u) = u g(u) for u in [-1/2, 1): g = log2(1 + u) / u on 192
    # intervals of 2^-7 around the centres c_j, as the polynomial of degree 3
    # in t = (u - c_j) / 2^-7, |t| <= 1/2: the coefficients c_k 2^(-7 k) in Q30.
    log1p_a0 = []
    log1p_rest = []
    for j in range(INTERVALS):
        centre = mpf(-1) / 2 + (mpf(j) + mpf(1) / 2) / 128
        coefficients = [
            fixed(c * (mpf(1) / 128) ** k, 30)
            for k, c in enumerate(taylor(log1p_slope, centre, 3))
        ]
        log1p_a0.append(coefficients[0])
        log1p_rest.append(coefficients[1:])
    # The reciprocal square root by the stages of the reciprocal: 1 / sqrt(1 +
    # f) = sqrt(c1) sqrt(c2) sqrt(c3) / sqrt(1 + r3), each factor as its offset
    # from 1. The first stage has a second row for an odd exponent, where the
    # mantissa is 2 (1 + f).
    rsqrt1 = [
        [
            fixed(sqrt(mpf(recip1[j]) / 1024) - 1, 32),
            fixed(sqrt(mpf(recip1[j]) / 2048) - 1, 32),
        ]
        for j in range(64)
    ]
    sqrt2 = [fixed(sqrt(1 + mpf(64 - j) / 2**12) - 1, 32) for j in range(128)]
    sqrt3 = [fixed(sqrt(1 + mpf(64 - j) / 2**18) - 1, 32) for j in range(128)]
    # GELU: x (1 + 0.044715 x^2) 2 sqrt(2 / pi) is the argument of the sigmoid;
    # tanh(x) = x (1 + a1 t + ... + a6 t^6), t = x^2, for |x| below 1/4.
    gelu_cubic = fixed(mpf("0.044715"), 32)
    gelu_scale = fixed(2 * sqrt(2 / pi), 30)
    tanh_series = [
        fixed(c, 32)
        for c in (
            mpf(-1) / 3,
            mpf(2) / 15,
            mpf(-17) / 315,
            mpf(62) / 2835,
            mpf(-1382) / 155925,
            mpf(21844) / 6081075,
        )
    ]
    # 1 / (1 + f) - 1 for f in [0, 1) on RECIPROCAL_INTERVALS intervals, as the
    # quadratic a0 + a1 t + a2 t^2 in t = (f - c) N, |t| <= 1/2, through the
    # Chebyshev nodes of the interval (nearly the best of its degree).
    reciprocal = []
    nodes = [cos(pi * (2 * k + 1) / 6) / 2 for k in range(3)]
    for j in range(RECIPROCAL_INTERVALS):
        centre = (mpf(j) + mpf(1) / 2) / RECIPROCAL_INTERVALS
        values = [
            1 / (1 + centre + t / RECIPROCAL_INTERVALS) - 1 for t in nodes
        ]
        d01 = (values[1] - values[0]) / (nodes[1] - nodes[0])
        d12 = (values[2] - values[1]) / (nodes[2] - nodes[1])
        a2 = (d12 - d01) / (nodes[2] - nodes[0])
        a1 = d01 - a2 * (nodes[0] + nodes[1])
        a0 = values[0] - a1 * nodes[0] - a2 * nodes[0] ** 2
        row = [fixed(a, 32) for a in (a0, a1, a2)]
        # The evaluation must not leave the signed word at the ends of the
        # interval: lift a0 by the step the last row would go below -1/2.
        for t in (-(2**31), 2**31 - 512):
            p = row[1] + ((t * row[2]) >> 32)
            row[0] += max(0, -(2**31) - (row[0] + ((t * p) >> 32)))
        reciprocal.append(row + [0])
    out = []
    out.append(
        """// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The tables of the reference functions (functions.hpp): the output of
// tests/reference/function_tables.py (mpmath at 300 bits), which the test
// python_function_tables compares with this file. Every entry is a 32-bit
// word; the comment of a table says where its binary point is.
#ifndef MF_KERNELS_REFERENCE_FUNCTION_TABLES_HPP_
#define MF_KERNELS_REFERENCE_FUNCTION_TABLES_HPP_

#include <cstdint>

// clang-format off
namespace mf::reference {
"""
    )
    out.append(
        "// ln 2 with 32 fractional bits, and 2^16 / ln 2 as an integer.\n"
        "inline constexpr uint32_t kLn2 = 0x%08Xu;\n"
        "inline constexpr int32_t kInvLn2 = %d;\n"
        % (fixed(ln2, 32), fixed(1 / ln2, 16))
    )
    log2e = 1 / ln2
    log2e_high = int(log2e * mpf(2) ** 31)
    log2e_low = fixed(log2e * mpf(2) ** 31 - log2e_high, 32)
    out.append(
        "// log2(e) 2^31 as two words: the high word (the integer part of it) and\n"
        "// the low word (its fraction, 32 bits).\n"
        "inline constexpr uint32_t kLog2e[2] = {0x%08Xu, 0x%08Xu};\n"
        % (log2e_high, log2e_low)
    )
    out.append(
        "// log2(mu / 8) for the mantissa mu = 8 + i of a scale byte, i = 0 .. 7,\n"
        "// 31 fractional bits.\n"
        "inline constexpr uint32_t kLog2Mu[8] = {\n%s\n};\n"
        % unsigned_words(mu_logs)
    )
    out.append(
        "// 2^(j / 256) - 1 for j = 0 .. 255, 32 fractional bits.\n"
        "inline constexpr uint32_t kExp2Coarse[256] = {\n%s\n};\n"
        % unsigned_words(coarse)
    )
    out.append(
        "// 2^(j / 65536) - 1 for j = 0 .. 255, 32 fractional bits.\n"
        "inline constexpr uint32_t kExp2Fine[256] = {\n%s\n};\n"
        % unsigned_words(fine)
    )
    out.append(
        "// The first stage of log2, for the top six bits j of the fraction of the\n"
        "// mantissa: c1 / 1024 with c1 = 1024 / (1 + (j + 1/2) / 64) rounded (32\n"
        "// fractional bits), (1 + j / 64) c1 / 1024 - 1 (32 fractional bits, signed)\n"
        "// and log2(1024 / c1) (31 fractional bits).\n"
        "inline constexpr uint32_t kLog2Scale1[64] = {\n%s\n};\n"
        "inline constexpr int32_t kLog2Residual1[64] = {\n%s\n};\n"
        "inline constexpr uint32_t kLog2Table1[64] = {\n%s\n};\n"
        % (
            unsigned_words(scale1),
            signed_words(residual1),
            unsigned_words(logs1),
        )
    )
    out.append(
        "// The second stage: log2(2^12 / (4160 - j)), 31 fractional bits, signed.\n"
        "inline constexpr int32_t kLog2Table2[128] = {\n%s\n};\n"
        % signed_words(logs2)
    )
    out.append(
        "// The third stage: log2(2^18 / (262208 - j)), 31 fractional bits, signed.\n"
        "inline constexpr int32_t kLog2Table3[128] = {\n%s\n};\n"
        % signed_words(logs3)
    )
    out.append(
        "// log2(1 + u) = u g(u), g(u) = log2(1 + u) / u, for u in [-1/2, 1): the\n"
        "// interval j of width 2^-7 has the centre c = -1/2 + (j + 1/2) 2^-7 and\n"
        "// g(u) = a0 + a1 t + a2 t^2 + a3 t^3, t = (u - c) 2^7, |t| <= 1/2, with a0\n"
        "// in kLog1pA0 (unsigned) and a1, a2, a3 in kLog1pCoefficients (signed),\n"
        "// all in Q30: a_k is g^(k)(c) / k! 2^(-7 k) 2^30 rounded.\n"
        "inline constexpr uint32_t kLog1pA0[%d] = {\n%s\n};\n"
        "inline constexpr int32_t kLog1pCoefficients[%d][3] = {\n%s\n};\n"
        % (
            INTERVALS,
            unsigned_words(log1p_a0),
            INTERVALS,
            "\n".join("    {%d, %d, %d}," % tuple(row) for row in log1p_rest),
        )
    )
    out.append(
        "// The reciprocal: 1 / (1 + f) - 1 for the fraction f, the interval j of\n"
        "// the top nine bits with the centre c = (j + 1/2) / 512, as a0 + a1 t + a2\n"
        "// t^2, t = (f - c) 512, |t| <= 1/2, the rows (a0, a1, a2, 0) in Q32 (the\n"
        "// fourth word pads the row to 16 bytes).\n"
        "inline constexpr int32_t kReciprocalPolynomial[%d][4] = {\n%s\n};\n"
        % (
            RECIPROCAL_INTERVALS,
            "\n".join(
                "    {%d, %d, %d, %d}," % tuple(row) for row in reciprocal
            ),
        )
    )
    out.append(
        "// The reciprocal square root, first stage: sqrt(c1) - 1 for an even\n"
        "// exponent (row 0) and sqrt(c1 / 2) - 1 for an odd one (row 1), 32\n"
        "// fractional bits, signed.\n"
        "inline constexpr int32_t kRsqrtStage1[64][2] = {\n%s\n};\n"
        % "\n".join("    {%d, %d}," % tuple(row) for row in rsqrt1)
    )
    out.append(
        "// The second and third stages: sqrt(1 + d) - 1 for d = (64 - j) / 2^12\n"
        "// and d = (64 - j) / 2^18, 32 fractional bits, signed.\n"
        "inline constexpr int32_t kSqrtStage2[128] = {\n%s\n};\n"
        "inline constexpr int32_t kSqrtStage3[128] = {\n%s\n};\n"
        % (signed_words(sqrt2), signed_words(sqrt3))
    )
    out.append(
        "// The constants of the activations: 0.044715 with 32 fractional bits and\n"
        "// 2 sqrt(2 / pi) with 30 of GELU, and the coefficients a1 .. a6 of\n"
        "// tanh(x) = x (1 + a1 t + ... + a6 t^6), t = x^2, with 32 fractional bits\n"
        "// (signed).\n"
        "inline constexpr uint32_t kGeluCubic = 0x%08Xu;\n"
        "inline constexpr uint32_t kGeluScale = 0x%08Xu;\n"
        "inline constexpr int32_t kTanhSeries[6] = {\n%s\n};\n"
        % (gelu_cubic, gelu_scale, signed_words(tanh_series, 3))
    )
    out.append(
        "}  // namespace mf::reference\n"
        "// clang-format on\n\n"
        "#endif  // MF_KERNELS_REFERENCE_FUNCTION_TABLES_HPP_\n"
    )
    return device_header(out) if device else "\n".join(out)


def main(argv):
    args = argv[1:]
    device = "--device" in args
    text = header(device)
    if "--check" in args:
        with open(args[args.index("--check") + 1], encoding="utf-8") as f:
            return 0 if f.read() == text else 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
