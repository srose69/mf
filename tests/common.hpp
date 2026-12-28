// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// Shared test helpers: tensor filling, bitwise comparison.
#pragma once
#include <cstdio>
#include <random>
#include "../gemm.hpp"
using namespace mf;
[[maybe_unused]] static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; if (fails < 30) { printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

enum Fill { Random, Extreme, Zeros, Sparse };
inline Tensor make(std::mt19937& g, size_t rows, size_t cols, Format f, int scale, int block, Fill fill, bool negscale = false) {
    Tensor t(rows, cols, f, scale, block);
    const uint32_t n = 1u << bits_of(f), sign = n >> 1;
    for (size_t i = 0; i < t.size(); ++i) {
        uint32_t c;
        switch (fill) {
        case Random: c = g() % n; break;
        case Extreme: c = (g() % 3 == 0) ? (sign - 1) | (g() & 1 ? sign : 0) : (sign - 1) | (i & 1 ? sign : 0); break;
        case Zeros: c = (g() % 2) ? 0 : sign; break;
        default: c = (g() % 8 == 0) ? g() % n : ((g() % 2) ? 0 : sign); break;
        }
        t.set(i, c);
    }
    if (block) for (size_t i = 0; i < rows * t.blocks_per_row(); ++i) {
        const size_t nb = t.blocks_per_row();
        uint32_t c = g() % 0x8000u;
        if (negscale && g() % 4 == 0) c |= 0x8000u;
        if (fill == Extreme && !negscale) c = 0x7fff - (g() % 3);
        t.set_bscale(i / nb, i % nb, uint16_t(c));
    }
    return t;
}
inline bool same(const Tensor& a, const Tensor& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols() || a.flags != b.flags || a.format() != b.format() || a.scale() != b.scale()) return false;
    return a.dense_bytes() == b.dense_bytes();
}

// Reference exact sums of all row pairs: M*N values (via ref::dot).
inline std::vector<i128> ref_dots(const Tensor& A, const Tensor& B) {
    ref::Mat a(A), b(B);
    std::vector<i128> d(A.rows() * B.rows());
    for (size_t i = 0; i < A.rows(); ++i) for (size_t j = 0; j < B.rows(); ++j) d[i * B.rows() + j] = ref::dot(a, i, b, j).sum;
    return d;
}
// Output scale putting the largest |sum| near the top of the dst range (shifted by `jitter` binades).
inline int pick_out_scale(const Tensor& A, const Tensor& B, Format dst, int jitter) {
    auto d = ref_dots(A, B);
    u128 mx = 0;
    for (i128 v : d) mx = std::max(mx, detail::mag128(v));
    if (!mx) return 0;
    int q = detail::dot_exponent(A, B);
    // |dot| * 2^q ~ kmax * 2^(scale-h)  =>  scale = q + h + log2(mx) - log2(kmax)
    int s = q + lattice_h(dst) + int(bit_width(mx)) - int(bit_width(u128(qu(dst).kmax))) + 1 + jitter;
    return std::max(min_scale, std::min(max_scale, s));
}
