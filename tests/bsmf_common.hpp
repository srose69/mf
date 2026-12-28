// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// Random valid BSMF weight tensors and MF8 activation tensors for tests and benchmarks.
#pragma once
#include <random>
#include "../bsmf/cpu/bsmf.hpp"
// Valid byte layout with random element codes, relative codes and range q of the relative code; row codes in the upper half of the lattice, or all at the top if `extreme`.
inline std::vector<uint8_t> random_tensor(std::mt19937& g, size_t rows, size_t cols, int w, int b, bool extreme = false) {
    using bsmf::align16;
    const size_t nb = cols / size_t(b), rs = align16((nb + 1) / 2), es = align16((cols * size_t(w) + 7) / 8);
    std::vector<uint8_t> d(align16(20) + align16(rows) + rs * rows + es * rows, 0);
    std::memcpy(d.data(), "BSMF", 4); d[4] = uint8_t(w); d[5] = uint8_t(b); d[6] = uint8_t(bsmf::kQMin + int(g() % uint32_t(bsmf::kQMax - bsmf::kQMin + 1)));
    const uint32_t r = uint32_t(rows), c = uint32_t(cols); const float t = 1.0f;
    std::memcpy(d.data() + 8, &r, 4); std::memcpy(d.data() + 12, &c, 4); std::memcpy(d.data() + 16, &t, 4);
    const size_t rc = align16(20), rel = rc + align16(rows), el = rel + rs * rows;
    for (size_t i = 0; i < rows; ++i) d[rc + i] = extreme ? 255 : uint8_t(128 + g() % 128);
    for (size_t i = rel; i < el; ++i) d[i] = extreme ? 0 : uint8_t(g());
    for (size_t i = 0; i < rows; ++i) {                              // only the bits of the first `cols` elements; padding stays zero
        const size_t nbytes = (cols * size_t(w) + 7) / 8;
        for (size_t j = 0; j < nbytes; ++j) d[el + i * es + j] = uint8_t(g());
        if ((cols * size_t(w)) % 8) d[el + i * es + nbytes - 1] &= uint8_t((1u << ((cols * size_t(w)) % 8)) - 1);
    }
    return d;
}
// Every element at the top node, positive sign (or random signs: neg_alt); with random_tensor(..., extreme = true), which sets every relative code to 0 and every row code to the
// top, all products have the same sign and the largest magnitude.
inline void saturate(std::vector<uint8_t>& d, bool neg_alt, std::mt19937& g) {
    bsmf::View v = bsmf::parse(d.data(), d.size());
    uint8_t* el = const_cast<uint8_t*>(v.elem);
    for (size_t r = 0; r < v.rows; ++r) {
        uint8_t* p = el + r * v.el_stride;
        std::memset(p, 0, v.el_stride);
        for (size_t k = 0; k < v.cols; ++k) {
            const uint32_t top = (1u << (v.w - 1)) - 1, code = top | ((neg_alt && (g() & 1)) ? (1u << (v.w - 1)) : 0);
            for (int bit = 0; bit < v.w; ++bit) if ((code >> bit) & 1) { const size_t pos = k * size_t(v.w) + size_t(bit); p[pos >> 3] |= uint8_t(1u << (pos & 7)); }
        }
    }
}
// Random MF8 activations: every code is valid; extreme: only the top magnitude with a random sign. mfa: MF8-A with a scale byte per block of 32 (any byte 0..127;
// extreme: one of the corner cases x = 0 / 15 with mu = 8 / 15).
inline std::vector<uint8_t> random_act(std::mt19937& g, size_t rows, size_t cols, int kx = 0, bool extreme = false, bool mfa = false) {
    const size_t st = bsmf::align16(cols), sst = mfa ? bsmf::align16(cols / 32) : 0;
    std::vector<uint8_t> d(16 + st * rows + sst * rows, 0); std::memcpy(d.data(), "MFAC", 4); d[4] = 8; d[5] = mfa ? 1 : 0;
    const int16_t k16 = int16_t(kx); const uint32_t r = uint32_t(rows), c = uint32_t(cols);
    std::memcpy(d.data() + 6, &k16, 2); std::memcpy(d.data() + 8, &r, 4); std::memcpy(d.data() + 12, &c, 4);
    for (size_t i = 0; i < rows; ++i) for (size_t k = 0; k < cols; ++k) d[16 + i * st + k] = extreme ? uint8_t(127 | ((g() & 1) << 7)) : uint8_t(g());
    static const uint8_t corner[4] = {0, 7, 120, 127};
    if (mfa) for (size_t i = 0; i < rows; ++i) for (size_t j = 0; j < cols / 32; ++j) d[16 + st * rows + i * sst + j] = extreme ? corner[g() & 3] : uint8_t(g() & 127);
    return d;
}
// Every activation at the top node with sign +, or with alternating random signs; MF8-A: every scale byte at the largest value (x = 15, mu = 15).
inline void saturate_act(std::vector<uint8_t>& d, bool neg_alt, std::mt19937& g) {
    bsmf::ActView v = bsmf::parse_act(d.data(), d.size()); uint8_t* c = const_cast<uint8_t*>(v.codes);
    for (size_t i = 0; i < v.rows; ++i) for (size_t k = 0; k < v.cols; ++k) c[i * v.stride + k] = uint8_t(127 | ((neg_alt && (g() & 1)) ? 0x80 : 0));
    if (v.scale) for (size_t i = 0; i < v.rows; ++i) for (size_t j = 0; j < v.cols / 32; ++j) const_cast<uint8_t*>(v.scale)[i * v.sstride + j] = 127;
}
// Reference encoder of MF8-A (x: rows x cols doubles, cols % 32 == 0). The scale of a block is the smallest mu 2^x (mu = 8..15) not below amax / 182 2^-kx 32 (nothing
// clips; mu = 16 carries into x + 1); kx puts the smallest nonzero block at x = 0; x is clamped to 0..15; a zero block gets byte 0. Elements round to the nearest MF8-U node,
// ties toward the smaller magnitude: y = |v| 32 / (mu 2^(x + kx)) against the midpoints of K.
inline int mf8a_ceil_log2(double r) { int e; const double f = std::frexp(r, &e); return f == 0.5 ? e - 1 : e; }
inline std::vector<uint8_t> encode_act_a(const double* x, size_t rows, size_t cols) {
    const size_t nblk = cols / 32, st = bsmf::align16(cols), sst = bsmf::align16(nblk);
    std::vector<double> q(rows * nblk); double qmin = 0;
    for (size_t i = 0; i < rows; ++i) for (size_t j = 0; j < nblk; ++j) {
        double am = 0; for (size_t k = 0; k < 32; ++k) am = std::max(am, std::fabs(x[i * cols + 32 * j + k]));
        q[i * nblk + j] = am * 32.0 / 182.0; if (am > 0 && (qmin == 0 || q[i * nblk + j] < qmin)) qmin = q[i * nblk + j];
    }
    const int kx = qmin > 0 ? mf8a_ceil_log2(qmin / 8.0) : 0;
    std::vector<uint8_t> d(16 + st * rows + sst * rows, 0); std::memcpy(d.data(), "MFAC", 4); d[4] = 8; d[5] = 1;
    const int16_t k16 = int16_t(kx); const uint32_t r32 = uint32_t(rows), c32 = uint32_t(cols);
    std::memcpy(d.data() + 6, &k16, 2); std::memcpy(d.data() + 8, &r32, 4); std::memcpy(d.data() + 12, &c32, 4);
    double node[128], mid[127]; for (int m = 0; m < 128; ++m) node[m] = bsmf::element_k(8, uint32_t(m)); for (int m = 0; m < 127; ++m) mid[m] = (node[m] + node[m + 1]) / 2;
    for (size_t i = 0; i < rows; ++i) for (size_t j = 0; j < nblk; ++j) {
        int mu = 8, xe = 0;
        if (q[i * nblk + j] > 0) {
            const double rr = std::ldexp(q[i * nblk + j], -kx);
            if (rr > 8) { int e; std::frexp(rr, &e); xe = std::max(0, e - 4); mu = int(std::ceil(std::ldexp(rr, -xe))); if (mu > 15) { mu = 8; ++xe; } if (mu < 8) mu = 8; if (xe > 15) { xe = 15; mu = 15; } }
        }
        d[16 + st * rows + i * sst + j] = uint8_t(8 * xe + (mu - 8));
        const double s = std::ldexp(double(mu), xe + kx);
        for (size_t k = 0; k < 32; ++k) {
            const double v = x[i * cols + 32 * j + k], y = std::fabs(v) * 32.0 / s;
            const int m = int(std::lower_bound(mid, mid + 127, y) - mid);
            d[16 + i * st + 32 * j + k] = uint8_t(m | ((v < 0 && m > 0) ? 0x80 : 0));
        }
    }
    return d;
}
// Operands for the scale rule of MF16-A at its exact boundary: each weight row has one nonzero element (K = 1, random sign, a row in eight holds zero, the first row of every block of 32 rows
// is positive), each token one nonzero activation (K = 1) with the scale byte 8 x' (mu 8, x' = 0 .. 5), the tensor scale t has the significand mt = 24063 2^9 (Kmax / 2 = 24063)
// and the row scale Q of a block is m 2^j (m = 8..15). The largest output of a block is then exactly (m - 8, x) of the scale rule for x = j + x' + const: moving the output scale ko
// moves the boundary over the exponents, and floor (x < 0) and saturation (x > 15) occur too.
inline void make_boundary(std::mt19937& g, int w, int b, size_t M, size_t N, size_t K, std::vector<uint8_t>& da, std::vector<uint8_t>& dx) {
    std::vector<int> good;
    for (int r = 1; r < 256; ++r) { int64_t q = bsmf::kQ.q[r]; int j = 0; while (q >= 16 && !(q & 1)) { q >>= 1; ++j; } if (q >= 8 && q < 16) good.push_back(r); }
    da = random_tensor(g, M, K, w, b, false); const bsmf::View A0 = bsmf::parse(da.data(), da.size());
    const float t = 12320256.0f / 16777216.0f; std::memcpy(da.data() + 16, &t, 4);
    uint8_t* el = const_cast<uint8_t*>(A0.elem); uint8_t* rc = const_cast<uint8_t*>(A0.rowcode); uint8_t* rel = const_cast<uint8_t*>(A0.relcode);
    std::memset(el, 0, A0.el_stride * M); std::memset(rel, 0, A0.rel_stride * M);
    std::vector<int> rho((M + 31) / 32); for (auto& r : rho) r = good[g() % good.size()];
    for (size_t i = 0; i < M; ++i) { rc[i] = uint8_t(rho[i / 32]); const unsigned r = g() % 8; el[i * A0.el_stride] = r == 0 ? 0 : uint8_t(1u | ((g() & 1) ? (1u << (w - 1)) : 0u)); }
    for (size_t i = 0; i < M; i += 32) el[i * A0.el_stride] = 1;
    dx = random_act(g, N, K, 0, false, true); const bsmf::ActView X0 = bsmf::parse_act(dx.data(), dx.size());
    uint8_t* xc = const_cast<uint8_t*>(X0.codes); uint8_t* xs = const_cast<uint8_t*>(X0.scale);
    for (size_t n = 0; n < N; ++n) { std::memset(xc + n * X0.stride, 0, X0.stride); xc[n * X0.stride] = 1; std::memset(xs + n * X0.sstride, 0, X0.sstride); xs[n * X0.sstride] = uint8_t(8 * (g() % 6)); }
}
