// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// C interface of the BSMF CPU kernels for the Python checks (ctypes).
#include "bsmf_common.hpp"
extern "C" {
// Weights a (BSMF bytes), activations x (MF8 bytes): exact results acc Q as two's complement halves (M x N each) and MF16 codes with output scale 2^ko.
int bsmf_gemm(const uint8_t* a, size_t na, const uint8_t* x, size_t nx, int ko, int64_t* out_hi, uint64_t* out_lo, uint16_t* out_code) {
    try {
        const bsmf::View A = bsmf::parse(a, na); const bsmf::ActView X = bsmf::parse_act(x, nx);
        std::vector<bsmf::i128> e(A.rows * X.rows);
        bsmf::gemm_exact(A, X, e.data());
        for (size_t i = 0; i < e.size(); ++i) { out_hi[i] = int64_t(e[i] >> 64); out_lo[i] = uint64_t(e[i]); }
        bsmf::gemm_mf16(A, X, ko, out_code);
        return 0;
    } catch (...) { return 1; }
}
// The reference kernel (scalar) with the same outputs.
int bsmf_gemm_ref(const uint8_t* a, size_t na, const uint8_t* x, size_t nx, int ko, int64_t* out_hi, uint64_t* out_lo, uint16_t* out_code) {
    try {
        const bsmf::View A = bsmf::parse(a, na); const bsmf::ActView X = bsmf::parse_act(x, nx);
        std::vector<bsmf::i128> e(A.rows * X.rows); bsmf::Out o; o.exact = e.data(); o.code = out_code; bsmf::mf16_scales(A.t, X.kx, ko, o.mt, o.E);
        bsmf::gemm_ref(A, X, o);
        for (size_t i = 0; i < e.size(); ++i) { out_hi[i] = int64_t(e[i] >> 64); out_lo[i] = uint64_t(e[i]); }
        return 0;
    } catch (...) { return 1; }
}
// The reference encoder of MF8-A activations (bsmf_common.hpp): rows x cols doubles -> activation tensor bytes; out has out_size bytes (16 + rows (align16(cols) + align16(cols / 32)) are needed).
// Returns the byte count, -1 on an error or when out is too small.
int mfa_encode(const double* x, size_t rows, size_t cols, uint8_t* out, size_t out_size) {
    try { const auto d = encode_act_a(x, rows, cols); if (d.size() > out_size) return -1; std::memcpy(out, d.data(), d.size()); return int(d.size()); } catch (...) { return -1; }
}
// The table T of the relative code for the range q (16 entries), for the check against the Python definition.
void bsmf_rel_table(int q, int32_t* out) { bsmf::rel_table(q, out); }
// The rounding of an exact value num 2^E to an MF16 code.
uint16_t bsmf_round_mf16(int64_t hi, uint64_t lo, int E) { return bsmf::round_mf16(bsmf::join128(hi, lo), E); }
// MF16-A. The rounding of num 2^E / mu (mu = 8..15) to an MF16 code, and the scale byte of a block whose largest magnitude is P (P 2^e3 against the scales).
uint16_t bsmf_round_mf16_div(int64_t hi, uint64_t lo, int E, uint32_t mu) { return bsmf::round_mf16_div(bsmf::join128(hi, lo), E, mu); }
uint32_t bsmf_mf16a_need(uint64_t hi, uint64_t lo, int e3) { return bsmf::mf16a_need((bsmf::u128(hi) << 64) | bsmf::u128(lo), e3); }
// Encoding of M x N exact values num (index m N + n, two's complement halves) with the exponent E into MF16-A: codes Y[n][m] (N rows of mf16a_ystride(M)), scale bytes (N rows of mf16a_sstride(M)).
int bsmf_mf16a_encode(const int64_t* hi, const uint64_t* lo, size_t M, size_t N, int E, uint16_t* codes, uint8_t* scales) {
    try {
        std::vector<bsmf::i128> num(M * N); for (size_t i = 0; i < num.size(); ++i) num[i] = bsmf::join128(hi[i], lo[i]);
        bsmf::Out o; o.code = codes; o.scale = scales; o.ystride = bsmf::mf16a_ystride(M); o.sstride = bsmf::mf16a_sstride(M);
        bsmf::mf16a_encode(num.data(), M, N, E, o); return 0;
    } catch (...) { return 1; }
}
// The kernels with the MF16-A output (fast and scalar reference): exact results acc Q (M x N), codes and scale bytes as above, output scale 2^ko.
int bsmf_gemm_a(const uint8_t* a, size_t na, const uint8_t* x, size_t nx, int ko, int64_t* out_hi, uint64_t* out_lo, uint16_t* codes, uint8_t* scales) {
    try {
        const bsmf::View A = bsmf::parse(a, na); const bsmf::ActView X = bsmf::parse_act(x, nx);
        std::vector<bsmf::i128> e(A.rows * X.rows);
        bsmf::gemm_mf16a(A, X, ko, codes, scales, e.data());
        for (size_t i = 0; i < e.size(); ++i) { out_hi[i] = int64_t(e[i] >> 64); out_lo[i] = uint64_t(e[i]); }
        return 0;
    } catch (...) { return 1; }
}
int bsmf_gemm_a_ref(const uint8_t* a, size_t na, const uint8_t* x, size_t nx, int ko, int64_t* out_hi, uint64_t* out_lo, uint16_t* codes, uint8_t* scales) {
    try {
        const bsmf::View A = bsmf::parse(a, na); const bsmf::ActView X = bsmf::parse_act(x, nx);
        std::vector<bsmf::i128> e(A.rows * X.rows); bsmf::Out o; o.exact = e.data(); o.code = codes; o.scale = scales; o.ystride = bsmf::mf16a_ystride(A.rows); o.sstride = bsmf::mf16a_sstride(A.rows);
        bsmf::mf16_scales(A.t, X.kx, ko, o.mt, o.E);
        bsmf::gemm_ref(A, X, o);
        for (size_t i = 0; i < e.size(); ++i) { out_hi[i] = int64_t(e[i] >> 64); out_lo[i] = uint64_t(e[i]); }
        return 0;
    } catch (...) { return 1; }
}
}
