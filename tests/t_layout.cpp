// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// Layout guarantees of every tensor the library emits: 64-byte base, 16-byte rows, zero padding, dense stream.
#include "common.hpp"
static void check_layout(const Tensor& t, const char* what) {
    CHECK(reinterpret_cast<uintptr_t>(t.data()) % 64 == 0, "%s: base not 64-byte aligned", what);
    CHECK(t.row_bytes() % 16 == 0, "%s: row stride %zu", what, t.row_bytes());
    CHECK(t.pcols() % 32 == 0 && t.pcols() >= t.cols(), "%s: pcols %zu cols %zu", what, t.pcols(), t.cols());
    if (t.block()) {
        CHECK(reinterpret_cast<uintptr_t>(t.block_scales()) % 64 == 0, "%s: scales base", what);
        CHECK(t.bs_stride() % 8 == 0 && t.bs_stride() >= t.blocks_per_row(), "%s: scale stride", what);
        CHECK(t.pcols() % size_t(t.block()) == 0, "%s: pcols vs block", what);
        for (size_t r = 0; r < t.rows(); ++r) for (size_t b = t.blocks_per_row(); b < t.bs_stride(); ++b)
            CHECK(t.block_scales_row(r)[b] == 0, "%s: scale padding not zero", what);
    }
    // every bit outside the first `cols` elements of a row (and the 64-byte tail) is zero
    const int w = t.width();
    for (size_t r = 0; r < t.rows(); ++r) {
        const uint8_t* p = t.row(r);
        for (size_t k = t.cols(); k < t.pcols(); ++k) {
            size_t bit = k * size_t(w), j = bit >> 3;
            uint32_t v = (uint32_t(p[j]) | uint32_t(p[j + 1]) << 8 | uint32_t(p[j + 2]) << 16) >> (bit & 7);
            CHECK((v & ((1u << w) - 1)) == 0, "%s: padding element %zu of row %zu not zero", what, k, r);
        }
        for (size_t j = (t.pcols() * size_t(w) + 7) / 8; j < t.row_bytes(); ++j) CHECK(p[j] == 0, "%s: row tail byte", what);
    }
}
int main() {
    std::mt19937 g(9);
    std::normal_distribution<float> nd(0, 1);
    const Format qf[] = {Format::MF4_Q, Format::MF4_U, Format::MF6_Q, Format::MF6_U, Format::MF8_Q, Format::MF8_U, Format::MF16_Q, Format::MF16_U};
    size_t n = 0;
    for (int rep = 0; rep < 200; ++rep) {
        Format f = qf[g() % 8], f2 = qf[g() % 8];
        size_t rows = 1 + g() % 9, cols = 1 + g() % 300;
        std::vector<float> x(std::max<size_t>(rows, 3) * cols); for (auto& v : x) v = nd(g);      // at least three rows: the gemm operand below
        check_layout(quantize(x.data(), rows, cols, f, auto_scale), "quantize");
        for (int block : {32, 64, 128}) check_layout(quantize_blocked(x.data(), rows, cols, f, block), "quantize_blocked");
        Tensor a = quantize(x.data(), rows, cols, f, auto_scale);
        check_layout(requantize(a, f2, 0), "requantize");
        // dense stream round trip
        Tensor back = Tensor::from_dense_bytes(rows, cols, f, a.dense_bytes(), a.scale());
        CHECK(back.dense_bytes() == a.dense_bytes(), "dense round trip");
        for (size_t i = 0; i < a.size(); ++i) CHECK(a.get(i) == back.get(i), "dense element");
        Tensor bb = quantize(x.data(), 3, cols, f2, auto_scale);
        Options o; o.scale = pick_out_scale(a, bb, f, 2);
        check_layout(gemm(a, bb, o), "gemm");
        ++n;
    }
    // known vector: MF6 [1,2,3,4] -> 81 30 10; MF16 [0x3000, 0xB000] -> 00 30 00 B0
    Tensor t6(1, 4, Format::MF6_Q);
    for (uint32_t i = 0; i < 4; ++i) t6.set(0, i, i + 1);
    CHECK(t6.dense_bytes() == std::vector<uint8_t>({0x81, 0x30, 0x10}), "dense stream, MF6 [1,2,3,4]");
    Tensor t16(1, 2, Format::MF16_Q); t16.set(0, 0, 0x3000); t16.set(0, 1, 0xB000);
    CHECK(t16.dense_bytes() == std::vector<uint8_t>({0x00, 0x30, 0x00, 0xB0}), "dense stream, MF16");
    // formats that are not one of the eight storage formats do not build a tensor
    for (Format bad : {Format::Same, Format::Count, Format(200)}) {
        bool threw = false; try { Tensor t(1, 1, bad); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "Tensor accepts format %d", int(bad));
    }
    printf("layout: %zu rounds, %s (%d failures)\n", n, fails ? "FAILED" : "OK", fails);
    return fails != 0;
}
