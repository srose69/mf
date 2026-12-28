// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// Checks quant.hpp: the block quantizer against the exact rational encoder of the library (the block scale codes are read from the output, not
// recomputed), dequantization, unpacking.
#include <cstdio>
#include <random>
#include "../quant.hpp"
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; if (fails < 30) { printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)
using namespace mf;

int main() {
    std::mt19937 g(77);
    std::normal_distribution<float> nd(0, 1);
    // 1. unblocked quantize == per-element convert; auto_scale does not saturate
    for (int f = 0; f < int(Format::Count); ++f) {
        std::vector<float> x(3001);
        for (auto& v : x) v = nd(g) * (g() % 5 ? 1.f : 100.f);
        x[5] = 0.f; x[6] = -0.f;
        for (int sc : {0, -4, 9, auto_scale}) {
            Tensor t = quantize(x.data(), 1, x.size(), Format(f), sc);
            for (size_t i = 0; i < x.size(); ++i) {
                uint32_t b; memcpy(&b, &x[i], 4);
                Result r = convert(b, Source::FP32, Format(f), t.scale());
                CHECK(t.get(i) == r.code, "quantize f=%d sc=%d i=%zu", f, sc, i);
            }
            if (sc == auto_scale) CHECK(!(t.flags & OF), "auto scale saturates f=%d", f);
        }
    }
    // 2. bf16/fp16 sources agree with FP32 for the same values
    {
        std::vector<uint16_t> h(5000); for (auto& v : h) v = uint16_t(g());
        for (auto s : {Source::FP16, Source::BF16}) {
            Tensor a = quantize(h.data(), 50, 100, s, Format::MF8_Q, -3);
            for (size_t i = 0; i < h.size(); ++i) {
                Result r = convert(h[i], s, Format::MF8_Q, -3);
                CHECK(a.get(i) == r.code, "src16 i=%zu", i);
            }
        }
    }
    // 3. blocked: codes equal the exact rational encoding
    for (Format f : {Format::MF4_Q, Format::MF4_U, Format::MF6_Q, Format::MF6_U, Format::MF8_Q, Format::MF8_U, Format::MF16_Q, Format::MF16_U}) {
        for (int block : {32, 64, 128}) for (Search se : {Search::Absmax, Search::Mse}) {
            const size_t rows = 7, cols = 256;
            std::vector<float> x(rows * cols);
            for (auto& v : x) v = nd(g) * float(std::ldexp(1.0, int(g() % 5) - 2));
            // partly pre-quantized values: hits on nodes and midpoints
            for (size_t i = 0; i < x.size(); i += 7) x[i] = float(int(g() % 33) - 16) / 8.f;
            QuantOptions o; o.search = se;
            Tensor t = quantize_blocked(x.data(), rows, cols, f, block, o);
            const QU& q = qu(f); const QU& sq = qu(scale_format);
            for (size_t i = 0; i < x.size(); ++i) {
                uint32_t c = t.bscale(i / cols, (i % cols) / size_t(block));
                int64_t is = qu_dec(sq, c);
                uint32_t b; memcpy(&b, &x[i], 4);
                Input v = split(b, Source::FP32);
                Result want;
                if (!is) want = {v.neg ? q.sign : 0u, 0};
                else {
                    int e1 = v.q + q.h + scale_h - t.scale();
                    if (!v.m) want = {v.neg ? q.sign : 0u, 0};
                    else if (e1 > 60) want = {(v.neg ? q.sign : 0u) | (q.sign - 1), OF | NX};
                    else if (e1 < -60) want = {v.neg ? q.sign : 0u, 0};
                    else want = qu_encode_ratio(q, u128(v.m) << (e1 > 0 ? e1 : 0), u128(is) << (e1 < 0 ? -e1 : 0), v.neg);
                }
                CHECK(t.get(i) == want.code, "blocked f=%s block=%d i=%zu got %x want %x", name(f), block, i, t.get(i), want.code);
            }
            // dequantization: report SQNR
            auto y = dequantize(t);
            double se_ = 0, sx = 0;
            for (size_t i = 0; i < x.size(); ++i) { se_ += double(x[i] - y[i]) * (x[i] - y[i]); sx += double(x[i]) * x[i]; }
            double sqnr = 10 * std::log10(sx / se_);
            if (se == Search::Absmax && block == 32 && bits_of(f) != 16)
                printf("  %-7s block %3d absmax SQNR %.2f dB\n", name(f), block, sqnr);
        }
    }
    // 4. unpack: scalar against qu_dec
    for (Format f : {Format::MF4_Q, Format::MF4_U, Format::MF6_Q, Format::MF6_U, Format::MF8_Q, Format::MF8_U}) {
        const int w = bits_of(f);
        Tensor t(1, 256, f);
        for (size_t i = 0; i < 256; ++i) t.set(i, g() % (1u << w));
        std::vector<int16_t> v(256);
        unpack_i16_scalar(f, t.data(), 256, v.data());
        for (size_t i = 0; i < 256; ++i) CHECK(v[i] == qu_dec(qu(f), t.get(i)), "unpack %s %zu", name(f), i);
    }
    // 5. requantize and dequantize: MF8-Q -> MF16-Q within half a step
    {
        std::vector<float> x(1000); for (auto& v : x) v = nd(g);
        Tensor a = quantize(x.data(), 10, 100, Format::MF8_Q, 0);
        Tensor b = requantize(a, Format::MF16_Q, 0);
        auto da = dequantize(a), db = dequantize(b);
        for (size_t i = 0; i < x.size(); ++i) CHECK(std::fabs(da[i] - db[i]) <= 1.0 / 128, "requant %zu %g %g", i, da[i], db[i]);
        // idempotence: MF16-Q -> MF16-Q
        Tensor c = requantize(b, Format::MF16_Q, 0);
        CHECK(c.dense_bytes() == b.dense_bytes(), "requant idempotent");
    }
    printf("%s (%d failures)\n", fails ? "FAILED" : "OK", fails);
    return fails != 0;
}
