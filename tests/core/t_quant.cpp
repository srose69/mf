// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// Checks quant.hpp: the block quantizer against the exact rational encoder of
// the library (the block scale codes are read from the output, not recomputed),
// dequantization, unpacking.
#include <cstdio>
#include <print>
#include <random>

#include "mf/core/quant.hpp"
#include "support/harness.hpp"
using namespace mf::core;

int main() {
  std::mt19937 g(77);
  std::normal_distribution<float> nd(0, 1);
  // 1. unblocked quantize == per-element convert; kAutoScale does not saturate
  for (int f = 0; f < int(Format::kCount); ++f) {
    std::vector<float> x(3001);
    std::generate(x.begin(), x.end(),
                  [&] { return nd(g) * (g() % 5 ? 1.f : 100.f); });
    x[5] = 0.f;
    x[6] = -0.f;
    for (const int sc : {0, -4, 9, kAutoScale}) {
      const Tensor t = Quantize(x.data(), 1, x.size(), Format(f), sc);
      for (size_t i = 0; i < x.size(); ++i) {
        uint32_t b;
        memcpy(&b, &x[i], 4);
        const Result r = Convert(b, Source::kFP32, Format(f), t.Scale());
        CHECK(t.Get(i) == r.code, "quantize f=%d sc=%d i=%zu", f, sc, i);
      }
      if (sc == kAutoScale)
        CHECK(!(t.flags & kOf), "auto scale saturates f=%d", f);
    }
  }
  // 2. bf16/fp16 sources agree with FP32 for the same values
  {
    std::vector<uint16_t> h(5000);
    std::generate(h.begin(), h.end(), [&] { return uint16_t(g()); });
    for (auto s : {Source::kFP16, Source::kBF16}) {
      const Tensor a = Quantize(h.data(), 50, 100, s, Format::kMF8Q, -3);
      for (size_t i = 0; i < h.size(); ++i) {
        const Result r = Convert(h[i], s, Format::kMF8Q, -3);
        CHECK(a.Get(i) == r.code, "src16 i=%zu", i);
      }
    }
  }
  // 3. blocked: codes equal the exact rational encoding
  for (const Format f :
       {Format::kMF4Q, Format::kMF4U, Format::kMF6Q, Format::kMF6U,
        Format::kMF8Q, Format::kMF8U, Format::kMF16Q, Format::kMF16U}) {
    for (const int block : {32, 64, 128})
      for (const Search se : {Search::kAbsmax, Search::kMse}) {
        const size_t rows = 7, cols = 256;
        std::vector<float> x(rows * cols);
        std::generate(x.begin(), x.end(), [&] {
          return nd(g) * float(std::ldexp(1.0, int(g() % 5) - 2));
        });
        // partly pre-quantized values: hits on nodes and midpoints
        for (size_t i = 0; i < x.size(); i += 7)
          x[i] = float(int(g() % 33) - 16) / 8.f;
        QuantOptions o;
        o.search = se;
        const Tensor t = QuantizeBlocked(x.data(), rows, cols, f, block, o);
        const QU& q = Qu(f);
        const QU& sq = Qu(kScaleFormat);
        for (size_t i = 0; i < x.size(); ++i) {
          const uint32_t c = t.Bscale(i / cols, (i % cols) / size_t(block));
          const int64_t is = QuDec(sq, c);
          uint32_t b;
          memcpy(&b, &x[i], 4);
          const Input v = Split(b, Source::kFP32);
          Result want{};
          const int e1 = v.q + q.h + kScaleH - t.Scale();
          if (!is || !v.m || e1 < -60)
            want = {v.neg ? q.sign : 0u,
                    0};  // a zero block scale, a zero value, or a value far
                         // below the grid
          else if (e1 > 60)
            want = {(v.neg ? q.sign : 0u) | (q.sign - 1), kOf | kNx};
          else
            want = QuEncodeRatio(q, u128(v.m) << (e1 > 0 ? e1 : 0),
                                 u128(is) << (e1 < 0 ? -e1 : 0), v.neg);
          CHECK(t.Get(i) == want.code,
                "blocked f=%s block=%d i=%zu got %x want %x", Name(f), block, i,
                t.Get(i), want.code);
        }
        // dequantization: report SQNR
        auto y = Dequantize(t);
        double se_ = 0, sx = 0;
        for (size_t i = 0; i < x.size(); ++i) {
          const double d = double(x[i] - y[i]);
          se_ += d * d;
          sx += double(x[i]) * double(x[i]);
        }
        const double sqnr = 10 * std::log10(sx / se_);
        if (se == Search::kAbsmax && block == 32 && BitsOf(f) != 16)
          std::println("  {:7} block {:3} absmax SQNR {:.2f} dB", Name(f),
                       block, sqnr);
      }
  }
  // 4. unpack: scalar against QuDec
  for (const Format f : {Format::kMF4Q, Format::kMF4U, Format::kMF6Q,
                         Format::kMF6U, Format::kMF8Q, Format::kMF8U}) {
    const int w = BitsOf(f);
    Tensor t(1, 256, f);
    for (size_t i = 0; i < 256; ++i) t.Set(i, mf_test::Draw(g) % (1u << w));
    std::vector<int16_t> v(256);
    UnpackI16Scalar(f, t.Data(), 256, v.data());
    for (size_t i = 0; i < 256; ++i)
      CHECK(v[i] == QuDec(Qu(f), t.Get(i)), "unpack %s %zu", Name(f), i);
  }
  // 5. requantize and dequantize: MF8-Q -> MF16-Q within half a step
  {
    std::vector<float> x(1000);
    std::generate(x.begin(), x.end(), [&] { return nd(g); });
    const Tensor a = Quantize(x.data(), 10, 100, Format::kMF8Q, 0);
    const Tensor b = Requantize(a, Format::kMF16Q, 0);
    auto da = Dequantize(a), db = Dequantize(b);
    for (size_t i = 0; i < x.size(); ++i)
      CHECK(std::fabs(double(da[i]) - double(db[i])) <= 1.0 / 128,
            "requant %zu %g %g", i, double(da[i]), double(db[i]));
    // idempotence: MF16-Q -> MF16-Q
    const Tensor c = Requantize(b, Format::kMF16Q, 0);
    CHECK(c.DenseBytes() == b.DenseBytes(), "requant idempotent");
  }
  std::println("{} ({} failures)", mf_test::Fails() ? "FAILED" : "OK",
               mf_test::Fails().load());
  return mf_test::Fails() != 0;
}
