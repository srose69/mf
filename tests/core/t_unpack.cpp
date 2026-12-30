// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// SIMD unpacking against the scalar one: every code, every block alignment.
#include <cstdio>
#include <print>
#include <random>

#include "mf/core/quant.hpp"
#include "support/harness.hpp"
using namespace mf::core;
int main() {
  std::mt19937 g(3);
  for (const Format f : {Format::kMF4Q, Format::kMF4U, Format::kMF6Q,
                         Format::kMF6U, Format::kMF8Q, Format::kMF8U}) {
    const int w = BitsOf(f);
    for (const size_t n : {size_t(32), size_t(64), size_t(96), size_t(4096),
                           size_t(4096 + 8), size_t(4096 + 4)}) {
      Tensor t(1, n, f);
      for (int rep = 0; rep < 40; ++rep) {
        for (size_t i = 0; i < n; ++i)
          t.Set(i, (rep < 2 ? uint32_t(i) + uint32_t(rep) * 31u
                            : mf_test::Draw(g)) %
                       (1u << w));
        std::vector<int16_t> a(n), b(n);
        UnpackI16Scalar(f, t.Data(), n, a.data());
        UnpackI16(f, t.Data(), n, b.data());
        for (size_t i = 0; i < n; ++i)
          CHECK(a[i] == b[i], "%s n=%zu i=%zu %d %d", Name(f), n, i, a[i],
                b[i]);
      }
    }
    if (IsI8(f))
      for (const size_t n :
           {size_t(32), size_t(96), size_t(4096), size_t(4096 + 8)}) {
        Tensor t(1, n, f);
        for (size_t i = 0; i < n; ++i) t.Set(i, mf_test::Draw(g) % (1u << w));
        std::vector<int16_t> a(n);
        std::vector<int8_t> b(n);
        UnpackI16Scalar(f, t.Data(), n, a.data());
        UnpackI8(f, t.Data(), n, b.data());
        for (size_t i = 0; i < n; ++i)
          CHECK(a[i] == b[i], "i8 %s n=%zu i=%zu", Name(f), n, i);
      }
    // every code in every position of a 32-group
    for (uint32_t c = 0; c < (1u << w); ++c)
      for (size_t pos = 0; pos < 32; ++pos) {
        Tensor t(1, 32, f);
        for (size_t i = 0; i < 32; ++i)
          t.Set(i, i == pos ? c : (c ^ 0x15) % (1u << w));
        int16_t a[32], b[32];
        UnpackI16Scalar(f, t.Data(), 32, a);
        UnpackI16(f, t.Data(), 32, b);
        for (int i = 0; i < 32; ++i)
          CHECK(a[i] == b[i], "code %s c=%u pos=%zu i=%d", Name(f), c, pos, i);
      }
  }
  // every element count: exactly n elements are written and, in the scalar
  // path, exactly ceil(n W / 8) bytes are read (the buffer has no slack)
  size_t tails = 0;
  for (const Format f : {Format::kMF4Q, Format::kMF4U, Format::kMF6Q,
                         Format::kMF6U, Format::kMF8Q, Format::kMF8U}) {
    const int w = BitsOf(f);
    for (size_t n = 1; n <= 70; ++n) {
      Tensor t(1, n, f);
      for (size_t i = 0; i < n; ++i) t.Set(i, mf_test::Draw(g) % (1u << w));
      std::vector<uint8_t> src(t.Data(), t.Data() + (n * size_t(w) + 7) / 8);
      std::vector<int16_t> a(n + 1, 0x1234), b(n + 1, 0x1234);
      UnpackI16Scalar(f, src.data(), n, a.data());
      UnpackI16(f, t.Data(), n, b.data());
      CHECK(a[n] == 0x1234 && b[n] == 0x1234, "write past n %s n=%zu", Name(f),
            n);
      for (size_t i = 0; i < n; ++i)
        CHECK(a[i] == QuDec(Qu(f), t.Get(i)) && b[i] == a[i],
              "tail %s n=%zu i=%zu", Name(f), n, i);
      if (IsI8(f)) {
        std::vector<int8_t> c(n + 1, 0x55);
        UnpackI8(f, t.Data(), n, c.data());
        CHECK(c[n] == 0x55, "i8 write past n %s n=%zu", Name(f), n);
        for (size_t i = 0; i < n; ++i)
          CHECK(c[i] == a[i], "i8 tail %s n=%zu i=%zu", Name(f), n, i);
      }
      ++tails;
    }
  }
  bool threw = false;
  try {
    int16_t d[32];
    const uint8_t s[64] = {};
    UnpackI16Scalar(Format::kMF16Q, s, 32, d);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw, "unpack_i16_scalar accepts MF16");
  std::println("{} ({}), {} element counts", mf_test::Fails() ? "FAILED" : "OK",
               mf_test::Fails().load(), tails);
  return mf_test::Fails() != 0;
}
