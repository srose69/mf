// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// Checks of the core in mf.hpp against first principles: codecs, FP16/BF16
// conversion, reference GEMM. The oracles are independent of the library
// encoder: the nearest node is found by binary search over the decoded node
// values (ties toward the smaller magnitude) and the arithmetic is evaluated
// exactly in 128-bit integers.
#include <algorithm>
#include <cstdio>
#include <print>
#include <random>
#include <vector>

#include "mf/core/mf.hpp"
#include "support/harness.hpp"

using namespace mf::core;

namespace {
i128 Shl(i128 v, int s) { return i128(u128(v) << s); }

// Magnitudes of all Q/U nodes of a format, increasing.
std::vector<int64_t> NodesOf(Format f) {
  const uint32_t n = 1u << (BitsOf(f) - 1);
  std::vector<int64_t> v(n);
  for (uint32_t m = 0; m < n; ++m) v[m] = Decode(f, m).i;
  return v;
}

struct Expect {
  uint32_t code;
  unsigned flags;
};
// Nearest node of |x| = P * 2^ex (P >= 0) in the format f with tensor exponent
// `scale`, ties to the smaller magnitude.
Expect OracleRound(Format f, const std::vector<int64_t>& N, i128 P, int ex,
                   bool neg, int scale) {
  const int en = scale - LatticeH(f);  // node exponent
  const int e0 = std::min(ex, en);
  const i128 x = Shl(P, ex - e0);
  auto node = [&](size_t j) { return Shl(i128(N[j]), en - e0); };
  const uint32_t sign = 1u << (BitsOf(f) - 1);
  if (P == 0) return {neg ? sign : 0u, 0};
  if (x > node(N.size() - 1))
    return {(sign - 1) | (neg ? sign : 0u), kOf | kNx};
  size_t lo = 0, hi = N.size() - 1;  // largest j with node(j) <= x
  while (lo < hi) {
    const size_t mid = (lo + hi + 1) / 2;
    if (node(mid) <= x)
      lo = mid;
    else
      hi = mid - 1;
  }
  if (node(lo) == x) return {uint32_t(lo) | (neg ? sign : 0u), 0};
  const i128 below = x - node(lo),
             above = node(lo + 1) - x;  // strictly between two nodes
  const size_t j =
      above < below ? lo + 1 : lo;  // equal distance: the smaller magnitude
  const unsigned fl = kNx | (j == 0 ? kUf : 0u);
  return {uint32_t(j) | (neg ? sign : 0u), fl};
}
}  // namespace

int main() {
  const Format qu_formats[] = {Format::kMF4Q,  Format::kMF4U, Format::kMF6Q,
                               Format::kMF6U,  Format::kMF8Q, Format::kMF8U,
                               Format::kMF16Q, Format::kMF16U};

  // 1. decoding: strictly increasing magnitudes, sign symmetry, closed-form
  // Kmax, encode(decode(c)) = c through FP32
  for (const Format f : qu_formats) {
    const auto N = NodesOf(f);
    const uint32_t sign = 1u << (BitsOf(f) - 1);
    CHECK(N[0] == 0, "%s zero", Name(f));
    for (size_t m = 1; m < N.size(); ++m)
      CHECK(N[m] > N[m - 1], "%s not increasing at %zu", Name(f), m);
    for (uint32_t m = 0; m < sign; ++m)
      CHECK(Decode(f, m | sign).i == -Decode(f, m).i && Decode(f, m | sign).neg,
            "%s sign %u", Name(f), m);
    CHECK(N.back() == Qu(f).kmax, "%s kmax", Name(f));
    // closed form: K(m+1) - K(m) = D[G]
    const QU& q = Qu(f);
    const uint32_t R = 1u << q.logR;
    for (uint32_t m = 0; m + 1 < sign; ++m)
      CHECK(N[m + 1] - N[m] == q.D[m / R], "%s step at %u", Name(f), m);
    for (uint32_t u = 0; u < (sign << 1); ++u) {  // code -> FP32 -> code
      const Value v = Decode(f, u);
      const double x = double(v.i) * std::ldexp(1.0, -LatticeH(f));
      float fl = float(x);
      uint32_t b32;
      std::memcpy(&b32, &fl, 4);
      if (std::fabs(x) > 16777216.0)
        continue;  // not exactly representable in binary32
      const Result r = Convert(b32, Source::kFP32, f, 0);
      CHECK(r.code == u || (v.i == 0 && (r.code & (sign - 1)) == 0),
            "%s fp32 round trip code %u -> %x", Name(f), u, r.code);
    }
  }
  puts("decode done");

  // 2. every FP16 word and a range of BF16 words into every Q/U format, against
  // the oracle
  for (const Format f : qu_formats) {
    const auto N = NodesOf(f);
    for (const int sc : {0, -3, 5, 20}) {
      for (const Source s : {Source::kFP16, Source::kBF16})
        for (uint32_t u = 0; u < 65536; ++u) {
          const Input in = Split(u, s);
          if (in.kind != kFinite) continue;
          if (s == Source::kBF16 && std::abs(in.q - (sc - LatticeH(f))) > 70)
            continue;  // exponent spread beyond the 128-bit oracle
          const Expect e = OracleRound(f, N, i128(in.m), in.q, in.neg, sc);
          const Result r = Convert(u, s, f, sc);
          CHECK(r.code == e.code && r.flags == e.flags,
                "%s cvt %s %04x sc %d: code %x/%x flags %u/%u", Name(f),
                s == Source::kFP16 ? "FP16" : "BF16", u, sc, r.code, e.code,
                r.flags, e.flags);
        }
    }
  }
  puts("convert done");

  // 3. back to FP16 / BF16: exact when representable, monotone, symmetric
  for (const Format f : qu_formats)
    for (const Source s : {Source::kFP16, Source::kBF16}) {
      const uint32_t sign = 1u << (BitsOf(f) - 1);
      uint64_t last = 0;
      for (uint32_t m = 0; m < sign; ++m) {
        const Result a = Convert(m, f, s, 0), b = Convert(m | sign, f, s, 0);
        CHECK(a.flags == b.flags && (b.code == (a.code | 0x8000u)),
              "%s back sign %u", Name(f), m);
        CHECK(uint64_t(a.code) >= last, "%s back monotone %u", Name(f), m);
        last = a.code;
        if (!a.flags) {  // exact: converting the FP value again gives the same
                         // code
          const Result c = Convert(a.code, s, f, 0);
          CHECK(c.code == m && c.flags == 0, "%s FP round trip %u", Name(f), m);
        }
      }
    }
  puts("back done");

  // 4. special inputs
  {
    const Format f = Format::kMF8Q;
    CHECK(Convert(0x8000, Source::kFP16, f).code == 128 &&
              !Convert(0x8000, Source::kFP16, f).flags,
          "-0 is kept");
    CHECK(Convert(0x7c00, Source::kFP16, f).flags == kOf &&
              Convert(0x7c00, Source::kFP16, f).code == 127,
          "+Inf saturates (OF)");
    CHECK(Convert(0xfc00, Source::kFP16, f).flags == kOf &&
              Convert(0xfc00, Source::kFP16, f).code == 255,
          "-Inf saturates (OF)");
    CHECK(Convert(0x7e00, Source::kFP16, f).code == 0 &&
              Convert(0x7e00, Source::kFP16, f).flags == kNv,
          "NaN -> +0 and NV");
    Tensor one(1, 1, f);
    one.Set(0, 0x30);  // some positive node
    Tensor nz(1, 1, f);
    nz.Set(0, 128);
    CHECK(ref::Gemm(nz, one).Get(0) == 128, "-0 * x = -0");
    CHECK(ref::Gemm(nz, nz).Get(0) == 0, "(-0) * (-0) = +0 (XOR of the signs)");
  }
  puts("special done");

  // 5. reference GEMM against exact 128-bit evaluation (alpha, beta, C, tensor
  // exponents, mixed formats, widths up to 8 bits)
  {
    std::mt19937 g(1729);
    size_t checks = 0;
    const Format narrow[] = {Format::kMF4Q, Format::kMF4U, Format::kMF6Q,
                             Format::kMF6U, Format::kMF8Q, Format::kMF8U};
    for (int trial = 0; trial < 6000; ++trial) {
      const Format fa = narrow[g() % 6], fb = narrow[g() % 6],
                   fc = narrow[g() % 6], fo = narrow[g() % 6];
      const size_t M = 1 + g() % 5, N = 1 + g() % 5, K = g() % 30;
      const int sa = int(g() % 13) - 6, sb = int(g() % 13) - 6,
                sc = int(g() % 13) - 6, so = int(g() % 13) - 6;
      Tensor A(M, K, fa, sa), B(N, K, fb, sb), C(M, N, fc, sc);
      auto fill = [&](Tensor& t) {
        for (size_t i = 0; i < t.Size(); ++i)
          t.Set(i, mf_test::Draw(g) % (1u << BitsOf(t.format())));
      };
      fill(A);
      fill(B);
      fill(C);
      const int am = int(g() % 7) - 3, bm = int(g() % 5) - 2,
                aq = int(g() % 7) - 3, bq = int(g() % 7) - 3;
      Options o;
      o.out = fo;
      o.scale = so;
      o.alpha = Scalar(am, aq);
      o.beta = Scalar(bm, bq);
      const bool useC = trial % 2;
      const Tensor y = ref::Gemm(A, B, o, useC ? &C : nullptr);
      const auto No = NodesOf(fo);
      for (size_t i = 0; i < M; ++i)
        for (size_t j = 0; j < N; ++j) {
          i128 dot = 0;
          for (size_t k = 0; k < K; ++k)
            dot += i128(Decode(fa, A.Get(i, k)).i) * Decode(fb, B.Get(j, k)).i;
          const int ed = (sa - LatticeH(fa)) + (sb - LatticeH(fb)) +
                         aq;  // exponent of alpha*dot
          const int ec = sc - LatticeH(fc) + bq;
          const i128 cc = useC ? i128(Decode(fc, C.Get(i, j)).i) * bm : 0;
          const int e0 = std::min(ed, useC ? ec : ed);
          i128 x = Shl(dot * am, ed - e0) + (useC ? Shl(cc, ec - e0) : i128(0));
          const bool neg = x < 0;
          if (neg) x = -x;
          const Expect e = OracleRound(fo, No, x, e0, neg, so);
          const uint32_t got = y.Get(i, j), sign = 1u << (BitsOf(fo) - 1);
          const bool zero_exp = x == 0;
          CHECK(zero_exp ? (got & (sign - 1)) == 0 : got == e.code,
                "gemm trial %d (%zu,%zu): code %x expected %x", trial, i, j,
                got, e.code);
          if (!zero_exp) { /* flags are per tensor: the union must contain this
                              element's flags */
            CHECK((y.flags & e.flags) == e.flags, "gemm flags trial %d", trial);
          }
          ++checks;
        }
    }
    std::println(
        "gemm: {} outputs checked against the exact 128-bit evaluation",
        checks);
  }
  // 6. the same with a blocked C: every element of C times the MF16-U scale of
  // its block (8, 16 or 32 outputs of a row), the exponent kScaleH lower
  {
    std::mt19937 g(2718);
    size_t checks = 0;
    const Format narrow[] = {Format::kMF4Q, Format::kMF4U, Format::kMF6Q,
                             Format::kMF6U, Format::kMF8Q, Format::kMF8U};
    for (int trial = 0; trial < 2000; ++trial) {
      const Format fa = narrow[g() % 6], fb = narrow[g() % 6],
                   fc = narrow[g() % 6], fo = narrow[g() % 6];
      const int cb = 8 << (g() % 3);
      const size_t M = 1 + g() % 4, N = 1 + g() % 40, K = g() % 20;
      const int sa = int(g() % 13) - 6, sb = int(g() % 13) - 6,
                sc = int(g() % 13) - 6, so = int(g() % 13) - 6;
      Tensor A(M, K, fa, sa), B(N, K, fb, sb), C(M, N, fc, sc, cb);
      auto fill = [&](Tensor& t) {
        for (size_t i = 0; i < t.Size(); ++i)
          t.Set(i, mf_test::Draw(g) % (1u << BitsOf(t.format())));
      };
      fill(A);
      fill(B);
      fill(C);
      for (size_t i = 0; i < M; ++i)
        for (size_t k = 0; k < C.BlocksPerRow(); ++k)
          C.SetBscale(i, k, uint16_t(g()));
      const int am = int(g() % 7) - 3, bm = 1 + int(g() % 4),
                aq = int(g() % 7) - 3, bq = int(g() % 7) - 3;
      Options o;
      o.out = fo;
      o.scale = so;
      o.alpha = Scalar(am, aq);
      o.beta = Scalar(g() & 1 ? bm : -bm, bq);
      const Tensor y = ref::Gemm(A, B, o, &C);
      const auto No = NodesOf(fo);
      for (size_t i = 0; i < M; ++i)
        for (size_t j = 0; j < N; ++j) {
          i128 dot = 0;
          for (size_t k = 0; k < K; ++k)
            dot += i128(Decode(fa, A.Get(i, k)).i) * Decode(fb, B.Get(j, k)).i;
          const int ed = (sa - LatticeH(fa)) + (sb - LatticeH(fb)) + aq,
                    ec = sc - LatticeH(fc) - kScaleH + bq;
          const i128 cc = i128(Decode(fc, C.Get(i, j)).i) *
                          Decode(kScaleFormat, C.Bscale(i, j / size_t(cb))).i *
                          o.beta.M();
          const int e0 = std::min(ed, ec);
          i128 x = Shl(dot * am, ed - e0) + Shl(cc, ec - e0);
          const bool neg = x < 0;
          if (neg) x = -x;
          const Expect e = OracleRound(fo, No, x, e0, neg, so);
          const uint32_t got = y.Get(i, j), sign = 1u << (BitsOf(fo) - 1);
          CHECK(x == 0 ? (got & (sign - 1)) == 0 : got == e.code,
                "blocked C trial %d (%zu,%zu): code %x expected %x", trial, i,
                j, got, e.code);
          ++checks;
        }
    }
    std::println(
        "gemm with a blocked C: {} outputs checked against the exact 128-bit "
        "evaluation",
        checks);
  }
  std::println("{} ({} failures)", mf_test::Fails() ? "FAILED" : "OK",
               mf_test::Fails().load());
  return mf_test::Fails() != 0;
}
