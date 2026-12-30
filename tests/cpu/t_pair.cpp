// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF16x2-A (kernels/reference/pair.hpp) against floating point. The truth is
// the operation on the original float64 values (long double); the contenders
// get the same values: the pair encodes them (hi + lo), float32 and bfloat16
// round them, a single MF16-A is the hi plane. For the encoding, the sum and
// the product the SQNR of every contender against the truth is compared (the
// data are Gaussian, with outlier channels, and with a spread of scales across
// blocks), and the pair must beat float32 by a wide margin and stay within the
// precision of two MF16-A terms of the truth.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/reference/pair.hpp"
#include "mf/gemm.hpp"

using namespace mf;
using namespace mf::reference;

namespace {

size_t fails = 0, cases = 0;

void Check(bool ok, const char* what, double a = 0, double b = 0) {
  ++cases;
  if (!ok && ++fails <= 20) std::printf("FAIL %s (%g vs %g)\n", what, a, b);
}

// The planes of a pair in memory.
struct PairBuffer {
  size_t rows, cols;
  std::vector<uint16_t> hi_codes, lo_codes;
  std::vector<uint8_t> hi_scales, lo_scales;
  PairBuffer(size_t r, size_t c)
      : rows(r),
        cols(c),
        hi_codes(r * Mf16aYstride(c)),
        lo_codes(r * Mf16aYstride(c)),
        hi_scales(r * Mf16aSstride(c)),
        lo_scales(r * Mf16aSstride(c)) {}
  PairOut MakeOut() {
    Out h, l;
    h.code = hi_codes.data();
    h.scale = hi_scales.data();
    h.ystride = Mf16aYstride(cols);
    h.sstride = Mf16aSstride(cols);
    l.code = lo_codes.data();
    l.scale = lo_scales.data();
    l.ystride = h.ystride;
    l.sstride = h.sstride;
    return {h, l};
  }
  PairView View(int kx_hi) const {
    ActView h, l;
    for (ActView* v : {&h, &l}) {
      v->w = 16;
      v->rows = rows;
      v->cols = cols;
      v->stride = Mf16aYstride(cols) * 2;
      v->sstride = Mf16aSstride(cols);
    }
    h.kx = kx_hi;
    l.kx = kx_hi - kPairShift;
    h.codes = reinterpret_cast<const uint8_t*>(hi_codes.data());
    h.scale = hi_scales.data();
    l.codes = reinterpret_cast<const uint8_t*>(lo_codes.data());
    l.scale = lo_scales.data();
    return {h, l};
  }
};

// The exact value of a double as n 2^e (the test converts its float64 input to
// the numbers of the library).
Exact ExactOfDouble(double v) {
  if (v == 0) return {0, 0};
  int e;
  const double f = std::frexp(v, &e);
  return {i128(static_cast<int64_t>(std::ldexp(f, 53))), e - 53};
}

// The smallest output scale 2^ko under which no value saturates (the largest
// value of MF16-A is 360945 2^ko).
int FittingScale(const std::vector<long double>& values) {
  long double peak = 0;
  for (const long double v : values) peak = std::max(peak, std::fabs(v));
  return peak == 0 ? 0 : int(std::ceil(std::log2(peak / 360945.0L)));
}

long double ValueOf(const PairView& p, size_t n, size_t m) {
  const ElementValue h = ElementOf(p.hi, n, m), l = ElementOf(p.lo, n, m);
  return std::ldexp(static_cast<long double>(h.integer), h.x + p.hi.kx - 16) +
         std::ldexp(static_cast<long double>(l.integer), l.x + p.lo.kx - 16);
}

long double HiValue(const PairView& p, size_t n, size_t m) {
  const ElementValue h = ElementOf(p.hi, n, m);
  return std::ldexp(static_cast<long double>(h.integer), h.x + p.hi.kx - 16);
}

double Sqnr(const std::vector<long double>& truth,
            const std::vector<long double>& got) {
  long double s = 0, e = 0;
  for (size_t i = 0; i < truth.size(); ++i) {
    s += truth[i] * truth[i];
    e += (truth[i] - got[i]) * (truth[i] - got[i]);
  }
  return e == 0 ? 300.0 : double(10.0L * std::log10(s / e));
}

long double Float32Of(long double v) {
  return static_cast<long double>(static_cast<float>(v));
}
long double Bfloat16Of(long double v) {
  float f = static_cast<float>(v);
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  u &= 0xFFFF0000u;
  std::memcpy(&f, &u, 4);
  return static_cast<long double>(f);
}

// The data: Gaussian with a scale per block that spans many octaves, and
// outlier channels.
std::vector<double> MakeData(std::mt19937_64& g, size_t rows, size_t cols,
                             int kind) {
  std::normal_distribution<double> normal(0, 1);
  std::vector<double> v(rows * cols);
  for (size_t n = 0; n < rows; ++n)
    for (size_t m = 0; m < cols; ++m) {
      double x = normal(g);
      if (kind == 1) x *= std::ldexp(1.0, int((m / 32 * 7 + n) % 9) - 4);
      if (kind == 2 && m % 61 == 5) x *= 100.0;
      v[n * cols + m] = x;
    }
  return v;
}

PairBuffer EncodePair(const std::vector<double>& x, size_t rows, size_t cols,
                      int ko) {
  std::vector<Exact> exact(x.size());
  for (size_t i = 0; i < x.size(); ++i) exact[i] = ExactOfDouble(x[i]);
  PairBuffer p(rows, cols);
  RoundToPair(exact, rows, cols, ko, p.MakeOut());
  return p;
}

}  // namespace

int main() {
  std::mt19937_64 g(2026);
  const size_t rows = 16, cols = 256;
  double sum_pair[3] = {0, 0, 0}, sum_f32[3] = {0, 0, 0};
  for (int kind = 0; kind < 3; ++kind) {
    const std::vector<double> a = MakeData(g, rows, cols, kind),
                              b = MakeData(g, rows, cols, kind);
    std::vector<long double> ta(a.begin(), a.end()), tb(b.begin(), b.end()),
        tsum(a.size()), tprod(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
      tsum[i] = ta[i] + tb[i];
      tprod[i] = ta[i] * tb[i];
    }
    const int ka = FittingScale(ta), kb = FittingScale(tb),
              ks = FittingScale(tsum), kp = FittingScale(tprod);
    const PairBuffer pa = EncodePair(a, rows, cols, ka),
                     pb = EncodePair(b, rows, cols, kb);
    const PairView va = pa.View(ka), vb = pb.View(kb);
    PairBuffer psum(rows, cols), pprod(rows, cols);
    AddPairs(va, vb, ks, psum.MakeOut());
    MultiplyPairs(va, vb, kp, pprod.MakeOut());
    const PairView vs = psum.View(ks), vp = pprod.View(kp);
    std::vector<long double> in_pair(a.size()), in_hi(a.size()),
        in_f32(a.size()), in_bf(a.size()), sum_p(a.size()), prod_p(a.size()),
        sum_h(a.size()), prod_h(a.size());
    std::vector<long double> sum_f(a.size()), prod_f(a.size()), sum_b(a.size()),
        prod_b(a.size());
    for (size_t n = 0; n < rows; ++n)
      for (size_t m = 0; m < cols; ++m) {
        const size_t i = n * cols + m;
        in_pair[i] = ValueOf(va, n, m);
        in_hi[i] = HiValue(va, n, m);
        in_f32[i] = Float32Of(ta[i]);
        in_bf[i] = Bfloat16Of(ta[i]);
        sum_p[i] = ValueOf(vs, n, m);
        prod_p[i] = ValueOf(vp, n, m);
        sum_h[i] = HiValue(vs, n, m);
        prod_h[i] = HiValue(vp, n, m);
        sum_f[i] = Float32Of(Float32Of(ta[i]) + Float32Of(tb[i]));
        prod_f[i] = Float32Of(Float32Of(ta[i]) * Float32Of(tb[i]));
        sum_b[i] = Bfloat16Of(Bfloat16Of(ta[i]) + Bfloat16Of(tb[i]));
        prod_b[i] = Bfloat16Of(Bfloat16Of(ta[i]) * Bfloat16Of(tb[i]));
      }
    const double enc_pair = Sqnr(ta, in_pair), enc_f32 = Sqnr(ta, in_f32),
                 enc_mf = Sqnr(ta, in_hi), enc_bf = Sqnr(ta, in_bf);
    const double add_pair = Sqnr(tsum, sum_p), add_f32 = Sqnr(tsum, sum_f),
                 add_mf = Sqnr(tsum, sum_h), add_bf = Sqnr(tsum, sum_b);
    const double mul_pair = Sqnr(tprod, prod_p), mul_f32 = Sqnr(tprod, prod_f),
                 mul_mf = Sqnr(tprod, prod_h), mul_bf = Sqnr(tprod, prod_b);
    std::printf(
        "data %d  SQNR dB   pair / float32 / MF16-A / bfloat16:  encode %6.1f "
        "%6.1f %6.1f %6.1f   add %6.1f %6.1f %6.1f %6.1f   mul %6.1f %6.1f "
        "%6.1f %6.1f\n",
        kind, enc_pair, enc_f32, enc_mf, enc_bf, add_pair, add_f32, add_mf,
        add_bf, mul_pair, mul_f32, mul_mf, mul_bf);
    sum_pair[0] += enc_pair;
    sum_pair[1] += add_pair;
    sum_pair[2] += mul_pair;
    sum_f32[0] += enc_f32;
    sum_f32[1] += add_f32;
    sum_f32[2] += mul_f32;
    Check(enc_pair > enc_f32 + 20, "the pair encodes better than float32",
          enc_pair, enc_f32);
    Check(add_pair > add_f32 + 20, "the pair adds better than float32",
          add_pair, add_f32);
    Check(mul_pair > mul_f32 + 20, "the pair multiplies better than float32",
          mul_pair, mul_f32);
    Check(enc_pair > enc_mf + 60 && add_pair > add_mf + 60 &&
              mul_pair > mul_mf + 60,
          "the pair is far above its hi plane");
    Check(add_pair > 150 && mul_pair > 150 && enc_pair > 150,
          "the pair is within 2^-25 of the exact result", add_pair, mul_pair);
  }
  std::printf(
      "MF16x2-A against floating point: %zu checks, %s (%zu failures)\n", cases,
      fails == 0 ? "OK" : "FAILED", fails);
  return fails != 0;
}
