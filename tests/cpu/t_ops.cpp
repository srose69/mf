// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The reference operations on MF-A tensors (kernels/reference/ops.hpp): Add and
// Mul of MF8-A and MF16-A operands against the exact value in long double (the
// error of the single rounding into MF16-A is below the precision of the
// format), commutativity, a + (-a) = 0, and the output as the operand of the
// next operation.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

#include "kernels/reference/ops.hpp"
#include "mf/gemm.hpp"
#include "mf/ops.hpp"
#include "support/random.hpp"

using namespace mf;

namespace {

using Bytes = std::vector<uint8_t>;
static_assert(std::is_constructible_v<Weights<Bsmf4B16>, const Bytes&>);
static_assert(std::is_constructible_v<Acts<Mf16a>, const Bytes&>);
static_assert(!std::is_constructible_v<Weights<Bsmf4B16>, Bytes&&>);
static_assert(!std::is_constructible_v<Acts<Mf16a>, Bytes&&>);
static_assert(!std::is_constructible_v<Weights<Bsmf4B16>, const Bytes&&>);
static_assert(!std::is_constructible_v<Acts<Mf16a>, const Bytes&&>);

// The counters of the test.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
size_t fails = 0, cases = 0;

void Check(bool ok, const char* what) {
  ++cases;
  if (!ok && ++fails <= 20) std::printf("FAIL %s\n", what);
}

// MF16-A output buffers of a rows x cols result with the output scale ko.
struct Result {
  Mf16aResult r;
  Out out;
  Result(size_t rows, size_t cols, int ko)
      : r(Mf16aResult::ForShape(rows, cols, ko)), out(r.MakeOut()) {}
  // The tensor as bytes (header, codes, scale bytes) that ParseAct reads.
  [[nodiscard]] std::vector<uint8_t> Bytes(size_t rows, size_t cols,
                                           int ko) const {
    const size_t cs = Align16(cols * 2), ss = Align16((cols + 31) / 32);
    std::vector<uint8_t> d(16 + (cs + ss) * rows, 0);
    d[0] = 'M';
    d[1] = 'F';
    d[2] = 'A';
    d[3] = 'C';
    d[4] = 16;
    d[5] = 1;
    const int16_t kx = int16_t(ko);
    const uint32_t rr = uint32_t(rows), cc = uint32_t(cols);
    std::memcpy(d.data() + 6, &kx, 2);
    std::memcpy(d.data() + 8, &rr, 4);
    std::memcpy(d.data() + 12, &cc, 4);
    std::memcpy(d.data() + 16, r.codes.data(), cs * rows);
    std::memcpy(d.data() + 16 + cs * rows, r.scales.data(), ss * rows);
    return d;
  }
};

// The exact value of an element in long double.
long double Exact(const ActView& t, size_t n, size_t m) {
  const reference::ElementValue e = reference::ElementOf(t, n, m);
  return std::ldexp(static_cast<long double>(e.integer),
                    e.x + t.kx - reference::Fraction(t.w));
}

// The smallest output scale 2^ko under which no value saturates: the largest
// value of MF16-A is 48126 15 / 2 2^ko.
int FittingScale(const std::vector<long double>& values) {
  const long double peak = std::accumulate(
      values.begin(), values.end(), 0.0L,
      [](long double p, long double v) { return std::max(p, std::fabs(v)); });
  if (peak == 0) return 0;
  return int(std::ceil(
      std::log2(peak / (static_cast<long double>(kMf16Kmax) * 15 / 2))));
}

// The value of an element of the MF16-A output.
long double Value(const Result& res, size_t n, size_t m, int ko) {
  return static_cast<long double>(
      Mf16aValue(res.r.codes[n * res.r.Ystride() + m],
                 res.r.scales[n * res.r.Sstride() + m / 32], ko));
}

// The unit of an element of a block under the scale byte c: mu 2^x 2^(ko - 16),
// so that a node K16 has the value K16 unit.
long double UnitOf(uint32_t c, int ko) {
  return std::ldexp(static_cast<long double>(8 + (c & 7)),
                    int((c >> 3) & 15) + ko - 16);
}

// The output is the single rounding of the exact values: in every block of 32
// the scale byte is the smallest under which nothing clips (the largest value
// of MF16-A is 48126 units) and every code is the nearest node to its exact
// value, ties toward the smaller magnitude (the midpoints of the nodes are
// exact in long double).
bool IsRoundingOf(const Result& res, const std::vector<long double>& want,
                  size_t rows, size_t cols, int ko) {
  bool ok = true;
  for (size_t n = 0; n < rows; ++n) {
    for (size_t b = 0; b * 32 < cols; ++b) {
      long double peak = 0;
      const size_t end = std::min(cols, b * 32 + 32);
      for (size_t m = b * 32; m < end; ++m)
        peak = std::max(peak, std::fabs(want[n * cols + m]));
      const uint32_t c = res.r.scales[n * res.r.Sstride() + b];
      const long double top = static_cast<long double>(kMf16Kmax);
      ok &= top * UnitOf(c, ko) >= peak &&
            (c == 0 || top * UnitOf(c - 1, ko) < peak);
      for (size_t m = b * 32; m < end; ++m) {
        const uint16_t code = res.r.codes[n * res.r.Ystride() + m];
        const long double w = std::fabs(want[n * cols + m]),
                          unit = UnitOf(c, ko);
        uint32_t low = 0, high = kMf16Top;  // the nearest node: the number of
                                            // midpoints below |w|
        while (low < high) {
          const uint32_t k = (low + high) / 2;
          const long double mid = (static_cast<long double>(Mf16K(k)) +
                                   static_cast<long double>(Mf16K(k + 1))) /
                                  2 * unit;
          if (mid < w)
            low = k + 1;
          else
            high = k;
        }
        ok &= (code & 0x7FFFu) == low &&
              (low == 0 || ((code >> 15) != 0) == (want[n * cols + m] < 0));
      }
    }
  }
  return ok;
}

// The public unary overload preserves the output, flags and automatic scale
// of the full call, and refuses functions that need a second operand.
void TestUnaryApply(std::mt19937& g) {
  constexpr size_t rows = 3, cols = 64;
  for (const int width : {8, 16}) {
    const Bytes bytes = RandomAct(g, rows, cols, -4, false, width);
    const ActView x = ParseAct(bytes.data(), bytes.size());
    for (const int ko : {-12, kAutoOutputScale}) {
      const Result unary(rows, cols, 0), full(rows, cols, 0);
      int unary_scale = 0, full_scale = 0;
      const unsigned unary_flags =
          Apply(Function::kGelu, x, ko, unary.out, &unary_scale);
      const unsigned full_flags =
          Apply(Function::kGelu, x, x, ko, full.out, &full_scale);
      Check(unary.r.codes == full.r.codes && unary.r.scales == full.r.scales &&
                unary_flags == full_flags && unary_scale == full_scale &&
                (ko == kAutoOutputScale || unary_scale == ko),
            "unary Apply preserves GELU output, flags and scale");
    }
    for (const Function fn :
         {Function::kPow, Function::kDivide, Function::kSwiGlu}) {
      for (const int ko : {-12, kAutoOutputScale}) {
        Result output(rows, cols, 0);
        // Nonzero sentinels expose writes to codes, scales and row padding.
        std::fill(output.r.codes.begin(), output.r.codes.end(),
                  uint16_t{0xA55A});
        std::fill(output.r.scales.begin(), output.r.scales.end(),
                  uint8_t{0x5A});
        const auto codes = output.r.codes;
        const auto scales = output.r.scales;
        int output_scale = 12345;
        bool refused = false;
        try {
          Apply(fn, x, ko, output.out, &output_scale);
        } catch (const std::invalid_argument&) {
          refused = true;
        }
        Check(refused, "unary Apply refuses a missing operand");
        Check(std::memcmp(output.out.code, codes.data(),
                          codes.size() * sizeof(uint16_t)) == 0,
              "rejected unary Apply preserves output codes");
        Check(std::memcmp(output.out.scale, scales.data(), scales.size()) == 0,
              "rejected unary Apply preserves output scales and padding");
        Check(output_scale == 12345,
              "rejected unary Apply preserves the returned scale");
      }
    }
  }
}

}  // namespace

int main() {
  std::mt19937 g(2026);
  TestUnaryApply(g);
  for (const int wa : {8, 16}) {
    for (const int wb : {8, 16}) {
      for (int rep = 0; rep < 40; ++rep) {
        const size_t rows = 1 + g() % 5, cols = 32 * (1 + g() % 4);
        const std::vector<uint8_t> da =
            RandomAct(g, rows, cols, int(g() % 9) - 4, false, wa);
        const std::vector<uint8_t> db =
            RandomAct(g, rows, cols, int(g() % 9) - 4, false, wb);
        const ActView a = ParseAct(da.data(), da.size()),
                      b = ParseAct(db.data(), db.size());
        std::vector<long double> sum(rows * cols), product(rows * cols);
        for (size_t n = 0; n < rows; ++n)
          for (size_t m = 0; m < cols; ++m) {
            sum[n * cols + m] = Exact(a, n, m) + Exact(b, n, m);
            product[n * cols + m] = Exact(a, n, m) * Exact(b, n, m);
          }
        const int ko = FittingScale(sum) + int(g() % 3);
        // the output scale of the product: the largest product is below
        // 2^(exponents + 70), the largest value of the output 2^(ko + 18)
        const int ko_mul = a.kx - reference::Fraction(wa) + b.kx -
                           reference::Fraction(wb) + 54;
        const Result add(rows, cols, ko), add_swapped(rows, cols, ko),
            mul(rows, cols, ko_mul);
        Add(a, b, ko, add.out);
        Add(b, a, ko, add_swapped.out);
        Mul(a, b, ko_mul, mul.out);
        Check(IsRoundingOf(add, sum, rows, cols, ko),
              "Add is the rounding of the exact sum");
        Check(add.r.codes == add_swapped.r.codes &&
                  add.r.scales == add_swapped.r.scales,
              "Add commutes");
        Check(IsRoundingOf(mul, product, rows, cols, ko_mul),
              "Mul is the rounding of the exact product");
        // a + (-a) = 0: the negated operand has the same scale bytes and the
        // codes with the sign flipped
        std::vector<uint8_t> dn = da;
        const ActView an = ParseAct(dn.data(), dn.size());
        uint8_t* codes = Writable(dn, an.codes);
        for (size_t n = 0; n < rows; ++n)
          for (size_t m = 0; m < cols; ++m) {
            const size_t byte =
                n * an.stride + m * size_t(wa / 8) + size_t(wa / 8 - 1);
            if ((codes[byte] & 0x7F) || wa == 16) codes[byte] ^= 0x80;
          }
        const Result zero(rows, cols, ko);
        Add(a, ParseAct(dn.data(), dn.size()), ko, zero.out);
        bool all_zero = true;
        for (size_t n = 0; n < rows; ++n)
          for (size_t m = 0; m < cols; ++m)
            all_zero &= Value(zero, n, m, ko) == 0;
        Check(all_zero, "a + (-a) is zero");
        // the output as the operand of the next operation
        const std::vector<uint8_t> bytes = add.Bytes(rows, cols, ko);
        const ActView next = ParseAct(bytes.data(), bytes.size());
        std::vector<long double> want(rows * cols);
        for (size_t n = 0; n < rows; ++n)
          for (size_t m = 0; m < cols; ++m)
            want[n * cols + m] = Exact(next, n, m) + Exact(b, n, m);
        const int ko_chain = FittingScale(want);
        const Result chain(rows, cols, ko_chain);
        Add(next, b, ko_chain, chain.out);
        Check(IsRoundingOf(chain, want, rows, cols, ko_chain),
              "the output of Add as an operand");
      }
    }
  }
  std::printf("MF-A reference operations: %zu checks, %s (%zu failures)\n",
              cases, fails == 0 ? "OK" : "FAILED", fails);
  return fails != 0;
}
