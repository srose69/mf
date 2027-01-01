// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The CPU kernels of the MF weights without blocks (formats/mfw.hpp) of width
// MF_TEST_W (one program per width, built by tests/CMakeLists.txt) against the
// scalar reference (kernels/reference/mfw.hpp) and against the definitions of
// the products: the exact results acc (128 bit), the MF16 codes and the MF16-A
// codes and scale bytes; MF8-A and MF16-A activations; weights of profile U and
// of profile Q with random tables of steps and with the largest lattice the
// width takes; modes: 0 random data, 1 extreme codes, 2 every element at the
// top node, 3 the same with random signs; the exponent of the tensor and of the
// activations random; shapes with partial groups of rows and long rows; the
// weights in layout kDword (the Intel kernels) and the same codes in layout
// kLane (the reference): the results are equal bit for bit. Every code against
// every code: one row of weights for every code (the codes of a chunk of 1024
// for the width 16), one row of activations for every code, the product of
// two elements against the definition. The cases run in parallel
// (support/harness.hpp).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "kernels/reference/mfw.hpp"
#include "kernels/reference/mul.hpp"
#include "mf/gemm.hpp"
#include "support/harness.hpp"
#include "support/random.hpp"
#ifndef MF_TEST_W
#error "define MF_TEST_W (4, 6, 8 or 16)"
#endif
using namespace mf;
namespace {
constexpr int kW = MF_TEST_W;

// The kernel of width MF_TEST_W and the activation format of X
// (detail::GemmMfwCpu<W, A>: the instance of this width and no other).
void Fast(const MfwView& A, const ActView& X, const Out& o) {
  if (X.w == 16)
    detail::GemmMfwCpu<kW, 16>(A, X, o);
  else
    detail::GemmMfwCpu<kW, 8>(A, X, o);
}

// Returns the steps of a table of profile Q with the largest lattice integer
// the width takes: ones up to the last range, which takes the rest (a step of
// the header is a byte for the widths up to 8).
std::vector<int32_t> ExtremeSteps() {
  const int32_t positions = MfwPositions(kW), ranges = MfwRanges(kW);
  std::vector<int32_t> steps(size_t(ranges), 1);
  const int32_t start = positions * (ranges - 1);
  steps.back() = std::min((MaxMfwElement(kW) - start) / (positions - 1),
                          kW == 16 ? 65535 : 255);
  return steps;
}

// Returns the table of steps of a tensor of profile Q: random ones, and for the
// modes of the worst case of the sums (the codes at extremes) the largest
// lattices (equal steps, or one step that takes the rest). Empty for profile U.
std::vector<int32_t> StepsOf(bool q, int mode, std::mt19937& g) {
  if (!q) return {};
  if (mode == 0) return RandomMfwSteps(g, kW, false);
  return (g() & 1) != 0 ? RandomMfwSteps(g, kW, true) : ExtremeSteps();
}

const int32_t* DataOf(const std::vector<int32_t>& steps) {
  return steps.empty() ? nullptr : steps.data();
}

struct Shape {
  size_t M, N, K;
  int mode;
  int xw;
  bool q;
};  // xw: the bits of the activation codes, 8 (MF8-A) or 16 (MF16-A); q: the
    // weights are of profile Q

// Returns the largest |acc| of the exact sums.
u128 LargestMagnitude(const std::vector<i128>& exact) {
  return std::accumulate(
      exact.begin(), exact.end(), u128{0}, [](u128 largest, i128 v) {
        return std::max(largest, v < 0 ? u128(0) - u128(v) : u128(v));
      });
}

// Writes the MF16-A product of `A` and `X` with the output scale 2^ko by the
// kernel (`fast`) or by the reference, canaries first in every buffer.
struct Mf16aProduct {
  std::vector<uint16_t> codes;
  std::vector<uint8_t> scales;
  std::vector<i128> exact;

  Mf16aProduct(const MfwView& A, const ActView& X, int ko, bool fast)
      : codes(X.rows * Mf16aYstride(A.rows), fast ? 0xABCD : 0x1234),
        scales(X.rows * Mf16aSstride(A.rows), fast ? 0xAB : 0x12),
        exact(A.rows * X.rows, fast ? 7 : 9) {
    Out o;
    o.exact = exact.data();
    o.code = codes.data();
    o.scale = scales.data();
    o.ystride = Mf16aYstride(A.rows);
    o.sstride = Mf16aSstride(A.rows);
    o.mt = 1;
    o.E = MfwScales(A.exponent, X.Exponent(), ko);
    if (fast)
      Fast(A, X, o);
    else
      reference::GemmMfw(A, X, o);
  }

  bool operator==(const Mf16aProduct& other) const {
    return codes == other.codes && scales == other.scales &&
           exact == other.exact;
  }
};

// The fast kernels against the reference: exact and static MF16 results, the
// layout kLane (the entry takes the reference), then MF16-A at output scales
// that put the largest output of the product at every height of the scale rule,
// from the static range to the saturation.
void RandomCase(const Shape& c, std::mt19937& g) {
  const size_t M = c.M, N = c.N, K = c.K;
  const int exponent = int(g() % 41) - 20;
  const std::vector<int32_t> steps = StepsOf(c.q, c.mode, g);
  auto da = RandomMfw(g, M, K, kW, exponent, Layout::kDword, DataOf(steps));
  auto dx = RandomAct(g, N, K, int(g() % 7) - 3, c.mode > 0, c.xw);
  if (c.mode >= 2) {
    SaturateMfw(da, c.mode == 3, g);
    SaturateAct(dx, c.mode == 3, g);
  }
  const MfwView A = ParseMfw(da.data(), da.size());
  const ActView X = ParseAct(dx.data(), dx.size());
  std::vector<i128> x(M * N), y(M * N);
  std::vector<uint16_t> cx(M * N), cy(M * N);
  const int ko = int(g() % 9) - 4;
  {
    Out o;
    o.exact = x.data();
    o.code = cx.data();
    o.mt = 1;
    o.E = MfwScales(A.exponent, X.Exponent(), ko);
    Fast(A, X, o);
    Out r;
    r.exact = y.data();
    r.code = cy.data();
    r.mt = 1;
    r.E = o.E;
    reference::GemmMfw(A, X, r);
  }
  MF_EXPECT(x == y && cx == cy, "w=%d %zux%zux%zu mode=%d xw=%d q=%d", kW, M, N,
            K, c.mode, c.xw, int(c.q));
  {
    const auto dl = RelayoutMfw(da.data(), da.size(), Layout::kLane);
    const MfwView L = ParseMfw(dl.data(), dl.size());
    std::vector<i128> xl(M * N);
    std::vector<uint16_t> cl(M * N);
    Out o;
    o.exact = xl.data();
    o.code = cl.data();
    o.mt = 1;
    o.E = MfwScales(L.exponent, X.Exponent(), ko);
    Fast(L, X, o);
    MF_EXPECT(L.layout == Layout::kLane && xl == x && cl == cx,
              "layout kLane (reference) against kDword (kernel) w=%d "
              "%zux%zux%zu mode=%d xw=%d q=%d",
              kW, M, N, K, c.mode, c.xw, int(c.q));
  }
  // The scale rule: the largest output |acc| 2^E of the product has t bits, and
  // Mf16aNeed saturates at 35: t from the static range up to the saturation.
  const int length = BitLength(LargestMagnitude(x));
  const int base = length + MfwScales(A.exponent, X.Exponent(), 0) + 3;
  for (const int t : {6, 12, 15, 18, 22, 26, 30, 33, 35, 38}) {
    const int level = base - t;
    MF_EXPECT(
        Mf16aProduct(A, X, level, true) == Mf16aProduct(A, X, level, false),
        "MF16-A at t=%d w=%d %zux%zux%zu mode=%d xw=%d q=%d", t, kW, M, N, K,
        c.mode, c.xw, int(c.q));
  }
  MF_EXPECT(Mf16aProduct(A, X, ko, true) == Mf16aProduct(A, X, ko, false),
            "MF16-A at ko=%d w=%d %zux%zux%zu mode=%d xw=%d q=%d", ko, kW, M, N,
            K, c.mode, c.xw, int(c.q));
}

constexpr uint8_t kScaleBytes[4] = {
    0x00, 0x07, 0x40, 0x7F};  // mu 8 x 0; mu 15 x 0; mu 8 x 8; mu 15 x 15: the
                              // corners and the middle of the scale byte

// Every code against every code: the weight codes weight_chunk 1024 + r (the
// codes of a chunk of 1024 for the width 16, all the codes below) and the
// activation codes act_chunk N + j, the element at position `pos` of the
// block; the product is the definition (reference/mul.hpp): K_w K_x mu 2^x of
// the scale byte, with the lattice of the weights by the definition of their
// profile.
struct CodeCase {
  int pos, variant, weight_chunk, act_chunk, xw;
  bool q;
};

void ProductCase(const CodeCase& c, std::mt19937& g) {
  constexpr bool wide_weights = kW == 16;
  const bool wide_acts = c.xw == 16;
  const size_t M = wide_weights ? 1024 : size_t(1) << kW,
               N = wide_acts ? 1024 : 256, p = size_t(c.pos);
  const size_t first_weight = size_t(c.weight_chunk) * M,
               first_act = size_t(c.act_chunk) * N;
  const uint8_t sbyte = kScaleBytes[c.variant];
  constexpr size_t kK = 32;
  const std::vector<int32_t> steps = StepsOf(c.q, c.variant & 1, g);
  auto da =
      RandomMfw(g, M, kK, kW, int(g() % 9) - 4, Layout::kDword, DataOf(steps));
  {
    const MfwView v = ParseMfw(da.data(), da.size());
    uint8_t* el = Writable(da, v.elem);
    for (size_t r = 0; r < M; ++r) {
      for (size_t k = 0; k < kK; ++k) {
        v.geometry.WriteCode(el, r, k, k == p ? uint32_t(first_weight + r) : 0);
      }
    }
  }
  auto dx = RandomAct(g, N, kK, int(g() % 7) - 3, false, c.xw);
  {
    const ActView v = ParseAct(dx.data(), dx.size());
    uint8_t* codes = Writable(dx, v.codes);
    uint8_t* sc = Writable(dx, v.scale);
    for (size_t j = 0; j < N; ++j) {
      uint8_t* row = codes + j * v.stride;
      std::fill(row, row + kK * size_t(v.w / 8), uint8_t(0));
      const size_t cx = first_act + j;
      row[p * size_t(v.w / 8)] = uint8_t(cx);
      if (wide_acts) row[2 * p + 1] = uint8_t(cx >> 8);
      sc[j * v.sstride] = sbyte;
    }
  }
  const MfwView A = ParseMfw(da.data(), da.size());
  const ActView X = ParseAct(dx.data(), dx.size());
  std::vector<i128> want(M * N), kern(M * N), ref(M * N);
  for (size_t r = 0; r < M; ++r) {
    const uint32_t cw = uint32_t(first_weight + r);
    const int32_t kw = c.q ? reference::LatticeIntSteps(kW, steps.data(), cw)
                           : reference::LatticeInt(kW, cw);
    for (size_t j = 0; j < N; ++j) {
      want[r * N + j] =
          reference::MulK(kw, 1, uint32_t(first_act + j), sbyte, c.xw);
    }
  }
  {
    Out o;
    o.exact = kern.data();
    Fast(A, X, o);
  }
  {
    Out o;
    o.exact = ref.data();
    reference::GemmMfw(A, X, o);
  }
  auto bad = [&](const std::vector<i128>& got) {
    for (size_t i = 0; i < got.size(); ++i)
      if (got[i] != want[i]) return int64_t(i);
    return int64_t(-1);
  };
  const std::pair<const char*, int64_t> r[2] = {{"reference", bad(ref)},
                                                {"kernel", bad(kern)}};
  for (const auto& x : r)
    MF_EXPECT(
        x.second < 0,
        "%s w=%d xw=%d q=%d variant=%d pos=%zu: weight code %lld x "
        "activation code %lld",
        x.first, kW, c.xw, int(c.q), c.variant, p,
        static_cast<long long>(first_weight + size_t(x.second / int64_t(N))),
        static_cast<long long>(first_act + size_t(x.second % int64_t(N))));
}
}  // namespace

using Sizes = std::initializer_list<size_t>;
int main() {
  std::vector<Shape> random;  // the long rows first: the parallel loop takes
                              // the cases in order
  // The longest rows with the largest lattice at the top node: the sums of a
  // work item pass 2^63 (the kernels keep them in 128 bits where they must).
  for (const int xw : {8, 16})
    for (const int mode : {2, 3})
      for (const bool q : {false, true})
        random.push_back({2, 1, size_t{1} << 19, mode, xw, q});
  for (const int xw : {8, 16})
    for (int mode = 0; mode < 4; ++mode)
      for (const bool q : {false, true}) {
        for (const size_t K : Sizes{65536, 32768, 16384, 12288})
          random.push_back({K == 65536   ? 5u
                            : K == 12288 ? 13u
                                         : 3u,
                            K == 65536   ? 3u
                            : K == 16384 ? 1u
                                         : 2u,
                            K, mode, xw, q});
        for (const size_t K : Sizes{1024, 1056, 2080, 4096, 8192}) {
          random.push_back({9, 5, K, mode, xw, q});
          random.push_back({24, 200, K, mode, xw, q});
          random.push_back({4, 420, K, mode, xw, q});
        }
      }
  for (const int xw : {8, 16})
    for (int mode = 0; mode < 4; ++mode)
      for (const bool q : {false, true})
        for (const size_t M : Sizes{1, 2, 3, 5, 7, 12, 13, 31, 32, 33, 70, 97})
          for (const size_t N : Sizes{1, 2, 3, 4, 5, 6, 7, 11, 17, 40})
            for (const size_t K : Sizes{32, 96, 160, 544})
              random.push_back({M, N, K, mode, xw, q});
  // The codes of the weights (all of them for the widths 4, 6 and 8, 64 chunks
  // of 1024 for the width 16) against the codes of MF8-A (all of them) and of
  // MF16-A (the 64 chunks of 1024 for the narrow widths, three chunks for each
  // chunk of weights for the width 16).
  std::vector<CodeCase> codes;
  for (const bool q : {false, true})
    for (int v = 0; v < 4; ++v)
      for (int wc = 0; wc < (kW == 16 ? 64 : 1); ++wc) {
        codes.push_back({(wc * 5 + v * 3) % 32, v, wc, 0, 8, q});
        if (kW != 16) {
          for (int ac = 0; ac < 64; ++ac)
            codes.push_back({(v * 5 + ac) % 32, v, wc, ac, 16, q});
        } else if (v < 2) {
          for (const int ac : {wc, (wc * 7 + 3) % 64, 63 - wc})
            codes.push_back({(wc * 11 + ac) % 32, v, wc, ac, 16, q});
        }
      }
  mf_test::Run(random, 500 + kW, RandomCase);
  mf_test::Run(codes, 600 + kW, ProductCase);
  return mf_test::Report(
      ("cpu kernels, MF weights of width " + std::to_string(kW)).c_str());
}
