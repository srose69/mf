// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The search of the BSMF encoder (kernels/reference/bsmf_search.hpp):
//   - the AVX2 kernels give the same bits as the scalar ones: the error of a
//     block at a scale, the sum of the squares under a limit, the indices of
//     the elements, and the code and error that the search picks;
//   - the nearest node of the float32 search is the nearest node of the
//     lattice, for profile U and for tables of steps of profile Q, apart from
//     values within float32 rounding of a midpoint;
//   - the search, with its bounds that skip codes, picks the code that the
//     plain search over all 16 codes picks (the least error, the smallest code
//     among equal ones).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/cpu/intel/encode/bsmf.hpp"
#include "kernels/reference/bsmf_search.hpp"
#include "mf/formats/elements.hpp"
#include "mf/formats/mf.hpp"
#include "support/harness.hpp"

namespace {

using mf::reference::ScalarKernels;
using SimdKernels = mf::intel::SearchKernels;

// A table of steps of profile Q for the width `w` whose lattice fits, drawn
// from `g`; the steps of profile U when `g` is null.
mf::ElementLattice DrawLattice(int w, std::mt19937* g) {
  if (g == nullptr) return mf::MakeLatticeU(w);
  std::uniform_int_distribution<int> step(1, w == 4 ? 12 : w == 6 ? 5 : 3);
  for (;;) {
    uint8_t steps[16] = {};
    int sum = 0;
    for (int i = 0; i < mf::kH(w); ++i) {
      steps[i] = uint8_t(step(*g));
      sum += steps[i];
    }
    // the largest lattice integer, as MakeLattice computes it
    if (mf::kR(w) * sum - steps[mf::kH(w) - 1] <= mf::MaxElement(w)) {
      return mf::MakeLattice(w, steps);
    }
  }
}

// Returns the normalized block of b elements: the largest element is `top`
// times `peak` (0 < peak <= 1.05) in the units of the row scale.
std::vector<float> DrawBlock(std::mt19937& g, int b, float top, int kind) {
  std::normal_distribution<float> normal(0, 1);
  std::uniform_real_distribution<float> uniform(0, 1);
  std::vector<float> a(size_t(b), 0.0f);
  for (float& v : a) {
    switch (kind) {
      case 0:  // gaussian
        v = std::fabs(normal(g));
        break;
      case 1:  // heavy tail
        v = std::fabs(normal(g)) / std::max(0.05f, uniform(g));
        break;
      case 2:  // sparse
        v = uniform(g) < 0.2f ? std::fabs(normal(g)) : 0.0f;
        break;
      case 3:  // integers
        v = float(int(uniform(g) * 9));
        break;
      default:  // two levels
        v = uniform(g) < 0.5f ? 1.0f : 0.37f;
        break;
    }
  }
  const float largest = *std::ranges::max_element(a);
  if (!(largest > 0)) {
    a[0] = 1.0f;
    return a;
  }
  const float peak = 0.3f + 0.75f * uniform(g);
  const float scale = top * peak / largest;
  std::ranges::transform(a, a.begin(), [&](float v) { return v * scale; });
  return a;
}

uint32_t Bits(float x) { return std::bit_cast<uint32_t>(x); }

// The nearest node of `y` among the nodes of the lattice in double, ties to the
// smaller node.
size_t NearestIndex(const mf::ElementLattice& l, double y) {
  size_t best = 0;
  for (size_t m = 1; m < l.Count(); ++m) {
    if (std::fabs(double(l.k[m]) - y) < std::fabs(double(l.k[best]) - y)) {
      best = m;
    }
  }
  return best;
}

void CheckLattice(int w, std::mt19937* draw_steps, int tag) {
  std::mt19937 g(uint32_t(w * 131 + tag));
  const mf::ElementLattice lattice = DrawLattice(w, draw_steps);
  const mf::reference::SearchLattice search =
      mf::reference::MakeSearchLattice(lattice);
  const auto scalar = ScalarKernels::Prepare(search);
  const auto simd = SimdKernels::Prepare(search);
  const mf::reference::SearchTables& tables = mf::reference::Tables();
  const float top = float(lattice.Top());

  // the nearest node against the lattice
  std::uniform_real_distribution<double> at(0.0, double(top) * 1.05);
  for (int i = 0; i < 20000; ++i) {
    const float y = float(at(g));
    float node, index;
    mf::reference::NearestNode(y, search, &node, &index);
    const size_t want = NearestIndex(lattice, double(y));
    const double gap = std::fabs(double(lattice.k[want]) - double(y));
    // a different node is allowed only on a midpoint, to float32 rounding
    const double alt = std::fabs(double(lattice.k[size_t(index)]) - double(y));
    const bool ok = (size_t(index) == want && node == float(lattice.k[want])) ||
                    std::fabs(alt - gap) <= 1e-4 * std::max(1.0, double(y));
    MF_EXPECT(ok, "w=%d tag=%d y=%.9g: node %g (index %g), lattice index %zu",
              w, tag, double(y), double(node), double(index), want);
  }

  for (const int b : {8, 16, 32}) {
    for (int trial = 0; trial < 400; ++trial) {
      const std::vector<float> a = DrawBlock(g, b, top, trial % 5);
      mf::reference::SearchMemo memo_scalar, memo_simd;
      const float amax = *std::ranges::max_element(a);
      if (!(amax > 0)) continue;
      ++memo_scalar.epoch;
      ++memo_simd.epoch;
      for (int q = 0; q < mf::reference::kSearchQCount; ++q) {
        float error_scalar, error_simd;
        const int code_scalar = mf::reference::SearchCode<ScalarKernels>(
            a.data(), b, amax, search, scalar, tables, q, &memo_scalar,
            &error_scalar);
        const int code_simd = mf::reference::SearchCode<SimdKernels>(
            a.data(), b, amax, search, simd, tables, q, &memo_simd,
            &error_simd);
        MF_EXPECT(
            code_scalar == code_simd && Bits(error_scalar) == Bits(error_simd),
            "w=%d b=%d q=%d: AVX2 code %d error %.9g, scalar code %d "
            "error %.9g",
            w, b, q, code_simd, double(error_simd), code_scalar,
            double(error_scalar));

        // the plain search over the 16 codes with the same kernels
        float best = INFINITY;
        int best_code = 0;
        for (int k = 0; k < 16; ++k) {
          const int32_t t = tables.t[q][k];
          const float error = ScalarKernels::BlockError(
              a.data(), b, tables.scale[q][k], tables.inverse_scale[t], scalar);
          if (error < best) {
            best = error;
            best_code = k;
          }
        }
        // a search that starts from any integer T finds the same code
        mf::reference::SearchMemo memo_hint;
        ++memo_hint.epoch;
        float error_hint;
        const int code_hint = mf::reference::SearchCode<SimdKernels>(
            a.data(), b, amax, search, simd, tables, q, &memo_hint, &error_hint,
            1 + int(g() % 256));
        MF_EXPECT(code_hint == best_code && Bits(error_hint) == Bits(best),
                  "w=%d b=%d q=%d: a hinted search picks code %d (%.9g), all "
                  "16 codes give %d (%.9g)",
                  w, b, q, code_hint, double(error_hint), best_code,
                  double(best));
        MF_EXPECT(best_code == code_scalar && Bits(best) == Bits(error_scalar),
                  "w=%d b=%d q=%d: the search picks code %d (%.9g), all 16 "
                  "codes give %d (%.9g)",
                  w, b, q, code_scalar, double(error_scalar), best_code,
                  double(best));
      }
      // the kernels on their own
      const float s = tables.scale[3][trial % 16];
      const float inverse = tables.inverse_scale[tables.t[3][trial % 16]];
      MF_EXPECT(
          Bits(ScalarKernels::BlockError(a.data(), b, s, inverse, scalar)) ==
              Bits(SimdKernels::BlockError(a.data(), b, s, inverse, simd)),
          "w=%d b=%d: BlockError differs", w, b);
      const float limit = 0.4f * amax;
      MF_EXPECT(Bits(ScalarKernels::CollapsedSum(a.data(), b, limit)) ==
                    Bits(SimdKernels::CollapsedSum(a.data(), b, limit)),
                "w=%d b=%d: CollapsedSum differs", w, b);
      int32_t index_scalar[32], index_simd[32];
      ScalarKernels::BlockIndex(a.data(), b, inverse, scalar, index_scalar);
      SimdKernels::BlockIndex(a.data(), b, inverse, simd, index_simd);
      MF_EXPECT(std::equal(index_scalar, index_scalar + b, index_simd),
                "w=%d b=%d: BlockIndex differs", w, b);
    }
  }
}

// The dwords of a chunk of 32 codes: the AVX2 packing gives the bits of the
// scalar one, and the scalar one is what the reader of the format
// (ReadElementCode) reads back.
void CheckPacking() {
  std::mt19937 g{7};
  for (const int w : {4, 6, 8}) {
    for (int trial = 0; trial < 2000; ++trial) {
      uint8_t codes[32];
      std::ranges::generate(codes,
                            [&] { return uint8_t(g() & ((1u << w) - 1)); });
      uint32_t scalar[9] = {}, simd[9] = {};
      ScalarKernels::PackChunk(codes, w, scalar);
      SimdKernels::PackChunk(codes, w, simd);
      MF_EXPECT(std::equal(scalar, scalar + w, simd),
                "w=%d: the AVX2 packing differs", w);
      for (const mf::Layout layout : {mf::Layout::kLane, mf::Layout::kDword}) {
        std::vector<uint8_t> bytes(size_t(w) * 32 * 4, 0);
        const size_t stride = layout == mf::Layout::kLane ? 1 : 32;
        const size_t row = size_t(trial) % 32;
        const size_t first = mf::ElementDwordIndex(w, layout, 1, row, 0, 0);
        for (int d = 0; d < w; ++d) {
          std::memcpy(bytes.data() + 4 * (first + size_t(d) * stride),
                      &scalar[d], 4);
        }
        bool same = true;
        for (size_t e = 0; e < 32; ++e) {
          same = same && mf::ReadElementCode(bytes.data(), w, layout, 1, row,
                                             e) == codes[e];
        }
        MF_EXPECT(same, "w=%d layout %d: the reader of the format differs", w,
                  int(layout));
      }
    }
  }
}

}  // namespace

int main() {
  if (!(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))) {
    std::puts("cpu_t_encode_search: this CPU has no AVX2 and FMA, skipped");
    return 0;
  }
  CheckPacking();
  for (const int w : {4, 6, 8}) {
    CheckLattice(w, nullptr, 0);
    std::mt19937 g{uint32_t(w)};
    for (int tag = 1; tag <= 6; ++tag) CheckLattice(w, &g, tag);
  }
  return mf_test::Report("cpu_t_encode_search");
}
