// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The search of the BSMF encoder (src/encode.cpp): the relative code of every
// block and the range q of the tensor that minimize the squared error of the
// weights, in float32 on the weights divided by the scale of their row.
//
// A weight is K T[k] Rhat / 256 (scale.hpp), so with a = |w| / Rhat a block of
// the row is approximated at the scale s = T[k] / 256 by the node of the
// lattice nearest to a / s, times s. The error of a block at a scale is
//
//   sum over the block of (a - node(a / s) s)^2,
//
// accumulated in eight lanes (lane l takes the elements l, l + 8, ...) that are
// then added as ((0 + 4) + (2 + 6)) + ((1 + 5) + (3 + 7)), with the products
// and sums fused exactly as the fused multiply-add instructions do. The vector
// kernels (kernels/cpu/intel/encode/bsmf.hpp) do the same operations in the
// same order, so the encoder gives the same bytes on every CPU.
//
// The nodes of a lattice are uniform runs: the ranges of the same step
// continue each other, and the first node of the next range is the end of the
// run. So the nearest node of y = a / s is
//
//   start + step ceil(y' / step - 1/2),  y' = y - start,
//
// with (start, step) of the run that holds y (the last run with start <= y),
// ties toward the smaller node, and at most the top node. The index of the node
// follows from the index of the first node of the run.
//
// The search of a block does not try all 16 codes of a range. It starts at the
// code of the smallest scale that holds the largest element within the top
// node and goes both ways while a code can still win: toward smaller scales the
// error is at least that of the largest element alone when it is clipped, and
// toward larger scales at least the squares of the elements that the first step
// of the lattice sends to zero (SearchCode). What it skips is never better than
// what it finds, so it gives the code of the plain search. The scale of a code
// comes from the integer T, which different ranges share, so the error at a T
// is computed once per block for all of them.
#ifndef MF_KERNELS_REFERENCE_BSMF_SEARCH_HPP_
#define MF_KERNELS_REFERENCE_BSMF_SEARCH_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include "mf/formats/mf.hpp"
#include "mf/formats/scale.hpp"

namespace mf::reference {

// The ranges q = kQFirst .. kQFirst + kQCount - 1 of the table of the relative
// code.
constexpr int kSearchQFirst = 3, kSearchQCount = 14;
constexpr int kSearchMaxSegments = 16;

// The lattice of the elements as uniform runs, in float32 for the vector math.
struct SearchLattice {
  int segments = 0;
  float start[kSearchMaxSegments] = {};
  float step[kSearchMaxSegments] = {};
  float inverse_step[kSearchMaxSegments] = {};
  float first_index[kSearchMaxSegments] = {};  // Index of the first node.
  float top = 0;                               // The largest node.
  float last_index = 0;                        // Index of the top node.
};

// Returns the runs of `lattice`: consecutive ranges of one step are one run.
inline SearchLattice MakeSearchLattice(const ElementLattice& lattice) {
  SearchLattice s;
  const int positions = kR(lattice.w), ranges = kH(lattice.w);
  for (int g = 0; g < ranges; ++g) {
    if (s.segments > 0 && s.step[s.segments - 1] == float(lattice.steps[g])) {
      continue;
    }
    const int i = s.segments++;
    s.start[i] = float(lattice.k[size_t(g) * size_t(positions)]);
    s.step[i] = float(lattice.steps[g]);
    s.inverse_step[i] = 1.0f / s.step[i];
    s.first_index[i] = float(g * positions);
  }
  s.top = float(lattice.Top());
  s.last_index = float(lattice.Count() - 1);
  return s;
}

// The tables T of the relative codes of every range, the scales T / 256 and
// 256 / T, and for every range the last code whose T is not below c.
struct SearchTables {
  int32_t t[kSearchQCount][16] = {};
  float scale[kSearchQCount][16] = {};  // T / 256, exact.
  uint8_t last_not_below[kSearchQCount][258] = {};
  float inverse_scale[257] = {};  // 256 / T.
  SearchTables() {
    for (int i = 0; i < kSearchQCount; ++i) {
      RelTable(kSearchQFirst + i, t[i]);
      for (int k = 0; k < 16; ++k)
        scale[i][k] = float(t[i][k]) * (1.0f / 256.0f);
      for (int c = 0; c < 258; ++c) {
        int k = 0;
        while (k < 15 && t[i][k + 1] >= c) ++k;
        last_not_below[i][c] = uint8_t(k);
      }
    }
    for (int v = 1; v <= 256; ++v) inverse_scale[v] = 256.0f / float(v);
  }
};

// Returns the tables.
inline const SearchTables& Tables() {
  static const SearchTables kTables;
  return kTables;
}

// The nearest node of y >= 0 and its index, in float32.
inline void NearestNode(float y, const SearchLattice& l, float* node,
                        float* index) {
  float start = l.start[0], step = l.step[0], inverse = l.inverse_step[0],
        first = l.first_index[0];
  for (int g = 1; g < l.segments; ++g) {
    if (y >= l.start[g]) {
      start = l.start[g];
      step = l.step[g];
      inverse = l.inverse_step[g];
      first = l.first_index[g];
    }
  }
  const float t = (y - start) * inverse;
  const float j = std::ceil(t - 0.5f);
  const float n = std::fmaf(j, step, start), i = first + j;
  *node = n < l.top ? n : l.top;
  *index = i < l.last_index ? i : l.last_index;
}

// The scalar kernels: the reference of the vector ones.
struct ScalarKernels {
  using Prepared = SearchLattice;
  static Prepared Prepare(const SearchLattice& l) { return l; }

  // The squared error of the block a[0 .. b) at the scale s = 1 / inverse_s.
  static float BlockError(const float* a, int b, float s, float inverse_s,
                          const Prepared& l) {
    float lane[8] = {};
    for (int i = 0; i < b; i += 8) {
      for (int k = 0; k < 8; ++k) {
        const float v = a[i + k];
        float node, index;
        NearestNode(v * inverse_s, l, &node, &index);
        const float d = std::fmaf(-node, s, v);
        lane[k] = std::fmaf(d, d, lane[k]);
      }
    }
    const float t0 = lane[0] + lane[4], t1 = lane[1] + lane[5],
                t2 = lane[2] + lane[6], t3 = lane[3] + lane[7];
    return (t0 + t2) + (t1 + t3);
  }

  // The sum of the squares of the elements of the block that are not above
  // `limit`, in the lanes and the order of BlockError.
  static float CollapsedSum(const float* a, int b, float limit) {
    float lane[8] = {};
    for (int i = 0; i < b; i += 8) {
      for (int k = 0; k < 8; ++k) {
        const float v = a[i + k] <= limit ? a[i + k] : 0.0f;
        lane[k] = std::fmaf(v, v, lane[k]);
      }
    }
    const float t0 = lane[0] + lane[4], t1 = lane[1] + lane[5],
                t2 = lane[2] + lane[6], t3 = lane[3] + lane[7];
    return (t0 + t2) + (t1 + t3);
  }

  // The magnitude index of every element of the block at the scale 1 /
  // inverse_s.
  static void BlockIndex(const float* a, int b, float inverse_s,
                         const Prepared& l, int32_t* index) {
    for (int i = 0; i < b; ++i) {
      float node, idx;
      NearestNode(a[i] * inverse_s, l, &node, &idx);
      index[i] = int32_t(idx);
    }
  }

  // The codes of a chunk of 32 elements (`width` bits each, in codes[0 .. 31])
  // as the `width` dwords of its stream: element e at the bits [e width,
  // (e + 1) width).
  static void PackChunk(const uint8_t* codes, int width, uint32_t* dwords) {
    for (int d = 0; d <= width; ++d) dwords[d] = 0;
    for (int e = 0; e < 32; ++e) {
      const int bit = e * width, word = bit >> 5, shift = bit & 31;
      const uint64_t v = uint64_t(codes[e]) << shift;
      dwords[word] |= uint32_t(v);
      dwords[word + 1] |= uint32_t(v >> 32);
    }
  }
};

// The errors and the bounds computed for the integers T of one block.
struct SearchMemo {
  float error[257] = {};
  float collapsed[257] = {};
  uint32_t error_stamp[257] = {};
  uint32_t collapsed_stamp[257] = {};
  uint32_t epoch = 0;
};

// The slack of the lower bounds over the best error: rounding of the float32
// errors never makes a code that a bound discards better.
constexpr float kBoundSlack = 1.0001f;

// Finds the code of the range with the table `t` of the block a[0 .. b) of
// largest element `amax` > 0 with the least error (the smallest code among
// equal errors), and returns it with its error in `best_error`. `memo` must
// have a fresh epoch for every block.
//
// The search starts at the code whose error is already known in `memo` and is
// the least (from a range tried before for this block), or at the code of the
// scale nearest to `hint_t`, an integer T given by the caller, or else at the
// code k0 of the smallest scale that holds the largest element within the top
// node. It goes both ways from there while a code can still win. Toward the
// smaller scales the error of a code is at least
// (amax - top s)^2, the error of the largest element alone, which grows as s
// falls. Toward the larger scales an element no larger than half the first
// step of the lattice, times s, goes to the node 0 and costs its square, so
// the sum of the squares of those elements is a bound that grows with s.
template <class K>
inline int SearchCode(const float* a, int b, float amax,
                      const SearchLattice& lattice,
                      const typename K::Prepared& prepared,
                      const SearchTables& tables, int range, SearchMemo* memo,
                      float* best_error, int hint_t = 0) {
  const int32_t* t = tables.t[range];
  const float* scale = tables.scale[range];
  const float needed = std::ceil((256.0f * amax) / lattice.top);
  const int k0 =
      tables.last_not_below[range][needed < 257.0f ? int(needed) : 257];
  const auto error_at = [&](int k) {
    const int32_t v = t[k];
    if (memo->error_stamp[v] != memo->epoch) {
      memo->error[v] =
          K::BlockError(a, b, scale[k], tables.inverse_scale[v], prepared);
      memo->error_stamp[v] = memo->epoch;
    }
    return memo->error[v];
  };
  int start = -1;
  if (hint_t > 0) {
    int distance = 1 << 30;
    for (int k = 0; k < 16; ++k) {
      const int d = std::abs(t[k] - hint_t);
      if (d < distance) {
        distance = d;
        start = k;
      }
    }
  }
  if (start < 0) start = k0;
  float best = error_at(start);
  int best_code = start;
  for (int k = start + 1; k < 16; ++k) {
    const float over = amax - lattice.top * scale[k];
    if (over > 0 && over * over > best * kBoundSlack) break;
    const float error = error_at(k);
    if (error < best) {
      best = error;
      best_code = k;
    }
  }
  const float collapse = 0.5f * lattice.step[0] * 0.99999f;
  for (int k = start - 1; k >= 0; --k) {
    const int32_t v = t[k];
    if (memo->collapsed_stamp[v] != memo->epoch) {
      memo->collapsed[v] = K::CollapsedSum(a, b, collapse * scale[k]);
      memo->collapsed_stamp[v] = memo->epoch;
    }
    if (memo->collapsed[v] > best * kBoundSlack) break;
    const float error = error_at(k);
    if (error <= best) {
      best = error;
      best_code = k;
    }
  }
  *best_error = best;
  return best_code;
}

}  // namespace mf::reference

#endif  // MF_KERNELS_REFERENCE_BSMF_SEARCH_HPP_
